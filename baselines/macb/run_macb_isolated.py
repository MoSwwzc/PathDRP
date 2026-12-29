#!/usr/bin/env python3
"""Self-contained Strict Patient-Isolated 5-Fold MACB-DRP Baseline (Zero Eval Patients).

Strict inductive standardization uses ddof=0.
  - TCGA scaled strictly on 8,611 non-evaluation aliquots (`ddof=0`); ZERO eval patients in Stage-1
    ResNetTissueClassifier or Stage-2/3 CDAN/Contrastive adaptation (uses 1,186 non-eval patients).
  - GDSC folds match KFold(5, shuffle=True, random_state=2024) with fold-train `ddof=0` z-scoring.
  - Evaluation patients (`N=1,186`) transformed by frozen `(mu_ad, sd_ad)` ONLY AFTER training freezes.
"""

from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
CORE_DIR = THIS_DIR / "core"
REPO = THIS_DIR.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(REPO / "outputs/macb_isolated"))
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.data_dir:
        os.environ["PATHDRP_DATA"] = args.data_dir
    if args.data_dir:
        args.data_dir = str(Path(args.data_dir).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    dev_str = "cuda:0" if dev.type == "cuda" else "cpu"

    # Load MACB modules first, then pop `models` before loading PathDRP core
    sys.path.insert(0, str(CORE_DIR))
    import config as mcfg
    import utility as mutil
    from dataload import get_drug_feat
    from pretraining import ResNetTissueClassifier, train_tissue_classifier, save_feat
    from finetune import fusion_taining

    sys.path.remove(str(CORE_DIR))
    sys.modules.pop("models", None)

    sys.path.insert(0, str(REPO))
    import engine as core

    ctx = core.load_blind_data(
        args.data_dir, args.gmt, device=dev, strict_inductive=True
    )
    mcfg.root_data_folder = str(ctx["data_dir"])
    mcfg.tissue_map = ctx["km"]
    mutil.set_seed(2024)
    core.seed_everything(2024)

    orig_cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        drug_feat = torch.as_tensor(
            get_drug_feat(core.DRUGS), dtype=torch.float32, device=dev
        )
        tr_s_x, tr_s_c = ctx["ds"][0][0].cpu(), ctx["ds"][0][1].cpu()
        va_s_x, va_s_c = ctx["ds"][1][0].cpu(), ctx["ds"][1][1].cpu()
        tr_t_x, tr_t_c = ctx["ds"][2][0].cpu(), ctx["ds"][2][1].cpu()
        va_t_x, va_t_c = ctx["ds"][3][0].cpu(), ctx["ds"][3][1].cpu()
        s_dl = (
            DataLoader(TensorDataset(tr_s_x, tr_s_c), batch_size=128, shuffle=False),
            DataLoader(TensorDataset(va_s_x, va_s_c), batch_size=128, shuffle=False),
        )
        t_dl = (
            DataLoader(TensorDataset(tr_t_x, tr_t_c), batch_size=128, shuffle=False),
            DataLoader(TensorDataset(va_t_x, va_t_c), batch_size=128, shuffle=False),
        )

        t0 = time.monotonic()
        pre_model = ResNetTissueClassifier(
            input_dim=len(ctx["gene_cols"]),
            num_tissues=len(ctx["km"]),
            hidden_dims=[512, 256, 128, 64],
            drop=0.2,
        ).to(dev)
        pre_ep = 2 if args.smoke else 300
        trained_enc = train_tissue_classifier(
            model=pre_model,
            s_dataloaders=s_dl,
            t_dataloaders=t_dl,
            device=dev_str,
            num_epochs=pre_ep,
            lr=0.001,
            alpha=1.0,
            weight_decay=1e-4,
        )
        save_feat(
            model=trained_enc, s_dataloaders=s_dl, t_dataloaders=t_dl, device=dev_str
        )

        tx_cpu, ct_cpu = ctx["tx"].cpu(), ctx["ct"].cpu()
        dummy = torch.zeros((len(tx_cpu), len(core.DRUGS)), dtype=torch.float32)
        adapt_t_dl = DataLoader(
            TensorDataset(tx_cpu, dummy, dummy, ct_cpu), batch_size=64, shuffle=False
        )

        fold_ids = (
            [0] if args.smoke else [int(x) for x in args.folds.split(",") if x.strip()]
        )
        fold_models = []
        for f in fold_ids:
            tr, va = ctx["folds"][f]
            lab, val = ctx["y"].iloc[tr], ctx["y"].iloc[va]
            tr_raw, va_raw = (
                ctx["lines_raw"].loc[lab.index],
                ctx["lines_raw"].loc[val.index],
            )
            _, _, [tr_sc, va_sc] = core.fit_apply_zscore(
                tr_raw, [tr_raw, va_raw], ctx["gene_cols"]
            )

            def _dl(df_sc, df_y):
                x = torch.tensor(df_sc.drop(columns="Tissue").values.astype(np.float32))
                y = torch.tensor(df_y.fillna(0.0).values.astype(np.float32))
                m = torch.tensor(df_y.notna().values.astype(np.float32))
                c = torch.tensor(df_sc["Tissue"].map(ctx["km"]).values.astype(np.int64))
                return DataLoader(
                    TensorDataset(x, y, m, c), batch_size=64, shuffle=False
                )

            save_dir = out_dir / f"fold_{f}"
            save_dir.mkdir(parents=True, exist_ok=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fmodel = fusion_taining(
                    encoder=copy.deepcopy(trained_enc),
                    train_dataloader=_dl(tr_sc, lab),
                    val_dataloader=_dl(va_sc, val),
                    test_dataloader=adapt_t_dl,
                    drugs=core.DRUGS,
                    gene_num=len(ctx["gene_cols"]),
                    drug_feat=drug_feat,
                    device=dev_str,
                    model_save_folder=str(save_dir),
                    encoder_hidden_dims=[512, 256, 64],
                    batch_size=64,
                    lr=1e-4,
                    train_num_epochs=2 if args.smoke else 100,
                    contrastive_num_epochs=2 if args.smoke else 200,
                    K=7,
                    alph=0.1,
                    beta=0.1,
                    retrain_flag=True,
                    norm_flag=True,
                )
                fmodel.load_state_dict(
                    torch.load(
                        save_dir / "fusion_model.pt",
                        map_location=dev,
                        weights_only=True,
                    )
                )
            fold_models.append((f, fmodel.eval()))

        xe = core.load_eval_expression_only(
            ctx["data_dir"],
            ctx["eval_ids"],
            dev,
            mu_ad=ctx["mu_ad"],
            sd_ad=ctx["sd_ad"],
        )
        raw = pd.read_csv(
            ctx["data_dir"] / "preprocessed/1000gene_features.csv", index_col=0
        )
        t_df = raw[raw.index.str.startswith("TCGA")]
        ev_c = torch.tensor(
            t_df.groupby(t_df.index.str[:12])["Tissue"]
            .first()
            .loc[ctx["eval_ids"]]
            .map(ctx["km"])
            .values.astype(np.int64),
            device=dev,
        )

        preds = np.zeros(
            (len(fold_models), len(ctx["eval_ids"]), len(core.DRUGS)), dtype=np.float64
        )
        for idx, (_, fmodel) in enumerate(fold_models):
            chunks = []
            with torch.no_grad():
                for bx, bc in zip(xe.split(128), ev_c.split(128)):
                    out = fmodel(bx, drug_feat, bc)[0]
                    chunks.append(
                        torch.sigmoid(out.reshape(len(bx), len(core.DRUGS)))
                        .cpu()
                        .numpy()
                    )
            preds[idx] = np.concatenate(chunks, axis=0)
            assert np.isfinite(preds[idx]).all()

        out_npz = out_dir / "macb_isolated_5fold.npz"
        np.savez_compressed(
            out_npz,
            preds=preds,
            patients=ctx["eval_ids"],
            drugs=np.asarray(core.DRUGS, str),
            folds=np.asarray(fold_ids),
        )
        print(
            f"MACB_ISOLATED_PASS folds={fold_ids} smoke={args.smoke} elapsed={time.monotonic() - t0:.1f}s saved={out_npz}",
            flush=True,
        )
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
