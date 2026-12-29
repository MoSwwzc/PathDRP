"""Table S7. GDSC validation and unlabeled, non-evaluation target gates."""

from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import engine as core

CANDIDATES = [
    dict(
        name="Hard-EMA",
        lam_pw=0.0,
        lam_rank=0.0,
        use_sphere=False,
        use_pcra=True,
        use_eb_graph=False,
        kappa=0.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="PW 1.0",
        lam_pw=1.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="No preservation",
        lam_pw=0.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="No ranking",
        lam_pw=1.0,
        lam_rank=0.0,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="Identity",
        lam_pw=1.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=False,
        kappa=0.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="PW 0.5",
        lam_pw=0.5,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="PW 2.0",
        lam_pw=2.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="Temperature 0.25",
        lam_pw=1.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.25,
        ema=0.99,
    ),
    dict(
        name="κ = 25",
        lam_pw=1.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=25.0,
        tau=0.15,
        ema=0.99,
    ),
    dict(
        name="No EMA",
        lam_pw=1.0,
        lam_rank=0.5,
        use_sphere=True,
        use_pcra=True,
        use_eb_graph=True,
        kappa=10.0,
        tau=0.15,
        ema=0.0,
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(REPO / "outputs/selection"))
    ap.add_argument("--seed", type=int, default=4101)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--pretrain-dir", type=Path)
    ap.add_argument(
        "--archived-pretrain",
        action="store_true",
        help="Use the released stage-1 encoder for a replay of the model search",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    core.install_label_guard()
    if args.seed != 4101 and not args.smoke:
        raise ValueError("Table S7 uses seed 4101")
    if (out_dir / "winner_spec.json").exists():
        raise FileExistsError("Use a fresh selection output folder")
    try:
        open("TCGA_labels.csv", "rb")
    except RuntimeError as ex:
        if "guard blocked" not in str(ex):
            raise
        print("Outcome-file guard active", flush=True)
    else:
        raise RuntimeError("guard failed")
    ctx_base = core.load_blind_data(
        args.data_dir, args.gmt, device=dev, strict_inductive=True
    )
    prot = json.loads((REPO / "protocol.json").read_text())
    gates = prot["p1_prespecified_executable_rule"]["gates"]

    s1_ep, s2_ep, s3_ep = (2, 2, 3) if args.smoke else (100, 400, 300)
    folds = [0, 1] if args.smoke else list(range(core.FOLDS))
    cands = [CANDIDATES[0], CANDIDATES[6]] if args.smoke else CANDIDATES
    if args.archived_pretrain and (args.smoke or args.seed != 4101):
        raise ValueError("Archived search uses seed 4101 and full epochs")
    cache = (
        REPO / "artifacts/pretrain" if args.archived_pretrain else out_dir / "pretrain"
    )
    if args.pretrain_dir:
        cache = args.pretrain_dir
    if (args.archived_pretrain or args.pretrain_dir) and not (
        cache / "pre_4101_ep100.pt"
    ).is_file():
        raise FileNotFoundError("Missing released encoder")
    enc0 = core.get_or_train_stage1_encoder(ctx_base, args.seed, cache, epochs=s1_ep)

    rows = []
    fold_rows = []
    for cfg in cands:
        t0 = time.monotonic()
        ms, ad_preds = [], []
        for f in folds:
            f_ctx = core.make_fold_ctx(ctx_base, f)
            res = core.train_single_arm(
                f_ctx, enc0, args.seed, f, cfg, s2_epochs=s2_ep, s3_epochs=s3_ep
            )
            ms.append(res["metrics"])
            fold_rows.append(
                dict(name=cfg["name"], seed=args.seed, fold=f, **res["metrics"])
            )
            pd.DataFrame(fold_rows).to_csv(out_dir / "folds.csv", index=False)
            print(cfg["name"], f, "source AUROC", res["metrics"]["gdsc_ov"], flush=True)
            ad_preds.append(res["ad_val_pred"].ravel())
        pair_r = (
            float(
                np.corrcoef(np.stack(ad_preds))[
                    np.triu_indices(len(ad_preds), 1)
                ].mean()
            )
            if len(ad_preds) > 1
            else 1.0
        )
        g_ov = float(np.mean([m["gdsc_ov"] for m in ms]))
        g_wt = float(np.mean([m["gdsc_wt"] for m in ms]))
        r2_ridge = float(np.mean([m["ad_pw_ridge_R2"] for m in ms]))
        rank = float(np.mean([m["ad_eff_rank"] for m in ms]))
        cos = float(np.mean([m["ad_same_cos"] for m in ms]))
        elig = (
            (rank >= gates["ad_eff_rank_min"])
            and (r2_ridge >= gates["ad_pw_ridge_R2_min"])
            and (cos >= gates["ad_same_cos_min"])
            and (pair_r >= gates["ad_pair_r_min"])
        )

        rows.append(
            dict(
                name=cfg["name"],
                lam_pw=cfg["lam_pw"],
                lam_rank=cfg["lam_rank"],
                kappa=cfg["kappa"],
                tau=cfg["tau"],
                ema=cfg["ema"],
                gdsc_ov=g_ov,
                gdsc_wt=g_wt,
                composite=g_ov + g_wt,
                ad_eff_rank=rank,
                ad_same_cos=cos,
                ad_pw_ridge_R2=r2_ridge,
                ad_pw_dec_R2=float(np.mean([m["ad_pw_dec_R2"] for m in ms])),
                ad_pair_r=pair_r,
                eligible=elig,
                elapsed_s=round(time.monotonic() - t0, 1),
            )
        )

    df = pd.DataFrame(rows)
    elig_df = df[df["eligible"]].sort_values("composite", ascending=False)
    if not args.smoke:
        if elig_df.empty:
            raise RuntimeError("No eligible S7 candidate")
        winner_name = str(elig_df.iloc[0]["name"])
    else:
        winner_name = (
            str(elig_df.iloc[0]["name"])
            if len(elig_df)
            else str(df.sort_values("composite", ascending=False).iloc[0]["name"])
        )
    winner_cfg = next(c for c in cands if c["name"] == winner_name)

    df.sort_values(["eligible", "composite"], ascending=[False, False]).to_csv(
        out_dir / "blind_exec_log.csv", index=False
    )
    (out_dir / "blind_exec_meta.json").write_text(
        json.dumps(
            dict(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                strict_inductive=True,
                ddof=0,
                smoke=args.smoke,
                gates=gates,
                archived_pretrain=args.archived_pretrain,
                n_eligible=int(len(elig_df)),
                selected_winner=winner_name,
                winner_cfg=winner_cfg,
            ),
            indent=2,
        )
    )
    (out_dir / "winner_spec.json").write_text(
        json.dumps(
            dict(
                smoke=args.smoke,
                arm_name="PathDRP",
                source_candidate=winner_name,
                cfg=winner_cfg,
            ),
            indent=2,
        )
    )
    print(
        f"SELECTION_COMPLETE winner={winner_name} n_eligible={len(elig_df)}/{len(df)} smoke={args.smoke}",
        flush=True,
    )


if __name__ == "__main__":
    main()
