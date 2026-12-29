"""Per-drug PDTC training with frozen-weight and unlabeled target adaptation arms."""

from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as fn
from sklearn.model_selection import KFold

FORBIDDEN_SUFFIXES = (
    "pdtclabel.csv",
    "drugresponsesaucmodels.txt",
    "tcga_labels.csv",
    "pdtcdata.csv",
)


def _audit_hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        if Path(os.fsdecode(args[0])).name.lower().endswith(FORBIDDEN_SUFFIXES):
            raise PermissionError(
                f"Blocked target outcome file during training: {args[0]}"
            )


sys.addaudithook(_audit_hook)

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import engine as core
from models import FeatMLP, EncoderDecoder, ReverseLayerF


class SingleDrugNet(nn.Module):
    def __init__(self, encoder: FeatMLP):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(64, 32), nn.SELU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        return self.head(z), z

    def forward_adv(self, x: torch.Tensor, alpha: float):
        z = self.encoder(x)
        return self.domain_classifier(ReverseLayerF.apply(z, alpha)), self.head(z), z


def fast_binary_auc(y_val: torch.Tensor, scores: torch.Tensor) -> float:
    pos, neg = scores[y_val == 1], scores[y_val == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item())


def resolve_mva() -> Path:
    env = os.environ.get("PATHDRP_MVA")
    if env:
        return Path(env)
    cand = REPO / "data/MVAEDA/data"
    if cand.exists():
        return cand
    raise FileNotFoundError("Set PATHDRP_MVA to the MVAEDA/data folder.")


def load_pdtc50_data():
    mva = resolve_mva()
    data_dir, gmt_path = core.resolve_paths()
    mapping = pd.read_csv(mva / "pdtc_gdsc_drug_mapping.csv", index_col=0)
    f1000 = pd.read_csv(
        data_dir / "preprocessed/1000gene_features.csv", nrows=2, index_col=0
    )
    genes = [c for c in f1000.columns if c not in ("Tissue", "tissue")]
    src_all = pd.read_csv(mva / "pretrain_ccle.csv", index_col=0).loc[:, genes]
    tgt_pdtc = pd.read_csv(mva / "pdtc_uq1000_feature.csv", index_col=0).loc[:, genes]
    ids = pd.read_csv(mva / "ccle_sample_info.csv", index_col=0)["COSMICID"]
    raw_dir = data_dir / "raw_dat/GDSC"
    if not raw_dir.exists():
        raw_dir = REPO / "data/raw_dat/GDSC"
    gd = pd.concat(
        [
            pd.read_csv(
                raw_dir / f"GDSC{i}_fitted_dose_response_25Feb20.csv",
                usecols=["COSMIC_ID", "DRUG_NAME", "Z_SCORE", "LN_IC50"],
            )
            .groupby(["COSMIC_ID", "DRUG_NAME"])
            .mean()
            .reset_index()
            for i in (1, 2)
        ]
    ).drop_duplicates(["COSMIC_ID", "DRUG_NAME"], keep="last")
    drug_keys = list(mapping.index)
    label_cols, ic50_cols = {}, {}
    for k in drug_keys:
        a = pd.read_csv(mva / "PDTC" / (k + "data") / "cclelabel.csv", index_col=0)
        b = gd[
            gd["DRUG_NAME"].str.lower() == mapping.loc[k, "gdsc_name"].lower()
        ].set_index("COSMIC_ID")
        cids = a.index.to_series().map(ids)
        label_cols[k] = a.iloc[:, 0].astype(float)
        ic50_cols[k] = cids.map(b["LN_IC50"]).astype(float)
    y_df, ic_df = pd.DataFrame(label_cols), pd.DataFrame(ic50_cols)
    common = src_all.index.intersection(y_df.index)
    _, pmat, _ = core._pathway_matrix(genes, core._load_gene_sets(gmt_path), 3)
    return (
        src_all.loc[common],
        y_df.loc[common],
        ic_df.loc[common],
        tgt_pdtc,
        drug_keys,
        pmat,
    )


import warnings, json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_auc_score, precision_recall_curve


def run_logreg_1306(src_df, y_df, tgt_df, drug_keys, folds, OUT):
    """Same 5 folds, same 1,306 genes L2 logistic regression baseline."""
    out_file = OUT / "logreg_1306.npz"
    if out_file.exists():
        print("[SKIP] logreg_1306 already complete", flush=True)
        return
    warnings.filterwarnings("ignore")
    val_rows = []
    fold_preds = {}
    for c_val in [0.001, 0.01, 0.1, 1.0]:
        fold_preds[c_val] = np.zeros((5, len(tgt_df), len(drug_keys)), dtype=np.float32)

    for f, (ti, vi) in enumerate(folds):
        x_tr_all, x_va_all = src_df.iloc[ti], src_df.iloc[vi]
        for j, d in enumerate(drug_keys):
            tr_m = y_df.iloc[ti][d].notna().to_numpy()
            va_m = y_df.iloc[vi][d].notna().to_numpy()
            xtr = x_tr_all.iloc[tr_m].to_numpy(dtype=np.float64)
            ytr = y_df.iloc[ti][d].iloc[tr_m].to_numpy(dtype=int)
            xva = x_va_all.iloc[va_m].to_numpy(dtype=np.float64)
            yva = y_df.iloc[vi][d].iloc[va_m].to_numpy(dtype=int)
            scaler = StandardScaler()
            xtr_s = scaler.fit_transform(xtr)
            xva_s = scaler.transform(xva)
            xte_s = tgt_df.to_numpy(dtype=np.float64)
            for c_val in [0.001, 0.01, 0.1, 1.0]:
                clf = LogisticRegression(
                    C=c_val, solver="liblinear", max_iter=2000, random_state=2024
                )
                clf.fit(xtr_s, ytr)
                pv = clf.decision_function(xva_s)
                p, r, _ = precision_recall_curve(yva, pv)
                val_rows.append(
                    [
                        2024,
                        f,
                        f"logreg_C{c_val}",
                        "cls",
                        d,
                        int(len(yva)),
                        int(yva.sum()),
                        float(roc_auc_score(yva, pv)),
                        float(auc(r, p)),
                    ]
                )
                fold_preds[c_val][f, :, j] = clf.decision_function(xte_s).astype(
                    np.float32
                )

    vdf = pd.DataFrame(
        val_rows,
        columns=[
            "seed",
            "fold",
            "variant",
            "stage",
            "drug",
            "n",
            "pos",
            "auroc",
            "aupr",
        ],
    )
    vdf.to_csv(OUT / "logreg_1306_source_val.csv", index=False)

    # Select best C per drug on source validation AUROC (smaller C breaks ties)
    sel_preds = np.zeros((5, len(tgt_df), len(drug_keys)), dtype=np.float32)
    sel_c = {}
    for j, d in enumerate(drug_keys):
        best_c, best_auc = None, -1.0
        for c_val in [0.001, 0.01, 0.1, 1.0]:
            m_auc = float(
                vdf[(vdf["variant"] == f"logreg_C{c_val}") & (vdf["drug"] == d)][
                    "auroc"
                ].mean()
            )
            if m_auc > best_auc + 1e-12:
                best_auc = m_auc
                best_c = c_val
        sel_c[d] = best_c
        sel_preds[:, :, j] = fold_preds[best_c][:, :, j]

    np.savez_compressed(
        out_file,
        preds=sel_preds,
        drugs=np.array(drug_keys),
        external_ids=np.array(tgt_df.index, dtype=str),
    )
    (OUT / "logreg_1306_selected_C.json").write_text(json.dumps(sel_c, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/pdtc")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_df, y_df, ic_df, tgt_df, drug_keys, pmat = load_pdtc50_data()
    folds = list(KFold(n_splits=5, shuffle=True, random_state=2024).split(src_df))
    if not args.smoke:
        y_sorted = y_df.sort_index()
        run_logreg_1306(
            src_df.loc[y_sorted.index], y_sorted, tgt_df, drug_keys, folds, args.out_dir
        )
    blocks = (
        [(4101, 0)] if args.smoke else [(s, f) for s in core.SEEDS for f in range(5)]
    )
    eval_drugs = drug_keys[:2] if args.smoke else drug_keys
    ep1, ep2, ep3 = (2, 4, 2) if args.smoke else (100, 150, 80)

    for seed, fold in blocks:
        tr, va = folds[fold]
        x_tr_raw, x_va_raw = src_df.iloc[tr], src_df.iloc[va]
        mu_s, sd_s = (
            x_tr_raw.mean(axis=0),
            x_tr_raw.std(axis=0, ddof=0).replace(0.0, 1.0),
        )
        x_tr_all = torch.tensor(
            ((x_tr_raw - mu_s) / sd_s).values.astype(np.float32), device=dev
        )
        x_va_all = torch.tensor(
            ((x_va_raw - mu_s) / sd_s).values.astype(np.float32), device=dev
        )
        mu_t, sd_t = tgt_df.mean(axis=0), tgt_df.std(axis=0, ddof=0).replace(0.0, 1.0)
        x_tgt = torch.tensor(
            ((tgt_df - mu_t) / sd_t).values.astype(np.float32), device=dev
        )
        y_tr_df, y_va_df, ic_tr_df = y_df.iloc[tr], y_df.iloc[va], ic_df.iloc[tr]
        pmat_t = torch.tensor(pmat, dtype=torch.float32, device=dev)
        pw_tgt, pw_tr_all = (
            core.pw_scores_row_std(x_tgt, pmat_t),
            core.pw_scores_row_std(x_tr_all, pmat_t),
        )

        encs = {}
        for proto in ("ind", "uda"):
            core.seed_everything(seed * 100 + fold * 10 + (1 if proto == "uda" else 0))
            en = FeatMLP(1306, 64, [512, 256, 64], 0.2)
            de = FeatMLP(128, 1306, [128, 256, 512], 0.2)
            nets = nn.ModuleList(
                [
                    EncoderDecoder(
                        en,
                        de,
                        1306,
                        64,
                        [512, 256, 64],
                        norm_flag=True,
                        noise_flag=True,
                    )
                    for _ in (0, 1)
                ]
            ).to(dev)
            opt = torch.optim.AdamW(nets.parameters(), lr=1e-4)
            for _ in range(ep1):
                nets.train()
                for xb in x_tr_all.split(128):
                    opt.zero_grad(set_to_none=True)
                    loss = nets[0].loss_function(*nets[0](xb))
                    if proto == "uda":
                        loss = loss + nets[1].loss_function(*nets[1](x_tgt))
                    loss.backward()
                    opt.step()
            encs[proto] = en.eval()

        arms = [
            ("PathDRP_Frozen", "ind", 2.0, 0.5),
            ("Backbone_Frozen", "ind", 0.0, 0.0),
            ("PathDRP_UDA", "uda", 2.0, 0.5),
            ("Backbone_UDA", "uda", 0.0, 0.0),
        ]
        preds = {
            a[0]: np.zeros((len(tgt_df), len(eval_drugs)), dtype=np.float32)
            for a in arms
        }
        for arm, proto, lam_pw, lam_rk in arms:
            for j, d in enumerate(eval_drugs):
                m_tr = y_tr_df[d].notna().to_numpy(copy=True)
                m_va = y_va_df[d].notna().to_numpy(copy=True)
                xd_tr, pwd_tr = x_tr_all[m_tr], pw_tr_all[m_tr]
                yd_tr = torch.tensor(
                    y_tr_df[d].values[m_tr].astype(np.float32)[:, None], device=dev
                )
                icd = ic_tr_df[d].values[m_tr].astype(np.float32)
                sd_ic = float(np.std(icd)) if float(np.std(icd)) > 1e-6 else 1.0
                sens_d = torch.tensor(
                    (-(icd - float(np.mean(icd))) / sd_ic)[:, None], device=dev
                )
                xd_va = x_va_all[m_va]
                yd_va = torch.tensor(
                    y_va_df[d].values[m_va].astype(np.float32), device=dev
                )
                bx, by, bs, bp = (
                    list(xd_tr.split(128)),
                    list(yd_tr.split(128)),
                    list(sens_d.split(128)),
                    list(pwd_tr.split(128)),
                )
                if len(bx) > 1 and len(bx[-1]) == 1:
                    bx[-2] = torch.cat([bx[-2], bx[-1]])
                    bx.pop()
                    by[-2] = torch.cat([by[-2], by[-1]])
                    by.pop()
                    bs[-2] = torch.cat([bs[-2], bs[-1]])
                    bs.pop()
                    bp[-2] = torch.cat([bp[-2], bp[-1]])
                    bp.pop()
                batches = list(zip(bx, by, bs, bp))
                core.seed_everything(seed * 10000 + fold * 1000 + j)
                net = SingleDrugNet(copy.deepcopy(encs[proto])).to(dev)
                pw_dec = nn.Linear(64, pmat_t.shape[1]).to(dev) if lam_pw > 0 else None
                opt2 = torch.optim.AdamW(
                    list(net.encoder.parameters())
                    + list(net.head.parameters())
                    + (list(pw_dec.parameters()) if pw_dec else []),
                    lr=1e-4,
                )
                ema_net = copy.deepcopy(net)
                ema_p, net_p = list(ema_net.parameters()), list(net.parameters())
                ema_b, net_b = list(ema_net.buffers()), list(net.buffers())
                best_auc, best_state = (
                    -1.0,
                    {k: v.detach().clone() for k, v in ema_net.state_dict().items()},
                )
                best_pw = (
                    {k: v.detach().clone() for k, v in pw_dec.state_dict().items()}
                    if pw_dec
                    else None
                )
                for ep in range(ep2):
                    net.train()
                    if pw_dec:
                        pw_dec.train()
                    for xb, yb, sb, pwb in batches:
                        opt2.zero_grad(set_to_none=True)
                        pr, z = net(xb)
                        loss = fn.binary_cross_entropy_with_logits(pr, yb)
                        if lam_rk > 0:
                            loss = loss + lam_rk * core.cont_ranking_loss(
                                pr, sb, torch.ones_like(yb, dtype=torch.bool), 0.25
                            )
                        if pw_dec is not None:
                            loss = loss + lam_pw * fn.mse_loss(pw_dec(z), pwb)
                        loss.backward()
                        opt2.step()
                        with torch.no_grad():
                            torch._foreach_mul_(ema_p, 0.99)
                            torch._foreach_add_(ema_p, net_p, alpha=0.01)
                            for eb, nb in zip(ema_b, net_b):
                                eb.copy_(nb)
                    if (ep + 1) % 5 == 0 or ep == ep2 - 1:
                        ema_net.eval()
                        with torch.no_grad():
                            v_auc = fast_binary_auc(
                                yd_va, ema_net(xd_va)[0].squeeze(-1)
                            )
                        if v_auc > best_auc:
                            best_auc = v_auc
                            best_state = {
                                k: v.detach().clone()
                                for k, v in ema_net.state_dict().items()
                            }
                            if pw_dec is not None:
                                best_pw = {
                                    k: v.detach().clone()
                                    for k, v in pw_dec.state_dict().items()
                                }
                if proto == "ind":
                    ema_net.load_state_dict(best_state, strict=True)
                    ema_net.eval()
                    with torch.no_grad():
                        preds[arm][:, j] = (
                            ema_net(x_tgt)[0]
                            .squeeze(-1)
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                else:
                    net.load_state_dict(best_state, strict=True)
                    if pw_dec is not None and best_pw is not None:
                        pw_dec.load_state_dict(best_pw, strict=True)
                    ema_u = copy.deepcopy(net)
                    eu_p, nu_p, eu_b, nu_b = (
                        list(ema_u.parameters()),
                        list(net.parameters()),
                        list(ema_u.buffers()),
                        list(net.buffers()),
                    )
                    opt3 = torch.optim.AdamW(
                        list(net.parameters())
                        + (list(pw_dec.parameters()) if pw_dec else []),
                        lr=1e-4,
                    )
                    for ep in range(ep3):
                        net.train()
                        if pw_dec:
                            pw_dec.train()
                        alpha = float(np.tanh(5.0 * ep / max(ep3, 1)))
                        for xb, yb, sb, pwb in batches:
                            opt3.zero_grad(set_to_none=True)
                            dom_s, pr, zs = net.forward_adv(xb, alpha)
                            dom_t, _, zt = net.forward_adv(x_tgt, alpha)
                            adv = (
                                fn.softplus(dom_s).sum() + fn.softplus(-dom_t).sum()
                            ) / (len(xb) + len(x_tgt))
                            loss = (
                                0.6 * fn.binary_cross_entropy_with_logits(pr, yb)
                                + 0.2 * adv
                            )
                            if lam_rk > 0:
                                loss = loss + 0.6 * lam_rk * core.cont_ranking_loss(
                                    pr, sb, torch.ones_like(yb, dtype=torch.bool), 0.25
                                )
                            if pw_dec is not None:
                                loss = loss + 0.6 * lam_pw * 0.5 * (
                                    fn.mse_loss(pw_dec(zs), pwb)
                                    + fn.mse_loss(pw_dec(zt), pw_tgt)
                                )
                            loss.backward()
                            opt3.step()
                            with torch.no_grad():
                                torch._foreach_mul_(eu_p, 0.99)
                                torch._foreach_add_(eu_p, nu_p, alpha=0.01)
                                for eb, nb in zip(eu_b, nu_b):
                                    eb.copy_(nb)
                    ema_u.eval()
                    with torch.no_grad():
                        preds[arm][:, j] = (
                            ema_u(x_tgt)[0].squeeze(-1).cpu().numpy().astype(np.float32)
                        )
        bd = args.out_dir / f"s{seed}_f{fold}"
        bd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            bd / "pdtc_preds.npz",
            external_ids=np.array(tgt_df.index, str),
            drugs=np.array(eval_drugs, str),
            **preds,
        )
        (bd / "lock.json").write_text(
            json.dumps({"pdtc_preds.npz": core.sha256_file(bd / "pdtc_preds.npz")})
        )
    print(
        f"PDTC50_PERDRUG_PASS smoke={args.smoke} drugs={len(eval_drugs)} out={args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
