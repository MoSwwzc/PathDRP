from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    average_precision_score,
)

import argparse

ROOT = Path(__file__).resolve().parent
CFG = dict(
    bootstrap_seed=9361,
    bootstrap_draws=5000,
    raw_pdtc_sha256=json.loads((ROOT / "data/pdtc_inputs.json").read_text())[
        "DrugResponsesAUCModels.txt"
    ],
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    wp = w[pos]
    wn = w[neg]
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    sp = s[pos][:, None]
    sn = s[neg][None, :]
    cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
    return float((wp[:, None] * wn[None, :] * cmp).sum() / (wp.sum() * wn.sum()))


def weighted_aupr_ap(y: np.ndarray, s: np.ndarray, w: np.ndarray):
    pos = y == 1
    if w[pos].sum() == 0 or w[~pos].sum() == 0:
        return np.nan, np.nan
    p, r, _ = precision_recall_curve(y, s, sample_weight=w)
    return float(auc(r, p)), float(average_precision_score(y, s, sample_weight=w))


def load_pdtc_truth(drug_keys: list[str], ext_ids: list[str]):
    raw_path = MVA / "DrugResponsesAUCModels.txt"
    assert sha256_file(raw_path) == CFG["raw_pdtc_sha256"], "Raw PDTC SHA-256 mismatch!"
    mapping = pd.read_csv(MVA / "pdtc_gdsc_drug_mapping.csv", index_col=0)
    raw = pd.read_csv(raw_path, sep="\t")
    # Apply the median threshold for high inhibition.
    ext_idx = {m: i for i, m in enumerate(ext_ids)}
    truth = {}
    all_matched_models = set()
    for k in drug_keys:
        dname = str(mapping.loc[k, "drug_name"])
        sub = raw[raw["Drug"] == dname].dropna(subset=["AUC"])
        sub = sub[sub["Model"].isin(ext_idx)].copy()
        assert sub["Model"].is_unique, f"Duplicate model in {k}"
        sub = sub.sort_values("Model")
        vals = sub["AUC"].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        y_high = (vals > med).astype(int)
        y_low = (vals < med).astype(int)
        models = sub["Model"].astype(str).tolist()
        all_matched_models.update(models)
        truth[k] = {
            "drug_name": dname,
            "gdsc_name": str(mapping.loc[k, "gdsc_name"]),
            "models": models,
            "row_idx": np.array([ext_idx[m] for m in models], dtype=np.int64),
            "auc_vals": vals,
            "median": med,
            "y_high": y_high,
            "y_low": y_low,
        }
    return truth, sorted(all_matched_models)


def score_model_per_drug(
    pred_4d: np.ndarray, drug_keys: list[str], truth: dict, orient: str
):
    """pred_4d: (S, F, 39, 50). Compute per-(seed, fold, drug) metrics, then average across (S, F)."""
    S, F, _, D = pred_4d.shape
    per_drug = []
    # Also precompute per-drug ensemble-mean score across (S, F) for Spearman & cluster bootstrap
    # Evaluate each seed and fold before averaging.
    sf_aucs = np.zeros((S, F, D), dtype=np.float64)
    sf_auprs = np.zeros((S, F, D), dtype=np.float64)
    sf_aps = np.zeros((S, F, D), dtype=np.float64)
    sf_rhos = np.zeros((S, F, D), dtype=np.float64)

    for di, k in enumerate(drug_keys):
        t = truth[k]
        y = t["y_high"] if orient == "high_inhibition" else t["y_low"]
        idx = t["row_idx"]
        w1 = np.ones(len(y), dtype=np.float64)
        for si in range(S):
            for fi in range(F):
                sc = pred_4d[si, fi, idx, di]
                sf_aucs[si, fi, di] = weighted_auc(y, sc, w1)
                ap_t, ap_s = weighted_aupr_ap(y, sc, w1)
                sf_auprs[si, fi, di] = ap_t
                sf_aps[si, fi, di] = ap_s
                sf_rhos[si, fi, di] = spearmanr(sc, t["auc_vals"]).statistic
        per_drug.append(
            {
                "drug_key": k,
                "gdsc_name": t["gdsc_name"],
                "n": len(y),
                "pos": int(y.sum()),
                "pos_rate": float(y.mean()),
                "median_auc": t["median"],
                "auroc": float(sf_aucs[:, :, di].mean()),
                "aupr": float(sf_auprs[:, :, di].mean()),
                "ap": float(sf_aps[:, :, di].mean()),
                "spearman": float(sf_rhos[:, :, di].mean()),
            }
        )
    return per_drug, sf_aucs, sf_auprs, sf_aps, sf_rhos


def bootstrap_macro(
    preds_dict: dict,
    drug_keys: list[str],
    truth: dict,
    matched_models: list[str],
    orient: str,
):
    """5,000-draw model-ID cluster bootstrap shared across all 50 drugs."""
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    M = len(matched_models)
    m_to_i = {m: i for i, m in enumerate(matched_models)}
    B = CFG["bootstrap_draws"]
    # Draw multinomial weights of shape (B, M)
    W_all = rng.multinomial(M, np.full(M, 1.0 / M), size=B).astype(np.float64)

    # Map each drug's matched models into 0..M-1
    drug_m_idx = [
        np.array([m_to_i[m] for m in truth[k]["models"]], dtype=np.int64)
        for k in drug_keys
    ]
    drug_y = [
        truth[k]["y_high"] if orient == "high_inhibition" else truth[k]["y_low"]
        for k in drug_keys
    ]
    drug_r_idx = [truth[k]["row_idx"] for k in drug_keys]

    # Pre-check which draws have both classes for ALL 50 drugs
    valid_draw = np.ones(B, dtype=bool)
    for di in range(len(drug_keys)):
        w_sub = W_all[:, drug_m_idx[di]]
        y = drug_y[di]
        has_pos = w_sub[:, y == 1].sum(axis=1) > 0
        has_neg = w_sub[:, y == 0].sum(axis=1) > 0
        valid_draw &= has_pos & has_neg
    W_valid = W_all[valid_draw]
    n_valid = int(valid_draw.sum())

    # Fast vectorized bootstrap AUC for each variant
    # Average over (S, F) pairwise comparison matrices per drug: exact linearity in (S, F)!
    boot_aucs = {}
    for vname, pred_4d in preds_dict.items():
        S, F, _, D = pred_4d.shape
        macro_draws = np.zeros(n_valid, dtype=np.float64)
        for di in range(D):
            y = drug_y[di]
            pos = y == 1
            neg = y == 0
            idx = drug_r_idx[di]
            # Average pairwise win matrix across (S, F)
            cmp_mean = np.zeros((pos.sum(), neg.sum()), dtype=np.float64)
            for si in range(S):
                for fi in range(F):
                    sc = pred_4d[si, fi, idx, di]
                    sp = sc[pos][:, None]
                    sn = sc[neg][None, :]
                    cmp_mean += (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(
                        np.float64
                    )
            cmp_mean /= S * F
            w_sub = W_valid[:, drug_m_idx[di]]
            wp = w_sub[:, pos]
            wn = w_sub[:, neg]
            num = np.einsum("bp,pn,bn->b", wp, cmp_mean, wn)
            den = wp.sum(axis=1) * wn.sum(axis=1)
            macro_draws += num / den
        boot_aucs[vname] = macro_draws / D
    return boot_aucs, n_valid


def drug_specificity_diagnostic(
    pred_4d: np.ndarray, drug_keys: list[str], truth: dict, matched_models: list[str]
):
    """Compare matched drug head vs mean of 49 off-diagonal heads with 5,000-draw cluster bootstrap."""
    S, F, _, D = pred_4d.shape
    m_to_i = {m: i for i, m in enumerate(matched_models)}
    M = len(matched_models)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    B = CFG["bootstrap_draws"]
    W_all = rng.multinomial(M, np.full(M, 1.0 / M), size=B).astype(np.float64)

    drug_m_idx = [
        np.array([m_to_i[m] for m in truth[k]["models"]], dtype=np.int64)
        for k in drug_keys
    ]
    drug_y = [truth[k]["y_high"] for k in drug_keys]
    drug_r_idx = [truth[k]["row_idx"] for k in drug_keys]

    valid_draw = np.ones(B, dtype=bool)
    for di in range(D):
        w_sub = W_all[:, drug_m_idx[di]]
        y = drug_y[di]
        valid_draw &= (w_sub[:, y == 1].sum(axis=1) > 0) & (
            w_sub[:, y == 0].sum(axis=1) > 0
        )
    W_valid = W_all[valid_draw]
    n_valid = int(valid_draw.sum())

    diag_point = np.zeros(D, dtype=np.float64)
    off_point = np.zeros(D, dtype=np.float64)
    diff_draws = np.zeros(n_valid, dtype=np.float64)

    for di in range(D):
        y = drug_y[di]
        pos = y == 1
        neg = y == 0
        idx = drug_r_idx[di]
        # Compute mean pairwise comparison matrix for diagonal head vs mean of 49 off-diagonal heads
        cmp_diag = np.zeros((pos.sum(), neg.sum()), dtype=np.float64)
        cmp_off = np.zeros((pos.sum(), neg.sum()), dtype=np.float64)
        for head in range(D):
            c_h = np.zeros((pos.sum(), neg.sum()), dtype=np.float64)
            for si in range(S):
                for fi in range(F):
                    sc = pred_4d[si, fi, idx, head]
                    sp = sc[pos][:, None]
                    sn = sc[neg][None, :]
                    c_h += (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(
                        np.float64
                    )
            c_h /= S * F
            if head == di:
                cmp_diag = c_h
            else:
                cmp_off += c_h
        cmp_off /= D - 1
        diag_point[di] = cmp_diag.mean()
        off_point[di] = cmp_off.mean()
        w_sub = W_valid[:, drug_m_idx[di]]
        wp = w_sub[:, pos]
        wn = w_sub[:, neg]
        den = wp.sum(axis=1) * wn.sum(axis=1)
        diff_draws += np.einsum("bp,pn,bn->b", wp, (cmp_diag - cmp_off), wn) / den

    diff_draws /= D
    return {
        "matched_auroc": float(diag_point.mean()),
        "off_diag_auroc": float(off_point.mean()),
        "diff": float((diag_point - off_point).mean()),
        "ci_lo": float(np.percentile(diff_draws, 2.5)),
        "ci_hi": float(np.percentile(diff_draws, 97.5)),
        "n_drugs_matched_higher": int((diag_point > off_point).sum()),
        "n_valid_draws": n_valid,
    }


def main():
    global MVA
    ap = argparse.ArgumentParser()
    ap.add_argument("--mva", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    OUT = args.out_dir
    OUT.mkdir(exist_ok=True, parents=True)
    MVA = args.mva
    pdir = args.predictions
    seeds = [4101, 4102, 4103, 4104, 4105]
    avail = [
        (s, f)
        for s in seeds
        for f in range(5)
        if (pdir / f"s{s}_f{f}/lock.json").exists()
    ]
    print(f"Available PDTC blocks: {len(avail)}/25", flush=True)
    assert len(avail) == 25, f"Expected 25 blocks, got {len(avail)}"

    z0 = np.load(pdir / "s4101_f0/pdtc_preds.npz", allow_pickle=False)
    ext_ids = z0["external_ids"].astype(str).tolist()
    drug_keys = z0["drugs"].astype(str).tolist()
    truth, matched_models = load_pdtc_truth(drug_keys, ext_ids)

    neural_arms = [
        "PathDRP_Frozen",
        "Backbone_Frozen",
        "PathDRP_UDA",
        "Backbone_UDA",
    ]
    preds = {}
    for arm in neural_arms:
        arr = np.empty((5, 5, len(ext_ids), len(drug_keys)), dtype=np.float64)
        for si, s in enumerate(seeds):
            for f in range(5):
                path = pdir / f"s{s}_f{f}" / "pdtc_preds.npz"
                if (
                    sha256_file(path)
                    != json.loads((path.parent / "lock.json").read_text())[path.name]
                ):
                    raise ValueError(path)
                with np.load(path, allow_pickle=False) as block:
                    np.testing.assert_array_equal(block["external_ids"], ext_ids)
                    np.testing.assert_array_equal(block["drugs"], drug_keys)
                    arr[si, f] = block[arm]
        preds[arm] = arr

    with np.load(pdir / "logreg_1306.npz") as lr:
        np.testing.assert_array_equal(lr["external_ids"], ext_ids)
        np.testing.assert_array_equal(lr["drugs"], drug_keys)
        preds["LogReg-1306"] = lr["preds"].astype(float)[None, ...]
    boot_auc, n_valid = bootstrap_macro(
        preds, drug_keys, truth, matched_models, "high_inhibition"
    )
    rows = []
    for k, arr in preds.items():
        pd_list, sf_auc, sf_aupr, sf_ap, sf_rho = score_model_per_drug(
            arr, drug_keys, truth, "high_inhibition"
        )
        ens_arr = arr.mean(axis=(0, 1), keepdims=True)
        _, ens_auc, ens_aupr, _, _ = score_model_per_drug(
            ens_arr, drug_keys, truth, "high_inhibition"
        )
        b = boot_auc[k]
        gt50 = int(sum(1 for r in pd_list if r["auroc"] > 0.5))
        rows.append(
            [
                k,
                int(arr.shape[0] * arr.shape[1]),
                float(sf_auc.mean()),
                float(np.quantile(b, 0.025)),
                float(np.quantile(b, 0.975)),
                float(ens_auc.mean()),
                float(sf_aupr.mean()),
                float(sf_ap.mean()),
                float(sf_rho.mean()),
                gt50,
                int(n_valid),
            ]
        )
        if k in neural_arms:
            pd.DataFrame(pd_list).to_csv(OUT / f"{k}_per_drug.csv", index=False)
    res_df = pd.DataFrame(
        rows,
        columns=[
            "model",
            "n_runs",
            "macro_auroc",
            "lo95",
            "hi95",
            "ens_macro_auroc",
            "macro_aupr",
            "macro_ap",
            "mean_spearman",
            "drugs_gt_05",
            "n_valid_draws",
        ],
    )
    res_df.to_csv(OUT / "pdtc50_summary.csv", index=False)

    c_pairs = [
        ("PathDRP_Frozen", "Backbone_Frozen"),
        ("PathDRP_UDA", "Backbone_UDA"),
        ("PathDRP_Frozen", "PathDRP_UDA"),
        ("PathDRP_Frozen", "LogReg-1306"),
        ("PathDRP_UDA", "LogReg-1306"),
    ]
    c_rows = []
    for lhs, rhs in c_pairs:
        d0 = float(
            res_df.loc[res_df.model == lhs, "macro_auroc"].iloc[0]
            - res_df.loc[res_df.model == rhs, "macro_auroc"].iloc[0]
        )
        db = boot_auc[lhs] - boot_auc[rhs]
        c_rows.append(
            [
                lhs,
                rhs,
                d0,
                float(np.quantile(db, 0.025)),
                float(np.quantile(db, 0.975)),
                int(n_valid),
            ]
        )
    c_df = pd.DataFrame(
        c_rows, columns=["lhs", "rhs", "delta_auroc", "lo95", "hi95", "n_valid_draws"]
    )
    c_df.to_csv(OUT / "pdtc50_contrasts.csv", index=False)

    # Drug-specificity diagnostic (matched drug head vs 49 off-diagonal heads!)
    spec_rows = []
    for k in (
        "PathDRP_Frozen",
        "Backbone_Frozen",
        "PathDRP_UDA",
        "Backbone_UDA",
        "LogReg-1306",
    ):
        r = drug_specificity_diagnostic(preds[k], drug_keys, truth, matched_models)
        r["model"] = k
        spec_rows.append(r)
    spec_df = pd.DataFrame(spec_rows)[
        [
            "model",
            "matched_auroc",
            "off_diag_auroc",
            "diff",
            "ci_lo",
            "ci_hi",
            "n_drugs_matched_higher",
            "n_valid_draws",
        ]
    ]
    spec_df.to_csv(OUT / "pdtc50_specificity.csv", index=False)

    print(res_df.to_string(index=False))
    if args.verify:
        reference = pd.read_csv(ROOT / "reference/data/pdtc_summary.csv").set_index(
            "model"
        )
        cols = ["macro_auroc", "macro_aupr", "macro_ap", "lo95", "hi95"]
        np.testing.assert_allclose(
            res_df[cols], reference.loc[res_df.model, cols], atol=1e-8, rtol=0
        )


if __name__ == "__main__":
    main()
