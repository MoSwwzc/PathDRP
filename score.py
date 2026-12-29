"""Score frozen logits. Run in a new process after checkpoint and prediction export."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, f1_score
import engine as e

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference/data"


def frozen():
    runs = []
    for seed in e.SEEDS:
        for fold in range(e.FOLDS):
            folder = ROOT / "artifacts/frozen" / f"s{seed}_f{fold}"
            p = folder / "scores.npy"
            if (
                e.sha256_file(p)
                != json.loads((folder / "lock.json").read_text())[p.name]
            ):
                raise ValueError(p)
            runs.append(np.load(p, allow_pickle=False))
    return np.stack(runs)


def detailed(arr, lab, draws):
    if arr.shape[1:] != (len(lab), len(e.DRUGS)) or not np.isfinite(arr).all():
        raise ValueError("Invalid scores")
    cancers = lab.Cancer.str.strip().to_numpy(str)
    rows = []
    perms = []
    strata = {}
    for i, row in enumerate(lab[e.DRUGS].notna().values):
        strata.setdefault((cancers[i], tuple(row)), []).append(i)
    rng = np.random.default_rng(202409)
    order = np.tile(np.arange(len(lab), dtype=np.int32), (draws, 1))
    for group in strata.values():
        if len(group) > 1:
            g = np.asarray(group)
            order[:, g] = g[rng.random((draws, len(g))).argsort(1)]
    for ep, pos in [("CR", e.CR_POS), ("CR_PR", e.CR_PR_POS)]:
        null = np.zeros(draws)
        obs = 0
        for j, d in enumerate(e.DRUGS):
            mask = lab[d].notna().values
            yy = lab[d].isin(pos).to_numpy(int)
            y = yy[mask]
            p = arr[:, mask, j]
            auc = np.mean([roc_auc_score(y, v) for v in p])
            aupr = np.mean([e.trapezoidal_aupr(y, v) for v in p])
            coef = np.zeros(len(lab))
            shift = den = 0
            for c in np.unique(cancers[mask]):
                k = np.flatnonzero(mask & (cancers == c))
                n = yy[k].sum()
                if n == 0 or n == len(k):
                    continue
                coef[k] = rankdata(arr[:, k, j], axis=1).mean(axis=0)
                shift += n * (n + 1) / 2
                den += n * (len(k) - n)
            within = (yy @ coef - shift) / den
            obs += within / 9
            null += (yy[order[:, mask]] @ coef[mask] - shift) / (9 * den)
            rows.append(
                dict(
                    endpoint=ep,
                    drug=d,
                    n=len(y),
                    prevalence=y.mean(),
                    auc=auc,
                    aupr=aupr,
                    within=within,
                    acc_05=np.mean((p >= 0) == y),
                    f1_05=np.mean([f1_score(y, v >= 0, zero_division=0) for v in p]),
                )
            )
        hits = (null >= obs - 1e-12).sum()
        perms.append(
            dict(
                endpoint=ep,
                observed=obs,
                draws=draws,
                mean_null=null.mean(),
                max_null=null.max(),
                hits=hits,
                p=(1 + hits) / (draws + 1),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(perms)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument(
        "--predictions",
        type=Path,
        help="inferred.npz from new fit. Omit to score released arrays.",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.draws <= 0:
        raise ValueError("Need positive permutation count")
    if (
        e.sha256_file(args.labels)
        != json.loads((ROOT / "data/inputs.json").read_text())["TCGA_labels.csv"]
    ):
        raise ValueError("Label file hash mismatch")
    if args.predictions:
        with np.load(args.predictions, allow_pickle=False) as f:
            arr = {k: f[k] for k in f.files}
    else:
        arr = {"PathDRP": frozen()}
    lab = pd.read_csv(args.labels).set_index("Patient").sort_index()
    assert (
        lab.index.is_unique
        and len(lab) == 1186
        and lab[e.DRUGS].notna().sum().sum() == 1807
    )
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    all_scores = []
    for name, z in arr.items():
        scores, perm = detailed(z, lab, args.draws if name == "PathDRP" else 1)
        scores["Method"] = name
        all_scores.append(scores)
        if name == "PathDRP":
            perm.to_csv(out / "conditional.csv", index=False)
            lookup = e.fold_isolated_oof_lookup_check(
                z, args.labels, lab.index.to_numpy(str)
            )
            lookup.to_csv(out / "lookup.csv", index=False)
            if args.verify:
                if z.shape != (25, 1186, 9) or args.draws != 10000:
                    raise ValueError("Incomplete frozen evaluation")
                r = (
                    pd.read_csv(REF / "tcga_drugs.csv")
                    .query("Method=='PathDRP'")
                    .sort_values(["endpoint", "drug"])
                )
                cols = ["auc", "aupr", "within", "acc_05", "f1_05"]
                diff = (
                    scores.sort_values(["endpoint", "drug"])[cols].values
                    - r[cols].values
                )
                print(
                    "Per-metric maximum absolute errors",
                    dict(zip(cols, np.max(abs(diff), axis=0).tolist())),
                    flush=True,
                )
                np.testing.assert_allclose(diff, 0, atol=1e-10)
                ref = (
                    pd.read_csv(REF / "lookup_drugs.csv")
                    .groupby("endpoint")
                    .mean(numeric_only=True)
                )
                np.testing.assert_allclose(
                    lookup[
                        [
                            "model_oof_ov",
                            "lookup_oof_ov",
                            "model_oof_within",
                            "lookup_oof_within",
                        ]
                    ],
                    ref[["path", "lookup", "path_within", "lookup_within"]],
                    rtol=0,
                    atol=1e-10,
                )
                c = ["observed", "p", "hits", "mean_null", "max_null"]
                np.testing.assert_allclose(
                    perm[c], pd.read_csv(REF / "permutation.csv")[c], atol=1e-10, rtol=0
                )
    table = pd.concat(all_scores)
    table.to_csv(out / "drugs.csv", index=False)
    macro = table.groupby(["Method", "endpoint"])[
        ["auc", "aupr", "within", "acc_05", "f1_05"]
    ].mean()
    macro.to_csv(out / "macro.csv")
    print(macro.to_string())
    ref = (
        pd.read_csv(REF / "tcga_macro.csv")
        .query("Method=='PathDRP'")
        .set_index(["Method", "endpoint"])[macro.columns]
    )
    delta = macro.loc[["PathDRP"]] - ref
    delta.to_csv(out / "difference_from_reference.csv")
    print("Max macro difference from frozen reference", abs(delta.values).max())


if __name__ == "__main__":
    main()
