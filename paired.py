"""Recalculate paired comparisons by resampling patients and seeds together."""

import argparse, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from score import frozen
from engine import DRUGS as D, SEEDS, sha256_file

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference/data"


@njit(nogil=True, error_model="numpy")
def calculate(order, ends, y, c, w, k):
    out = np.zeros((len(w), 5))
    for i in range(len(w)):
        cp = np.zeros(k)
        cn = np.zeros(k)
        pp = nn = wins = same = area = 0.0
        prev = 1.0
        start = 0
        for stop in ends:
            dp = dn = 0.0
            for pos in range(start, stop):
                j = order[pos]
                if y[j]:
                    dp += w[i, j]
                    cp[c[j]] += w[i, j] * 0.5
                else:
                    dn += w[i, j]
            for pos in range(start, stop):
                j = order[pos]
                if not y[j]:
                    same += w[i, j] * cp[c[j]]
                    cn[c[j]] += w[i, j]
            for pos in range(start, stop):
                j = order[pos]
                if y[j]:
                    cp[c[j]] += w[i, j] * 0.5
            start = stop
            wins += dn * (pp + 0.5 * dp)
            pp += dp
            nn += dn
            precision = pp / (pp + nn) if pp + nn > 0 else 1.0
            area += 0.5 * (precision + prev) * dp
            prev = precision
        count = pp * nn
        out[i, 0] = wins / count
        out[i, 1] = area / pp
        out[i, 2] = same / (cp * cn).sum()
        out[i, 3] = same / count
        out[i, 4] = (wins - same) / count
    return out


def calc(y, z, c, w):
    order = np.argsort(-z)
    stops = np.r_[np.flatnonzero(np.diff(z[order])) + 1, len(z)]
    return calculate(order, stops, y, c, w, int(c.max() + 1))


def run_drug(job):
    ep, j = job
    d = D[j]
    keep = lab[d].notna().values
    y = lab.loc[keep, d].isin(ends[ep]).to_numpy(int)
    cat = pd.factorize(lab.loc[keep, "Cancer"].str.strip())[0]
    w = np.ascontiguousarray(W[:, keep])
    frames = []
    res = {}
    for name, allz in models.items():
        z = allz[:, :, keep, j]
        runs = []
        for s, rep in enumerate(z):
            scores = []
            for f, v in enumerate(rep):
                a = calc(y, v, cat, w)
                if s == 0 and f == 0:
                    p, r, _ = precision_recall_curve(y, v)
                    np.testing.assert_allclose(
                        a[0, :2], [roc_auc_score(y, v), auc(r, p)], atol=1.0e-12, rtol=0
                    )
                frames.append([ep, d, name, SEEDS[s], f, *a[0]])
                scores.append(a)
            runs.append(np.mean(scores, axis=0))
        res[name] = (np.stack(runs, 1) * S[:, :, None]).sum(1)
    return ep, d, res, frames


keys = ["auc", "aupr", "within", "same_part", "cross_part"]
ends = {"CR": ["Complete Response"], "CR_PR": ["Complete Response", "Partial Response"]}


def read(path, field):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["patients"], lab.index)
        np.testing.assert_array_equal(data["drugs"], D)
        z = data[field].astype(float)
        assert np.isfinite(z).all()
        return z


def baseline(root, filename, field):
    return np.stack(
        [
            [read(root / f"s{seed}_f{f}" / filename, field) for f in range(5)]
            for seed in SEEDS
        ]
    )


def deep(path):
    frame = pd.read_csv(path).query("protocol=='PR0'")
    predictions = []
    for f in range(5):
        z = (
            frame[frame.fold == f]
            .pivot(index="sample", columns="drug", values="pred_prob")
            .reindex(index=lab.index, columns=D)
        )
        if not np.isfinite(z.values[lab[D].notna().values]).all():
            raise ValueError("Missing DeepSADR predictions for observed outcomes")
        predictions.append(z.fillna(0).values)
    return np.array(predictions)


def main():
    global lab, models, W, S
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("labels", "transdrp", "out-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("matched", "macb", "deep", "predictions"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (
        sha256_file(a.labels)
        != json.loads((ROOT / "data/inputs.json").read_text())["TCGA_labels.csv"]
    ):
        raise ValueError("Label hash")
    lab = pd.read_csv(a.labels, index_col="Patient").sort_index()
    z = (
        frozen()
        if not a.predictions
        else np.load(a.predictions, allow_pickle=False)["PathDRP"]
    )
    assert z.shape == (25, 1186, 9) and np.isfinite(z).all()
    lhs = "PathDRP"
    rhs = "TransDRP"
    models = {
        lhs: z.astype(float).reshape(5, 5, 1186, 9),
        rhs: baseline(a.transdrp, "pred.npz", rhs),
    }
    if any([a.matched, a.macb, a.deep]):
        if not all([a.matched, a.macb, a.deep]):
            p.error("Provide --matched, --macb and --deep together.")
        for n in ["DruID", "GANDALF", "wiser", "scdeal", "codeae"]:
            models["base_" + n] = baseline(a.matched, n + ".npz", "z")
        # Five-fold baselines share their estimates across seed draws.
        for n, arr in [("deepsadr", deep(a.deep)), ("macb_iso", read(a.macb, "preds"))]:
            assert arr.shape == (5, 1186, 9)
            models["base_" + n] = np.broadcast_to(arr, (5, *arr.shape))
    rng = np.random.default_rng(202409)
    W = np.vstack(
        [
            np.ones(len(lab)),
            rng.multinomial(len(lab), np.ones(len(lab)) / len(lab), 5000),
        ]
    )
    S = np.vstack([np.ones(5), rng.multinomial(5, np.ones(5) / 5, 5000)]) / 5.0
    calc(np.array([0, 1]), np.array([0.0, 1.0]), np.array([0, 0]), W[:2, :2].copy())
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs = list(pool.map(run_drug, [(ep, j) for ep in ends for j in range(9)]))
    frames = []
    for ep in ends:
        vals = {
            n: np.nanmean(np.stack([v[n] for e, _, v, _ in jobs if e == ep]), axis=0)
            for n in models
        }
        for name in models:
            if name == lhs:
                continue
            for j, key in enumerate(keys[:3]):
                x = vals[lhs][:, j] - vals[name][:, j]
                row = dict(endpoint=ep, lhs=lhs, rhs=name, metric=key, delta=x[0])
                valid = x[1:][np.isfinite(x[1:])]
                for n, suffix in [
                    (1, "95"),
                    (6, "_bonf6"),
                    (8, "_bonf8"),
                    (48, "_bonf48"),
                ]:
                    row["lo" + suffix], row["hi" + suffix] = np.quantile(
                        valid, [0.025 / n, 1 - 0.025 / n]
                    )
                frames.append(row)
    table = pd.DataFrame(frames)
    a.out_dir.mkdir(exist_ok=True, parents=True)
    for key in ["paired", "all_comparisons"] if len(models) == 9 else ["paired"]:
        expected = pd.read_csv(REF / (key + ".csv"))
        ix = ["endpoint", "lhs", "rhs", "metric"]
        data = table[table.rhs == rhs] if key == "paired" else table
        result = data[expected.columns].sort_values(ix).reset_index(drop=True)
        result.to_csv(a.out_dir / (key + ".csv"), index=False)
        if a.verify:
            pd.testing.assert_frame_equal(
                result,
                expected.sort_values(ix).reset_index(drop=True),
                atol=1e-10,
                rtol=0,
            )
            print(key, len(result), "paired comparisons verified")


if __name__ == "__main__":
    main()
