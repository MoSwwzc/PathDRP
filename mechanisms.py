"""Table V, 64-dimensional geometry, CCLE-only pathway probes and PCRA controls."""

from pathlib import Path
import argparse, json
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
import engine as core

ROOT = Path(__file__).resolve().parent


def mmd(x, y):
    def part(a, b, same):
        v = np.maximum(1 - a @ b.T, 0)
        k = np.mean([np.exp(-v / s) for s in (0.25, 0.5, 1.0, 2.0, 4.0)], 0)
        return (k.sum() - k.trace()) / (len(k) * (len(k) - 1)) if same else k.mean()

    x, y = normalize(x), normalize(y)
    return part(x, x, True) + part(y, y, True) - 2 * part(x, y, False)


def center(x, c):
    z = x.copy()
    for name in np.unique(c):
        z[c == name] -= x[c == name].mean(0)
    return z


def ctr(x, c, names):
    return normalize(np.array([x[c == name].mean(0) for name in names]))


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--models", type=Path, default=ROOT / "artifacts/frozen")
    ap.add_argument("--transdrp", type=Path)
    ap.add_argument("--identity", type=Path)
    ap.add_argument("--pretrain", type=Path, default=ROOT / "artifacts/pretrain")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    ctx = core.load_blind_data(args.data_dir, device=dev)
    xs, tissue = ctx["ds"][0]
    xt = core.load_eval_expression_only(
        args.data_dir, ctx["eval_ids"], dev, ctx["mu_ad"], ctx["sd_ad"]
    )
    meta = pd.read_csv(
        args.data_dir / "preprocessed/1000gene_features.csv",
        usecols=["Sample", "Tissue"],
        index_col=0,
    )
    ct = (
        meta.groupby(meta.index.str[:12])
        .Tissue.first()
        .loc[ctx["eval_ids"]]
        .str.strip()
        .to_numpy(str)
    )
    cs = np.char.strip(np.array(sorted(ctx["km"], key=ctx["km"].get))[tissue.numpy()])
    both = np.intersect1d(cs, ct)
    st = np.unique(cs)
    tt = np.unique(ct)
    assert len(both) == 18
    eligible = np.array([np.sum(ct == k) > 1 for k in ct])
    km = {k.strip(): v for k, v in ctx["km"].items()}
    ids = np.array([km[i] for i in ct])
    alln = len(km)
    weights = core.adaptive_pcra_prototypes(
        torch.eye(alln), ctx["s_counts"] > 0, ctx["s_counts"], ctx["g_fusion"]
    ).numpy()
    Y = np.concatenate([xs.numpy(), xt.numpy()]).astype(float)
    Y = ((Y - Y.mean(1, keepdims=True)) / Y.std(1, ddof=1, keepdims=True)) @ ctx[
        "pmat_t"
    ].numpy().astype(float)
    ys, yt = Y[: len(cs)], Y[len(cs) :]
    mu = ys.mean(0)
    sd = ys.std(0)
    Z = (Y - mu) / sd
    net = core.FeatMLP(1306, 64, [512, 256, 64], 0.2).eval()
    models = {"PathDRP": (args.models, "PathDRP.pt")}
    if args.transdrp:
        models["TransDRP"] = (args.transdrp, "TransDRP.pt")
    if args.identity:
        models["Identity"] = (args.identity, "Identity.pt")
    probe = []
    native = []
    profile = []
    pairs = []
    points = []
    decoder = []
    for seed in core.SEEDS:
        pre = torch.load(
            args.pretrain / f"pre_{seed}_ep100.pt",
            map_location="cpu",
            weights_only=True,
        )
        net.load_state_dict(pre["encoder"])
        with torch.no_grad():
            fixed = ctr(net(xs).numpy().astype(float), cs, st)
        for fold in range(5):
            for name, (root, file) in models.items():
                path = root / f"s{seed}_f{fold}" / file
                if (
                    core.sha256_file(path)
                    != json.loads((path.parent / "lock.json").read_text())[file]
                ):
                    raise ValueError(path)
                obj = torch.load(path, weights_only=True, map_location="cpu")
                state = obj["net"] if "net" in obj else obj["ema_net"]
                net.load_state_dict(
                    {k[8:]: v for k, v in state.items() if k.startswith("encoder.")}
                )
                with torch.no_grad():
                    x, t = [net(v).numpy().astype(float) for v in (xs, xt)]
                anchor = ctr(t, ct, tt) @ fixed.T
                live = ctr(t, ct, tt) @ ctr(x, cs, st).T
                if name != "TransDRP":
                    for i, a in enumerate(tt):
                        for j, b in enumerate(st):
                            if a != b:
                                pairs.append(
                                    [
                                        name,
                                        a,
                                        b,
                                        weights[km[a], km[b]],
                                        anchor[i, j],
                                        live[i, j],
                                    ]
                                )
                if name == "Identity":
                    continue
                g = ctr(t, ct, both) @ ctr(x, cs, both).T
                neighbors = (
                    NearestNeighbors(n_neighbors=10, metric="cosine", algorithm="brute")
                    .fit(t)
                    .kneighbors(return_distance=False)
                )
                acc = np.mean(
                    [np.bincount(row).argmax() for row in ids[neighbors]] == ids
                )
                w = np.linalg.svd(t - t.mean(0), compute_uv=False) ** 2
                w = w / w.sum()
                same = np.diag(g).mean()
                other = g[~np.eye(len(g), dtype=bool)].mean()
                native.append(
                    [
                        name,
                        seed,
                        fold,
                        same,
                        other,
                        same - other,
                        mmd(x, t),
                        acc,
                        silhouette_score(t[eligible], ct[eligible], metric="cosine"),
                        np.exp(-np.sum(w * np.log(w))),
                    ]
                )
                X = np.c_[x, np.ones(len(x))]
                V = np.c_[t, np.ones(len(t))]
                wt = np.linalg.solve(X.T @ X + 0.01 * np.eye(X.shape[1]), X.T)
                h = (X * wt.T).sum(1)
                loo = ys - (ys - X @ (wt @ ys)) / (1 - h[:, None])
                pred = V @ (wt @ ys)
                val = np.c_[
                    r2(ys, loo), r2(yt, pred), r2(center(yt, ct), center(pred, ct))
                ]
                for k, p in enumerate(ctx["pnames"]):
                    probe.append([name, seed, fold, p, *val[k]])
                    if name == "PathDRP":
                        decoder.append(
                            [
                                seed,
                                fold,
                                p,
                                float(obj["pw_dec"]["bias"][k]),
                                *obj["pw_dec"]["weight"][k].tolist(),
                            ]
                        )
                hat = (np.r_[loo, pred] - mu) / sd
                r = (
                    normalize(Z - Z.mean(1, keepdims=True))
                    * normalize(hat - hat.mean(1, keepdims=True))
                ).sum(1)
                rmse = np.sqrt(((hat - Z) ** 2).mean(1))
                for domain, i in [
                    ("Cell line", slice(0, len(x))),
                    ("Patient", slice(len(x), None)),
                ]:
                    profile.append(
                        [name, seed, fold, domain, r[i].mean(), rmse[i].mean()]
                    )
                points.append(
                    pd.DataFrame(
                        dict(model=name, sample=np.arange(len(Y)), r=r, rmse=rmse)
                    )
                )

    def save(rows, fields, key, index):
        v = pd.DataFrame(rows, columns=fields.split())
        v.to_csv(out / (key + ".csv"), index=False)
        if args.verify:
            q = pd.read_csv(ROOT / "reference/data" / (key + ".csv")).set_index(
                index.split()
            )
            a = v.set_index(index.split())
            np.testing.assert_allclose(a, q.loc[a.index, a.columns], rtol=0, atol=2e-6)
        return v

    save(
        native,
        "model seed fold same other gap mmd2 vote10 silhouette effective_cov_rank",
        "native_runs",
        "model seed fold",
    )
    save(
        probe,
        "model seed fold pathway source_R2 R2 within_R2",
        "readout_runs",
        "model seed fold pathway",
    )
    f = save(
        profile,
        "model seed fold domain r rmse",
        "domain_checks",
        "model seed fold domain",
    )
    print(f.groupby(["model", "domain"])[["r", "rmse"]].mean())
    pd.concat(points).groupby(["model", "sample"]).mean().to_csv(
        out / "profile_coordinates.csv"
    )
    pd.DataFrame(
        decoder,
        columns=["seed", "fold", "pathway", "bias"] + [f"w{i + 1}" for i in range(64)],
    ).to_csv(out / "decoder.csv", index=False)
    mat = (
        pd.DataFrame(
            pairs, columns=["model", "tissue", "source", "coef", "anchor", "live"]
        )
        .groupby(["tissue", "source", "coef", "model"])
        .mean()
        .unstack()
    )
    assert len(mat) == 582
    if args.identity:
        for k in ("anchor", "live"):
            mat[(k, "difference")] = mat[(k, "PathDRP")] - mat[(k, "Identity")]
        print(mat.groupby(mat.index.get_level_values("coef") > 0).mean())
    mat.columns = ["_".join(k) for k in mat.columns]
    mat.to_csv(out / "relationships.csv")


if __name__ == "__main__":
    main()
