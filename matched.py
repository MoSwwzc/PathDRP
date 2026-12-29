"""Local matched source-label and patient exclusion reruns using the bundled external UDA adapters."""

from __future__ import annotations
import os
import sys
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

import hashlib
import engine as core
from baselines import load, other, scripts

V = Path(__file__).resolve().parent
ROOT = V
CFG = json.loads((V / "protocol.json").read_text())
OUT = Path(os.environ.get("PATHDRP_OUT", V / "outputs")).resolve()
D = core.DRUGS
F = core.FOLDS
core.install_label_guard()
DATA = Path(os.getenv("PATHDRP_DATA", ROOT / "data")).resolve()
GMT = Path(os.getenv("PATHDRP_GMT", DATA / "h.all.v2026.1.Hs.symbols.gmt")).resolve()
LABEL = DATA / "TCGA_labels.csv"
GEX = DATA / "preprocessed/1000gene_features.csv"
G = DATA / "raw_dat/GDSC"
SOURCES = [G / f"GDSC{i}_fitted_dose_response_25Feb20.csv" for i in (1, 2)]
CCLE = DATA / "raw_dat/CCLE/sample_info.csv"
GD = G / "gdsc_cell_line_annotation.csv"
SMILES = G / "drug_smiles.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def source(ids):
    tables = []
    for path in SOURCES:
        a = pd.read_csv(path, usecols=["COSMIC_ID", "DRUG_NAME", "Z_SCORE"])
        a["drug"] = a.DRUG_NAME.str.lower().map({k.lower(): k for k in D})
        tables.append(a.groupby(["COSMIC_ID", "drug"]).Z_SCORE.mean())
    a, b = tables
    both = pd.concat([a.drop(b.index, errors="ignore"), b]).unstack()[D]
    mapping = (
        pd.read_csv(CCLE, usecols=["ModelID", "COSMICID"])
        .dropna()
        .set_index("COSMICID")
    )
    mapping = mapping.loc[mapping.index.isin(pd.read_csv(GD, index_col=1).index)]
    matched = mapping.loc[mapping.index.isin(both.index) & mapping.ModelID.isin(ids)]
    if not matched.index.is_unique or not matched.ModelID.is_unique:
        raise ValueError("Ambiguous COSMIC/ModelID mapping")
    z = both.loc[matched.index].set_axis(matched.ModelID).sort_index()
    print(
        "GDSC1, GDSC2, overlapping pairs, mapped lines:",
        len(a),
        len(b),
        len(a.index.intersection(b.index)),
        len(z),
    )
    return (z < 0).astype(float).where(z.notna())


def features():
    x = pd.read_csv(GEX, index_col=0)
    x.Tissue = x.Tissue.str.strip()
    assert x.index.is_unique and not x.isna().any().any()
    tc = x.index.str.startswith("TCGA")
    return x.loc[~tc].copy(), x.loc[tc].copy()


def scale(train, other):
    cols = train.columns.drop("Tissue")
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)

    def apply(df):
        return ((df[cols] - mu) / sd).assign(Tissue=df.Tissue)

    return apply(train), apply(other)


def main() -> None:
    f = int(sys.argv[1])
    tag = sys.argv[2]
    smoke = "--smoke" in sys.argv[3:]
    dev = torch.device("cpu")
    seed = int(sys.argv[3])
    assert seed in CFG["runs"] and 0 <= f < F
    block = 10 * seed + f
    wd = OUT / "matched" / f"s{seed}_f{f}"
    wd.mkdir(exist_ok=True, parents=True)
    os.chdir(wd)

    lines, t = features()
    y = source(lines.index)
    y = y.loc[lines.index.intersection(y.index)]
    tr, va = list(KFold(F, shuffle=True, random_state=CFG["fold_seed"]).split(y))[f]
    lab = y.iloc[tr]

    s, _ = scale(lines.loc[lab.index], lines.loc[y.index[va]])
    excl_path = DATA / "exclude.csv"
    ids = pd.read_csv(excl_path).Patient.sort_values()
    mask = t.index.str[:12].isin(ids)
    pool, ev = scale(t[~mask], t[mask])
    pool = pool.drop(columns="Tissue")
    test = ev.drop(columns="Tissue").groupby(ev.index.str[:12]).mean()
    assert set(ids) == set(test.index) and len(pool) == 8611
    assert not (set(pool.index.str[:12]) & set(test.index))
    s = s.drop(columns="Tissue")

    drugs_run = D[:1] if smoke else D
    rows = pd.DataFrame(
        {
            "patient": np.tile(ids, len(drugs_run)),
            "drug_name": np.repeat(drugs_run, len(ids)),
        }
    )
    m = load(tag)
    assert list(m.DRUGS) == D
    m.OUT_DIR = wd
    m.TRANSDRP_DATA = DATA
    m.set_seed(block)
    start = time.monotonic()

    def save(name: str, values: list) -> None:
        v = np.stack(values, axis=1)
        assert v.shape == (len(ids), len(drugs_run)) and np.isfinite(v).all()
        suffix = "_smoke.npz" if smoke else ".npz"
        path = wd / (name + suffix)
        np.savez_compressed(
            path,
            z=v,
            patients=np.array(ids, str),
            drugs=drugs_run,
            fold=f,
            seed=seed,
            block=block,
            train=np.array(lab.index, str),
        )
        meta = dict(
            prediction=sha(path),
            worker=sha(Path(__file__)),
            implementation=sha(other / scripts[tag]),
            exclusions=sha(excl_path),
            config=sha(V / "protocol.json"),
            smoke=smoke,
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(name, f, "frozen", round(time.monotonic() - start, 1), flush=True)

    if not smoke and torch.cuda.is_available():
        from baselines.cuda_fit import run

        for name, values, weights in run(m, tag, s, lab, pool, test, block, f):
            torch.save(weights, wd / (name + ".pt"))
            save(name, list(values.T))
        return
    if tag == "adapters":
        ep_arg = (
            ["--epochs", "2", "--batch-size", "256"]
            if smoke
            else ["--batch-size", "512"]
        )
        sys.argv = [
            str(other / scripts[tag]),
            "--seed",
            str(block),
            "--device",
            "cpu",
            *ep_arg,
        ]
        args = m.parse_args()
        pairs = (
            lab.rename_axis(index="sample", columns="drug_name")
            .stack()
            .dropna()
            .rename("y")
            .reset_index()
        )
        assert len(pairs) == int(lab.notna().sum().sum()) and set(pairs.y) == {0, 1}
        pairs["fold"] = -1
        pool_use = pool.iloc[:256] if smoke else pool
        data = m.DataBundle(s, pool_use, m.make_drug_fingerprints(), pairs)
        assert data.fps.sum(axis=1).gt(0).all()
        for method in args.methods.split(","):
            name = method.split("_")[0]
            m.set_seed(block)
            model, hist = m.train_fold(method, f, data, args, dev)
            hist.to_csv(wd / (name + ("_smoke.csv" if smoke else ".csv")), index=False)
            torch.save(
                model.state_dict(), wd / (name + ("_smoke.pt" if smoke else ".pt"))
            )
            parts = []
            model.eval()
            with torch.no_grad():
                for d in drugs_run:
                    x, drug = m.pair_arrays(rows[rows.drug_name == d], test, data.fps)
                    probs = []
                    for bx, bd in m.make_loader(
                        x, drug, batch_size=512, shuffle=False, seed=args.seed
                    ):
                        logits = model.target_logits(bx, bd)[0]
                        probs.extend(torch.sigmoid(logits).reshape(-1).tolist())
                    parts.append(probs)
            save(name, parts)
    elif tag in ["codeae", "wiser"]:
        args = SimpleNamespace(
            batch_size=128,
            epochs=2 if smoke else 300,
            ft_epochs=2 if smoke else 200,
            pretrain_epochs=2 if smoke else 100,
            lr=1e-4,
            pretrain_lr=1e-4,
            ft_lr=1e-4,
            weight_decay=1e-4,
            dropout=0.1,
            latent_dim=128,
            inv_temp=1.0,
            log_every=50,
        )
        pool_use = pool.iloc[:256] if smoke else pool
        if tag == "codeae":
            encoder = m.pretrain(s, pool_use, args, dev, f)
            torch.save(
                encoder.state_dict(),
                wd
                / ("codeae_pretrained_smoke.pt" if smoke else "codeae_pretrained.pt"),
            )
        parts = []
        for d in drugs_run:
            ix = np.arange(lab[d].notna().sum())
            if tag == "wiser":
                pred = m.run_drug_fold(s, test, lab, rows, d, "blind", f, ix, args, dev)
            else:
                pred = m.run_fold_drug(encoder, s, test, lab, rows, d, f, ix, args, dev)
            np.testing.assert_array_equal(pred.patient, ids)
            parts.append(pred.score.to_numpy())
            print(tag, d, round(time.monotonic() - start, 1), flush=True)
        save(tag, parts)
    elif tag == "scdeal":
        args = SimpleNamespace(
            seed=block,
            force=True,
            device="cpu",
            max_source_rows=None,
            max_target_train=256 if smoke else None,
            valid_size=0.2,
            batch_size=128,
            bottleneck=128,
            encoder_h_dims=[512, 256],
            predictor_h_dims=[128, 64],
            dropout=0.1,
            ae_epochs=2 if smoke else 30,
            predictor_epochs=2 if smoke else 30,
            adapter_epochs=2 if smoke else 30,
            ae_lr=1e-3,
            predictor_lr=1e-3,
            adapter_lr=1e-3,
            weight_decay=1e-5,
            dae_mask_prob=0.2,
            mmd_weight=0.25,
            mmd_gamma=1000.0,
        )

        def mapped_source(expr, d, *_):
            return (
                lab[d]
                .dropna()
                .rename_axis("sample")
                .rename("source_label")
                .reset_index()
            )

        m.load_source_rows = mapped_source
        pool_use = pool.iloc[:256] if smoke else pool
        parts = []
        for d in drugs_run:
            target = pd.concat(
                [
                    pd.DataFrame({"patient": pool_use.index, "fold": -1}),
                    pd.DataFrame({"patient": test.index, "fold": f}),
                ],
                ignore_index=True,
            )
            target["drug_name"] = d
            target["sample"] = target.patient
            target["response"] = -1
            target["response_description"] = "masked"
            pred = m.train_one(
                "blind", f, d, s, pd.concat([pool_use, test]), target, args
            )
            np.testing.assert_array_equal(pred.patient, ids)
            parts.append(pred.score.to_numpy())
            print(tag, d, round(time.monotonic() - start, 1), flush=True)
        save(tag, parts)
    else:
        raise ValueError(f"Unsupported baseline tag: {tag}")


if __name__ == "__main__":
    main()
