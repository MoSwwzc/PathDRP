"""Audit release checksums, ranking, and published tables without fitting on patient outcomes."""

from pathlib import Path
import json, argparse, hashlib, csv
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"


def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def load(key):
    return pd.read_csv(REF / "data" / (key + ".csv"))


def table(key):
    return pd.read_csv(REF / "tables" / ("Table_" + key + ".csv"), encoding="utf-8-sig")


def compare_search(f):
    actual = pd.read_csv(f)
    expected = load("selection")
    z = actual.sort_values(["eligible", "composite"], ascending=False).reset_index(
        drop=True
    )
    np.testing.assert_array_equal(z.name, expected.name)
    np.testing.assert_array_equal(z.eligible, expected.eligible)
    cols = ["gdsc_ov", "gdsc_wt", "composite"]
    np.testing.assert_allclose(z[cols], expected[cols], atol=1e-7, rtol=0)
    print(
        "Table S7 order and eligibility match. Largest GDSC difference",
        abs(z[cols] - expected[cols]).max().max(),
        "largest unlabeled ridge difference",
        abs(z.ad_pw_ridge_R2 - expected.ad_pw_ridge_R2).max(),
    )


def check():
    files = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in files:
        sha, key = line.split("  ", 1)
        if digest(ROOT / key) != sha:
            raise ValueError("Checksum mismatch: " + key)
    print("SHA-256 verified", len(files), "release files")
    p = json.loads((ROOT / "protocol.json").read_text())
    assert (
        p["runs"] == list(range(4101, 4106))
        and p["folds"] == 5
        and p["fold_seed"] == 2024
        and p["epochs"] == [100, 400, 300]
    )
    assert len((ROOT / "data/genes.txt").read_text().splitlines()) == 1306
    blocks = pd.read_csv(ROOT / "artifacts/provenance.csv")
    assert list(zip(blocks.seed, blocks.fold)) == [
        (s, f) for s in p["runs"] for f in range(5)
    ]
    for r in blocks.itertuples():
        d = ROOT / "artifacts/frozen" / f"s{r.seed}_f{r.fold}"
        assert (
            digest(d / "PathDRP.pt") == r.checkpoint_sha256
            and digest(d / "scores.npy") == r.scores_sha256
        )
        z = np.load(d / "scores.npy", allow_pickle=False)
        assert z.shape == (1186, 9) and np.isfinite(z).all()
    tabs = list((REF / "tables").glob("*.csv"))
    assert len(tabs) == 62
    for f in tabs:
        with f.open(encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
            assert len(rows) > 1 and all(len(row) == len(rows[0]) for row in rows)
    d = load("tcga_drugs")
    cols = ["auc", "aupr", "within", "acc_05", "f1_05"]
    assert len(d) == 180
    m = d.groupby(["Method", "endpoint"])[cols].mean()
    mc = load("tcga_macro").set_index(["Method", "endpoint"])
    np.testing.assert_allclose(m, mc.loc[m.index, cols], atol=1e-10, rtol=0)
    for method, r in table("II_1").set_index("Method").iterrows():
        vals = np.r_[m.loc[method, "CR"].values[:3], m.loc[method, "CR_PR"].values[:3]]
        np.testing.assert_allclose(r.to_numpy(float)[1:], vals, atol=5.01e-5, rtol=0)
    for k, metric in zip("abcde", cols):
        for j, ep in enumerate(["CR", "CR_PR"], 1):
            t = table("S3" + k + "_" + str(j))
            r = d[d.endpoint == ep].pivot(index="drug", columns="Method", values=metric)
            np.testing.assert_allclose(
                t.iloc[:-1, 2:],
                r.loc[table("I_2").Drug.iloc[:-1], t.columns[2:]],
                atol=0.000501,
                rtol=0,
            )
    assert (load("paired").lo_bonf6 > 0).all()
    all8 = load("all_comparisons")
    assert len(all8) == 48 and all8.rhs.nunique() == 8
    assert int((all8.lo_bonf8 > 0).sum()) == 46
    replay = load("search_folds")
    assert (
        len(replay) == 50
        and replay.seed.eq(4101).all()
        and replay.groupby("name").fold.nunique().eq(5).all()
    )
    cols = [
        "gdsc_ov",
        "gdsc_wt",
        "ad_same_cos",
        "ad_eff_rank",
        "ad_pw_ridge_R2",
    ]
    means = replay.groupby("name")[cols].mean()
    np.testing.assert_allclose(
        means,
        load("search_replay").set_index("name").loc[means.index, cols],
        rtol=0,
        atol=1e-10,
    )
    assert len(load("table_ii_factorial_8arm_ci")) == 16
    assert load("gene_sets").query("q_perm<0.05").groupby(
        "endpoint"
    ).size().tolist() == [52, 45]
    assert int(load("cohort").iloc[-1].n) == 1807 and load("pdtc_drugs").n.sum() == 926
    ranks = load("selection")
    np.testing.assert_array_equal(
        ranks.composite.rank(ascending=False).astype(int),
        table("S7_2")["Rank by source sum"],
    )
    np.testing.assert_allclose(
        ranks.composite, table("S7_1")["Sum"], rtol=0, atol=0.00000501
    )
    print(
        "Verified 25 frozen blocks, 62 table files, 180 drug rows, S7 ranking, dual endpoints and cohort counts"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=Path)
    args = ap.parse_args()
    check()
    if args.search:
        compare_search(args.search)
