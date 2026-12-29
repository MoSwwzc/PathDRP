"""Table VI and Table S4. This evaluation requires local outcomes after model freezing."""

from pathlib import Path
import argparse, json
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata, false_discovery_control
from models import FeatMLP
from pathway_mechanism import _load_gene_sets, _pathway_matrix
from engine import sha256_file

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, required=True)
parser.add_argument("--labels", type=Path, required=True)
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("--models", type=Path, default=root / "artifacts/frozen")
parser.add_argument("--verify", action="store_true")
args = parser.parse_args()
out = args.out_dir
out.mkdir(exist_ok=True, parents=True)
expected = json.loads((root / "data/inputs.json").read_text())
for key in (
    "TCGA_labels.csv",
    "preprocessed/1000gene_features.csv",
    "h.all.v2026.1.Hs.symbols.gmt",
):
    if (
        sha256_file(args.labels if key == "TCGA_labels.csv" else args.data_dir / key)
        != expected[key]
    ):
        raise ValueError(key)
torch.set_num_threads(1)
lab = pd.read_csv(args.labels, index_col=0).sort_index()
raw = pd.read_csv(args.data_dir / "preprocessed/1000gene_features.csv", index_col=0)
t = raw[raw.index.str.startswith("TCGA")].drop(columns="Tissue")
mask = t.index.str[:12].isin(lab.index)
pool = t[~mask]
assert len(pool) == 8611
xe = (t[mask] - pool.mean()) / pool.std(ddof=0).replace(0, 1)
xe = torch.tensor(
    xe.groupby(xe.index.str[:12]).mean().loc[lab.index].values, dtype=torch.float32
)
gm = args.data_dir / "h.all.v2026.1.Hs.symbols.gmt"
names, _, _ = _pathway_matrix(t.columns.tolist(), _load_gene_sets(gm), 3)
hat = np.zeros((len(lab), len(names)))
net = FeatMLP(xe.shape[1], 64, [512, 256, 64], 0.2).eval()
decoder = torch.nn.Linear(64, len(names)).eval()
paths = sorted(args.models.glob("s*_f*/PathDRP.pt"))
assert len(paths) == 25
with torch.no_grad():
    for f in paths:
        if sha256_file(f) != json.loads((f.parent / "lock.json").read_text())[f.name]:
            raise ValueError(f)
        c = torch.load(f, map_location="cpu", weights_only=True)
        net.load_state_dict(
            {k[8:]: v for k, v in c["ema_net"].items() if k.startswith("encoder.")}
        )
        decoder.load_state_dict(c["pw_dec"])
        hat += decoder(net(xe)).numpy() / len(paths)

print("Pathways", len(names), "models", len(paths), flush=True)
# Within each drug and cancer type, scores have midranks centered on the null mean.
# The sum for cases is exactly the winning-pair count minus 1/2 times the comparable pairs.
# Randomize labels with the observed number of cases in each stratum held fixed.
B = 100000
rng = np.random.default_rng(240022)
res = []
for ep, pos in [
    ("CR", ["Complete Response"]),
    ("CR_PR", ["Complete Response", "Partial Response"]),
]:
    for drug in lab.columns[1:]:
        q = lab[drug].notna().values
        C = lab.Cancer.str.strip().values[q]
        y = lab.loc[q, drug].isin(pos).to_numpy(int)
        X = hat[q]
        groups = []
        den = 0
        obs = np.zeros(len(names))
        for c in sorted(set(C)):
            i = C == c
            n = i.sum()
            n1 = y[i].sum()
            if n1 == 0 or n == n1:
                continue
            den += n1 * (n - n1)
            rc = rankdata(X[i], axis=0, method="average") - (n + 1) / 2
            obs += y[i] @ rc
            groups.append((n, n1, rc))
        counts = np.zeros(len(names))
        for offset in range(0, B, 2500):
            m = min(2500, B - offset)
            null = np.zeros((m, len(names)))
            for n, k, r in groups:
                i = np.argpartition(rng.random((m, n)), k - 1, axis=1)[:, :k]
                pick = np.zeros((m, n))
                np.put_along_axis(pick, i, 1.0, axis=1)
                null += pick @ r
            counts += (np.abs(null) >= np.abs(obs)).sum(0)
        res.extend(
            zip(
                [ep] * len(names),
                [drug] * len(names),
                names,
                0.5 + obs / den,
                (counts + 1) / (B + 1),
            )
        )
result = pd.DataFrame(
    res, columns=["endpoint", "drug", "pathway", "recalc_auc", "p_perm"]
)
result["q_perm"] = result.groupby("endpoint").p_perm.transform(
    lambda x: false_discovery_control(x.values)
)

result.to_csv(out / "pathways.csv", index=False)
print(
    result.assign(significant=result.q_perm < 0.05)
    .groupby("endpoint")
    .significant.sum()
)
if args.verify:
    ref = pd.read_csv(root / "reference/data/gene_sets.csv")
    idx = ["endpoint", "drug", "pathway"]
    pd.testing.assert_frame_equal(
        result.sort_values(idx).reset_index(drop=True),
        ref[result.columns].sort_values(idx).reset_index(drop=True),
        atol=1e-10,
        rtol=0,
    )
    print("All 882 pathway association estimates and p and q values verified")
