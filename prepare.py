"""Create a training-only directory from the licensed benchmark files. Never export patient records."""

import argparse, hashlib, json, shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def sha(f):
    with f.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def prepare(data, gmt, out):
    expected = json.loads((ROOT / "data/inputs.json").read_text())
    if (out / "TCGA_labels.csv").exists() or data.resolve() == out.resolve():
        raise ValueError("Choose a separate training directory")
    out.mkdir(exist_ok=True, parents=True)
    for name, digest in expected.items():
        src = gmt if name.endswith(".gmt") else data / name
        if sha(src) != digest:
            raise ValueError(f"Input bytes do not match the reference release: {name}")
        if name == "TCGA_labels.csv":
            continue
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha(dst) != digest:
            shutil.copyfile(src, dst)
    labels = pd.read_csv(data / "TCGA_labels.csv", usecols=["Patient"]).sort_values(
        "Patient"
    )
    if len(labels) != 1186 or not labels.Patient.is_unique:
        raise ValueError("Patient manifest differs")
    labels.to_csv(out / "exclude.csv", index=False)
    table = pd.read_csv(out / "preprocessed/1000gene_features.csv", index_col=0)
    genes = (ROOT / "data/genes.txt").read_text().splitlines()
    if table.columns.drop("Tissue").tolist() != genes:
        raise ValueError("Wrong gene names or order")
    t = table.loc[table.index.str.startswith("TCGA")]
    mask = t.index.str[:12].isin(labels.Patient)
    assert not set(t.index[~mask].str[:12]) & set(labels.Patient)
    assert set(t.index[mask].str[:12]) == set(labels.Patient)
    counts = [
        len(genes),
        len(table) - len(t),
        len(t),
        int(mask.sum()),
        int((~mask).sum()),
        len(labels),
    ]
    if counts != [1306, 1517, 9808, 1197, 8611, 1186]:
        raise ValueError(counts)
    print(
        "Verified genes / lines / TCGA / evaluation profiles / adaptation profiles / evaluation patients",
        counts,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--gmt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    prepare(a.data_dir, a.gmt, a.out_dir)
