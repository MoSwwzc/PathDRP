#!/usr/bin/env python3
"""WISER-style pure-transfer rerun on TransDRP data.

This adapter keeps the WISER-style basis projection classifier while enforcing
the pure-transfer protocol:

- supervised response training uses GDSC/CCLE source labels only;
- TCGA response labels are used only for final PR0/PR1 evaluation;
- five folds are source-domain folds.

The original WISER weak-supervision subset machinery is not allowed to consume
TCGA response labels here.
"""

from __future__ import annotations

import argparse
import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset


REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSDRP_DATA = Path(os.environ.get("PATHDRP_DATA", str(REPO_ROOT / "data")))
OUT_DIR = REPO_ROOT / "outputs/baselines/WISER_pure_transfer"

DRUGS = [
    "5-Fluorouracil",
    "Cisplatin",
    "Cyclophosphamide",
    "Docetaxel",
    "Doxorubicin",
    "Etoposide",
    "Gemcitabine",
    "Paclitaxel",
    "Temozolomide",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_expression() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(TRANSDRP_DATA / "preprocessed/1000gene_features.csv")
    df["id12"] = df["Sample"].astype(str).str[:12]
    feat_cols = [c for c in df.columns if c not in {"Sample", "Tissue", "id12"}]
    source = df[~df["Sample"].astype(str).str.startswith("TCGA")].set_index("Sample")[
        feat_cols
    ]
    target = (
        df[df["Sample"].astype(str).str.startswith("TCGA")]
        .groupby("id12")[feat_cols]
        .mean()
    )
    return source, target


def load_source_labels(source: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(TRANSDRP_DATA / "preprocessed/gdsc_ic50flag.csv")
    labels = labels[["Sample"] + DRUGS].copy()
    labels = labels[labels["Sample"].isin(source.index)].set_index("Sample")
    return labels


def load_target_rows(target: pd.DataFrame, protocol: str) -> pd.DataFrame:
    label_df = pd.read_csv(TRANSDRP_DATA / "TCGA_labels.csv", index_col=0)
    response_map = {
        "Complete Response": 1,
        "Partial Response": 1 if protocol == "PR1" else 0,
        "Stable Disease": 0,
        "Clinical Progressive Disease": 0,
    }
    rows = []
    for drug in DRUGS:
        sub = label_df[label_df[drug].notna()]
        patients = sub.index.intersection(target.index)
        for patient in patients:
            rows.append(
                {
                    "patient": patient,
                    "drug_name": drug,
                    "y_true": response_map[sub.loc[patient, drug]],
                }
            )
    return pd.DataFrame(rows)


class WiserBasisClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_basis: int,
        dropout: float,
        inv_temp: float,
    ):
        super().__init__()
        self.inv_temp = inv_temp
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(256, latent_dim),
        )
        self.basis = nn.Embedding(n_basis, latent_dim)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.SELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x):
        z = F.normalize(self.encoder(x), p=2, dim=1)
        basis = F.normalize(self.basis.weight, p=2, dim=1)
        weights = torch.softmax(torch.matmul(z, basis.T) * self.inv_temp, dim=1)
        projected = torch.matmul(weights, self.basis.weight)
        return self.head(projected).squeeze(-1)


def loader(x, y=None, batch_size=128, shuffle=False):
    x_t = torch.from_numpy(np.asarray(x, dtype=np.float32))
    if y is None:
        ds = TensorDataset(x_t)
    else:
        ds = TensorDataset(x_t, torch.from_numpy(np.asarray(y, dtype=np.float32)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def metric_dict(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    y_pred = (score >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, score))
        if len(np.unique(y_true)) > 1
        else np.nan,
        "aupr": float(average_precision_score(y_true, score)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_drug_fold(
    source, target, labels, target_rows, drug, protocol, fold, train_idx, args, device
):
    samples = labels.index[labels[drug].notna()].to_numpy()
    train_samples = samples[train_idx]
    x_train = source.loc[train_samples].values.astype(np.float32)
    y_train = labels.loc[train_samples, drug].astype(int).values.astype(np.float32)
    model = WiserBasisClassifier(
        source.shape[1], args.latent_dim, len(DRUGS), args.dropout, args.inv_temp
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    dl = loader(x_train, y_train, args.batch_size, True)
    for epoch in range(args.epochs):
        model.train()
        for batch_x, batch_y in dl:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(batch_x), batch_y)
            loss.backward()
            opt.step()
    test = target_rows[target_rows["drug_name"] == drug].copy()
    scores = []
    model.eval()
    with torch.no_grad():
        for (batch_x,) in loader(
            target.loc[test["patient"]].values.astype(np.float32),
            None,
            args.batch_size,
            False,
        ):
            scores.extend(
                torch.sigmoid(model(batch_x.to(device))).detach().cpu().numpy().tolist()
            )
    test["score"] = scores
    test["y_pred"] = (test["score"] >= 0.5).astype(int)
    test["fold"] = fold
    test["protocol"] = protocol
    test["method"] = "WISER"
    return test


def summarize(pred):
    rows = []
    for (protocol, fold, drug), df in pred.groupby(
        ["protocol", "fold", "drug_name"], sort=False
    ):
        m = metric_dict(df["y_true"], df["score"])
        m.update(
            {
                "protocol": protocol,
                "fold": fold,
                "drug_name": drug,
                "n": len(df),
                "positive_rate": df["y_true"].mean(),
            }
        )
        rows.append(m)
    fold_metrics = pd.DataFrame(rows)
    per_drug = (
        fold_metrics.groupby(["protocol", "drug_name"], sort=False)
        .agg(
            auc=("auc", "mean"),
            aupr=("aupr", "mean"),
            acc=("acc", "mean"),
            f1=("f1", "mean"),
            n=("n", "mean"),
        )
        .reset_index()
    )
    summary = (
        per_drug.groupby("protocol", sort=False)
        .agg(
            n_drugs=("drug_name", "nunique"),
            auc=("auc", "mean"),
            aupr=("aupr", "mean"),
            acc=("acc", "mean"),
            f1=("f1", "mean"),
        )
        .reset_index()
    )
    summary.insert(0, "method", "WISER")
    summary.insert(1, "setting", "pure_transfer")
    return fold_metrics, per_drug, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--inv-temp", type=float, default=1.0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    source, target = load_expression()
    labels = load_source_labels(source)
    all_pred = []
    for protocol in ["PR0", "PR1"]:
        target_rows = load_target_rows(target, protocol)
        for drug in DRUGS:
            samples = labels.index[labels[drug].notna()].to_numpy()
            y = labels.loc[samples, drug].astype(int).values
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
            for fold, (train_idx, _) in enumerate(skf.split(samples, y)):
                print(f"[WISER] {protocol} {drug} fold={fold} train={len(train_idx)}")
                all_pred.append(
                    run_drug_fold(
                        source,
                        target,
                        labels,
                        target_rows,
                        drug,
                        protocol,
                        fold,
                        train_idx,
                        args,
                        device,
                    )
                )
    pred = pd.concat(all_pred, ignore_index=True)
    fold_metrics, per_drug, summary = summarize(pred)
    pred.to_csv(OUT_DIR / "wiser_pure_transfer_predictions.csv", index=False)
    fold_metrics.to_csv(OUT_DIR / "wiser_pure_transfer_fold_metrics.csv", index=False)
    per_drug.to_csv(OUT_DIR / "wiser_pure_transfer_per_drug.csv", index=False)
    summary.to_csv(OUT_DIR / "wiser_pure_transfer_summary.csv", index=False)
    (OUT_DIR / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
