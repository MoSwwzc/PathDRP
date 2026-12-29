#!/usr/bin/env python3
"""CODE-AE pure-transfer rerun on TransDRP data.

Protocol:
- supervised training uses source-domain GDSC/CCLE labels only;
- TCGA response labels are used only for final PR0/PR1 evaluation;
- five folds are source-domain folds, matching the TransDRP transfer protocol.
"""

from __future__ import annotations

import argparse
import os
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

CODE_DIR = Path(__file__).resolve().parent / "code"
sys.path.insert(0, str(CODE_DIR))

from dsn_ae import DSNAE  # noqa: E402
from mlp import MLP  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSDRP_DATA = Path(os.environ.get("PATHDRP_DATA", str(REPO_ROOT / "data")))
OUT_DIR = REPO_ROOT / "outputs/baselines/CODE-AE_pure_transfer"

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


def loader(
    x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool
) -> DataLoader:
    x_t = torch.from_numpy(x.astype(np.float32))
    if y is None:
        ds = TensorDataset(x_t)
    else:
        ds = TensorDataset(x_t, torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def make_encoder(input_dim: int, latent_dim: int, dropout: float) -> DSNAE:
    shared = MLP(
        input_dim=input_dim, output_dim=latent_dim, hidden_dims=[512, 256], dop=dropout
    )
    decoder = MLP(
        input_dim=latent_dim * 2,
        output_dim=input_dim,
        hidden_dims=[256, 512],
        dop=dropout,
    )
    return DSNAE(
        shared,
        decoder,
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=[512, 256],
        dop=dropout,
    )


class CodeAEClassifier(torch.nn.Module):
    def __init__(self, encoder: DSNAE, latent_dim: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.head = MLP(
            input_dim=latent_dim * 2, output_dim=1, hidden_dims=[64, 32], dop=dropout
        )

    def forward(self, x):
        return self.head(self.encoder.encode(x)).squeeze(-1)


def pretrain(
    source: pd.DataFrame, target: pd.DataFrame, args, device, fold: int
) -> DSNAE:
    x = pd.concat([source, target], axis=0).values.astype(np.float32)
    model = make_encoder(source.shape[1], args.latent_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay
    )
    dl = loader(x, None, args.batch_size, True)
    hist = []
    for epoch in range(args.pretrain_epochs):
        losses = []
        model.train()
        for (batch_x,) in dl:
            batch_x = batch_x.to(device)
            opt.zero_grad()
            out = model(batch_x)
            loss = model.loss_function(*out)["loss"]
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if (
            epoch == 0
            or (epoch + 1) % args.log_every == 0
            or epoch == args.pretrain_epochs - 1
        ):
            item = {"fold": fold, "epoch": epoch + 1, "loss": float(np.mean(losses))}
            hist.append(item)
            print("[CODE-AE pretrain]", item)
    pd.DataFrame(hist).to_csv(
        OUT_DIR / f"codeae_pure_fold{fold}_pretrain_history.csv", index=False
    )
    return model


def metric_dict(y_true, score) -> dict[str, float]:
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


def run_fold_drug(
    encoder, source, target, labels, target_rows, drug, fold, train_idx, args, device
):
    samples = labels.index[labels[drug].notna()].to_numpy()
    y = labels.loc[samples, drug].astype(int).values
    train_samples = samples[train_idx]
    x_train = source.loc[train_samples].values.astype(np.float32)
    y_train = labels.loc[train_samples, drug].astype(int).values.astype(np.float32)
    clf = CodeAEClassifier(encoder, args.latent_dim, args.dropout).to(device)
    for p in clf.encoder.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(
        clf.head.parameters(), lr=args.ft_lr, weight_decay=args.weight_decay
    )
    dl = loader(x_train, y_train, args.batch_size, True)
    for _ in range(args.ft_epochs):
        clf.train()
        for batch_x, batch_y in dl:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(clf(batch_x), batch_y)
            loss.backward()
            opt.step()

    test = target_rows[target_rows["drug_name"] == drug].copy()
    scores = []
    clf.eval()
    with torch.no_grad():
        for (batch_x,) in loader(
            target.loc[test["patient"]].values.astype(np.float32),
            None,
            args.batch_size,
            False,
        ):
            scores.extend(
                torch.sigmoid(clf(batch_x.to(device))).detach().cpu().numpy().tolist()
            )
    test["score"] = scores
    test["y_pred"] = (test["score"] >= 0.5).astype(int)
    test["fold"] = fold
    test["method"] = "CODE-AE"
    return test


def summarize(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    summary.insert(0, "method", "CODE-AE")
    summary.insert(1, "setting", "pure_transfer")
    return fold_metrics, per_drug, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--ft-epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pretrain-lr", type=float, default=1e-4)
    parser.add_argument("--ft-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    source, target = load_expression()
    labels = load_source_labels(source)
    all_pred = []
    fold_plan = {}
    for fold in range(5):
        set_seed(args.seed + fold)
        encoder = pretrain(source, target, args, device, fold)
        for protocol in ["PR0", "PR1"]:
            target_rows = load_target_rows(target, protocol)
            for drug in DRUGS:
                samples = labels.index[labels[drug].notna()].to_numpy()
                y = labels.loc[samples, drug].astype(int).values
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
                splits = list(skf.split(samples, y))
                train_idx, val_idx = splits[fold]
                fold_plan[(drug, fold)] = {
                    "n_source_train": len(train_idx),
                    "n_source_val": len(val_idx),
                }
                pred = run_fold_drug(
                    encoder,
                    source,
                    target,
                    labels,
                    target_rows,
                    drug,
                    fold,
                    train_idx,
                    args,
                    device,
                )
                pred["protocol"] = protocol
                all_pred.append(pred)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pred = pd.concat(all_pred, ignore_index=True)
    fold_metrics, per_drug, summary = summarize(pred)
    pred.to_csv(OUT_DIR / "codeae_pure_transfer_predictions.csv", index=False)
    fold_metrics.to_csv(OUT_DIR / "codeae_pure_transfer_fold_metrics.csv", index=False)
    per_drug.to_csv(OUT_DIR / "codeae_pure_transfer_per_drug.csv", index=False)
    summary.to_csv(OUT_DIR / "codeae_pure_transfer_summary.csv", index=False)
    (OUT_DIR / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
