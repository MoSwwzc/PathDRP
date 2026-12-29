#!/usr/bin/env python3
"""Strict-fair TransDRP adapter for scDEAL.

This script reuses scDEAL's DAE encoder, predictor, and MMD target-alignment
idea, but evaluates it under the rebuilt TransDRP PR0/PR1 TCGA protocol.

The original scDEAL CLI is built around a small set of scRNA-seq case studies.
For the cross-method comparison here we instead:

- train a drug-specific source predictor on TransDRP GDSC cell-line samples;
- binarize source sensitivity by per-drug IC50 median, where low IC50 is 1;
- adapt a target encoder with unlabeled TCGA training-fold expression only;
- score held-out TCGA fold patients and write the same prediction/metric tables
  used by the other strict-fair baselines.
"""

from __future__ import annotations

import argparse
import os
import copy
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

import DaNN.mmd as mmd
from baselines.scdeal.models import AEBase, PretrainedPredictor


REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSDRP_DATA = Path(os.environ.get("PATHDRP_DATA", str(REPO_ROOT / "data")))
REBUILT_ROOT = REPO_ROOT / "outputs/baselines/scDEAL_rebuilt"
PROTOCOL_DIR = REBUILT_ROOT / "00_protocol"
OUT_DIR = REPO_ROOT / "outputs/baselines/scDEAL_strict"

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


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    return torch.device("cpu")


def load_expression() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    df = pd.read_csv(TRANSDRP_DATA / "preprocessed/1000gene_features.csv")
    genes = [c for c in df.columns if c not in {"Sample", "Tissue"}]
    df["Sample"] = df["Sample"].astype(str)
    source = (
        df[df["Sample"].str.startswith("ACH-")]
        .set_index("Sample")[genes]
        .astype(np.float32)
    )
    tcga = df[df["Sample"].str.startswith("TCGA")].copy()
    tcga["patient"] = tcga["Sample"].str[:12]
    target = tcga.groupby("patient", sort=False)[genes].mean().astype(np.float32)
    return source, target, genes


def load_target_labels(protocol: str, target_expression: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(
        PROTOCOL_DIR / f"strict_fair_{protocol.lower()}_tcga_labels.csv"
    )
    labels = labels[labels["patient"].isin(target_expression.index)].copy()
    if labels.empty:
        raise RuntimeError(
            f"No target labels overlap expression features for {protocol}."
        )
    return labels


def load_source_rows(
    source_expression: pd.DataFrame, drug: str, max_rows: int | None, seed: int
) -> pd.DataFrame:
    rows = pd.read_csv(PROTOCOL_DIR / "strict_gdsc_source_rows.csv")
    rows = rows[
        (rows["drug_name"] == drug) & rows["sample"].isin(source_expression.index)
    ].copy()
    rows = rows.dropna(subset=["ic50"])
    if rows.empty:
        raise RuntimeError(f"No GDSC source rows for {drug}.")
    median = rows["ic50"].median()
    rows["source_label"] = (rows["ic50"] <= median).astype(int)
    if rows["source_label"].nunique() < 2:
        raise RuntimeError(f"Source median split produced one class for {drug}.")
    if max_rows is not None and len(rows) > max_rows:
        per_class = max(1, max_rows // 2)
        rows = rows.groupby("source_label", group_keys=False).sample(
            n=min(per_class, rows["source_label"].value_counts().min()),
            random_state=seed,
            replace=False,
        )
    return rows.reset_index(drop=True)


def split_source(
    x: np.ndarray, y: np.ndarray, valid_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(y.astype(int), minlength=2)
    stratify = y if counts.min() >= 2 else None
    return train_test_split(
        x, y, test_size=valid_size, random_state=seed, stratify=stratify
    )


def split_target(
    x: np.ndarray, valid_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(x) < 4:
        return x, x
    return train_test_split(x, test_size=valid_size, random_state=seed)


def make_loader(
    x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool
) -> DataLoader:
    x_tensor = torch.from_numpy(x.astype(np.float32))
    if y is None:
        y_tensor = torch.zeros(len(x), dtype=torch.long)
    else:
        y_tensor = torch.from_numpy(y.astype(np.int64))
    drop_last = shuffle and len(x) > batch_size and len(x) % batch_size == 1
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def copy_encoder_weights(target: PretrainedPredictor | AEBase, source: AEBase) -> None:
    state = source.state_dict()
    target.load_state_dict(state, strict=False)


def train_autoencoder(
    model: AEBase,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    denoise: bool = True,
) -> AEBase:
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.ae_lr, weight_decay=args.weight_decay
    )
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(2, args.ae_epochs // 5)
    )
    loss_fn = nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")

    for epoch in range(args.ae_epochs):
        for phase, loader in [("train", train_loader), ("val", val_loader)]:
            model.train(phase == "train")
            losses = []
            for batch_x, _ in loader:
                batch_x = batch_x.to(device)
                input_x = batch_x
                if denoise and phase == "train":
                    mask = torch.rand_like(batch_x) < args.dae_mask_prob
                    input_x = batch_x.masked_fill(mask, 0.0)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    recon = model(input_x)
                    loss = loss_fn(recon, batch_x)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                losses.append(float(loss.detach().cpu()))
            mean_loss = float(np.mean(losses)) if losses else float("inf")
            if phase == "train":
                scheduler.step(mean_loss)
            elif mean_loss < best_loss:
                best_loss = mean_loss
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def train_source_predictor(
    encoder: AEBase,
    input_dim: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> PretrainedPredictor:
    model = PretrainedPredictor(
        input_dim=input_dim,
        latent_dim=args.bottleneck,
        h_dims=args.encoder_h_dims,
        hidden_dims_predictor=args.predictor_h_dims,
        output_dim=2,
        drop_out=args.dropout,
        drop_out_predictor=args.dropout,
        pretrained_weights=None,
    )
    copy_encoder_weights(model, encoder)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.predictor_lr, weight_decay=args.weight_decay
    )
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(2, args.predictor_epochs // 5)
    )
    loss_fn = nn.CrossEntropyLoss()
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    loaders = {
        "train": make_loader(x_train, y_train, args.batch_size, True),
        "val": make_loader(x_val, y_val, args.batch_size, False),
    }

    for epoch in range(args.predictor_epochs):
        for phase, loader in loaders.items():
            model.train(phase == "train")
            losses = []
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    pred = model(batch_x)
                    loss = loss_fn(pred, batch_y)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                losses.append(float(loss.detach().cpu()))
            mean_loss = float(np.mean(losses)) if losses else float("inf")
            if phase == "train":
                scheduler.step(mean_loss)
            elif mean_loss < best_loss:
                best_loss = mean_loss
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def train_target_adapter(
    source_model: PretrainedPredictor,
    target_encoder: AEBase,
    source_train_loader: DataLoader,
    source_val_loader: DataLoader,
    target_train_loader: DataLoader,
    target_val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> AEBase:
    source_model.eval()
    target_encoder = target_encoder.to(device)
    optimizer = torch.optim.Adam(
        target_encoder.parameters(), lr=args.adapter_lr, weight_decay=args.weight_decay
    )
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=max(2, args.adapter_epochs // 5)
    )
    best_state = copy.deepcopy(target_encoder.state_dict())
    best_loss = float("inf")

    def run_phase(phase: str, src_loader: DataLoader, tgt_loader: DataLoader) -> float:
        target_encoder.train(phase == "train")
        losses = []
        target_batches = list(tgt_loader)
        if not target_batches:
            return float("inf")
        for i, (src_x, _) in enumerate(src_loader):
            tgt_x, _ = target_batches[i % len(target_batches)]
            src_x = src_x.to(device)
            tgt_x = tgt_x.to(device)
            n = min(len(src_x), len(tgt_x))
            if n < 2:
                continue
            src_x = src_x[:n]
            tgt_x = tgt_x[:n]
            optimizer.zero_grad()
            with torch.set_grad_enabled(phase == "train"):
                with torch.no_grad():
                    src_z = source_model.encode(src_x)
                tgt_z = target_encoder.encode(tgt_x)
                loss = mmd.mmd_loss(src_z, tgt_z, args.mmd_gamma) * args.mmd_weight
                if phase == "train":
                    loss.backward()
                    optimizer.step()
            losses.append(float(loss.detach().cpu()))
        return float(np.mean(losses)) if losses else float("inf")

    for epoch in range(args.adapter_epochs):
        train_loss = run_phase("train", source_train_loader, target_train_loader)
        scheduler.step(train_loss)
        val_loss = run_phase("val", source_val_loader, target_val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(target_encoder.state_dict())
    target_encoder.load_state_dict(best_state)
    return target_encoder


def metric_dict(
    y_true: np.ndarray, score: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score).astype(float)
    y_pred = np.asarray(y_pred).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, score)
    return {
        "auc": float(roc_auc_score(y_true, score))
        if len(np.unique(y_true)) > 1
        else np.nan,
        "aupr": float(auc(recall[::-1], precision[::-1])) if len(y_true) else np.nan,
        "aupr_average_precision": float(average_precision_score(y_true, score))
        if len(y_true)
        else np.nan,
        "acc": float(accuracy_score(y_true, y_pred)) if len(y_true) else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0))
        if len(y_true)
        else np.nan,
    }


def score_target(
    source_model: PretrainedPredictor,
    target_encoder: AEBase,
    x_test: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    source_model.eval()
    target_encoder.eval()
    scores: list[float] = []
    preds: list[int] = []
    loader = make_loader(x_test, None, batch_size, False)
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            embedding = target_encoder.encode(batch_x)
            logits = source_model.predictor(embedding)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            scores.extend(probs[:, 1].tolist())
            preds.extend((probs[:, 1] >= 0.5).astype(int).tolist())
    return np.asarray(scores, dtype=float), np.asarray(preds, dtype=int)


def train_one(
    protocol: str,
    fold: int,
    drug: str,
    source_expression: pd.DataFrame,
    target_expression: pd.DataFrame,
    target_labels: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    seed = args.seed + fold * 100 + DRUGS.index(drug)
    set_seed(seed)
    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_path = (
        cache_dir / f"scdeal_{protocol}_fold{fold}_{slugify(drug)}_predictions.csv"
    )
    if pred_path.exists() and not args.force:
        print(f"[skip] {protocol} fold{fold} {drug}")
        return pd.read_csv(pred_path)

    device = resolve_device(args.device)
    source_rows = load_source_rows(source_expression, drug, args.max_source_rows, seed)
    sx = source_expression.loc[source_rows["sample"]].values.astype(np.float32)
    sy = source_rows["source_label"].values.astype(np.int64)
    sx_train, sx_val, sy_train, sy_val = split_source(sx, sy, args.valid_size, seed)

    train_rows = target_labels[
        (target_labels["drug_name"] == drug) & (target_labels["fold"] != fold)
    ].copy()
    test_rows = target_labels[
        (target_labels["drug_name"] == drug) & (target_labels["fold"] == fold)
    ].copy()
    if train_rows.empty or test_rows.empty:
        raise RuntimeError(f"Missing target rows for {protocol} fold{fold} {drug}.")

    train_patients = sorted(train_rows["patient"].unique())
    if (
        args.max_target_train is not None
        and len(train_patients) > args.max_target_train
    ):
        rng = np.random.default_rng(seed)
        train_patients = sorted(
            rng.choice(
                train_patients, size=args.max_target_train, replace=False
            ).tolist()
        )
    tx_train_all = target_expression.loc[train_patients].values.astype(np.float32)
    tx_test = target_expression.loc[test_rows["patient"].values].values.astype(
        np.float32
    )
    ty_test = test_rows["response"].values.astype(np.int64)

    source_scaler = MinMaxScaler()
    sx_train = source_scaler.fit_transform(sx_train)
    sx_val = source_scaler.transform(sx_val)

    target_scaler = MinMaxScaler()
    tx_train_all = target_scaler.fit_transform(tx_train_all)
    tx_test = target_scaler.transform(tx_test)
    tx_train, tx_val = split_target(tx_train_all, args.valid_size, seed)

    input_dim = sx_train.shape[1]
    source_ae = AEBase(
        input_dim=input_dim,
        latent_dim=args.bottleneck,
        h_dims=args.encoder_h_dims,
        drop_out=args.dropout,
    )
    source_ae = train_autoencoder(
        source_ae,
        make_loader(sx_train, None, args.batch_size, True),
        make_loader(sx_val, None, args.batch_size, False),
        args,
        device,
        denoise=True,
    )
    source_model = train_source_predictor(
        source_ae, input_dim, sx_train, sy_train, sx_val, sy_val, args, device
    )

    target_ae = AEBase(
        input_dim=input_dim,
        latent_dim=args.bottleneck,
        h_dims=args.encoder_h_dims,
        drop_out=args.dropout,
    )
    target_ae = train_autoencoder(
        target_ae,
        make_loader(tx_train, None, args.batch_size, True),
        make_loader(tx_val, None, args.batch_size, False),
        args,
        device,
        denoise=True,
    )
    target_encoder = train_target_adapter(
        source_model,
        target_ae,
        make_loader(sx_train, sy_train, args.batch_size, True),
        make_loader(sx_val, sy_val, args.batch_size, False),
        make_loader(tx_train, None, args.batch_size, True),
        make_loader(tx_val, None, args.batch_size, False),
        args,
        device,
    )

    score, y_pred = score_target(
        source_model, target_encoder, tx_test, args.batch_size, device
    )
    pred = test_rows[
        ["patient", "sample", "drug_name", "response", "response_description", "fold"]
    ].copy()
    pred.insert(0, "method", "scDEAL")
    pred["protocol"] = protocol.upper()
    pred["y_true"] = ty_test
    pred["score"] = score
    pred["y_pred"] = y_pred
    pred.to_csv(pred_path, index=False)
    print(f"[done] {protocol} fold{fold} {drug}: n={len(pred)}")
    return pred


def evaluate(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for (protocol, fold, drug), df in predictions.groupby(
        ["protocol", "fold", "drug_name"], sort=False
    ):
        m = metric_dict(df["y_true"].values, df["score"].values, df["y_pred"].values)
        m.update(
            {
                "protocol": protocol,
                "fold": int(fold),
                "drug_name": drug,
                "n": len(df),
                "positive_rate": float(df["y_true"].mean()) if len(df) else np.nan,
            }
        )
        rows.append(m)
    fold_metrics = pd.DataFrame(rows)
    per_drug = (
        fold_metrics.groupby(["protocol", "drug_name"], sort=False)
        .agg(
            n_mean=("n", "mean"),
            positive_rate_mean=("positive_rate", "mean"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            aupr_mean=("aupr", "mean"),
            aupr_std=("aupr", "std"),
            aupr_average_precision_mean=("aupr_average_precision", "mean"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
        )
        .reset_index()
    )
    summary = (
        per_drug.groupby("protocol", sort=False)
        .agg(
            n_drugs=("drug_name", "nunique"),
            auc=("auc_mean", "mean"),
            aupr=("aupr_mean", "mean"),
            aupr_average_precision=("aupr_average_precision_mean", "mean"),
            acc=("acc_mean", "mean"),
            f1=("f1_mean", "mean"),
        )
        .reset_index()
    )
    summary.insert(0, "method", "scDEAL")
    summary.insert(1, "setting", "Strict fair")
    summary["auc_aupr_mean"] = summary[["auc", "aupr"]].mean(axis=1)
    return fold_metrics, per_drug, summary


def parse_int_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def parse_str_list(value: str, valid: list[str] | None = None) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    if valid is not None:
        bad = [v for v in items if v not in valid]
        if bad:
            raise ValueError(f"Unknown entries: {bad}")
    return items


def run(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args.encoder_h_dims = parse_int_list(args.encoder_h_dims)
    args.predictor_h_dims = parse_int_list(args.predictor_h_dims)
    protocols = [p.lower() for p in parse_str_list(args.protocols)]
    folds = parse_int_list(args.folds)
    drugs = parse_str_list(args.drugs, DRUGS)

    source_expression, target_expression, genes = load_expression()
    all_predictions = []
    for protocol in protocols:
        labels = load_target_labels(protocol, target_expression)
        for fold in folds:
            for drug in drugs:
                all_predictions.append(
                    train_one(
                        protocol,
                        fold,
                        drug,
                        source_expression,
                        target_expression,
                        labels,
                        args,
                    )
                )

    predictions = pd.concat(all_predictions, ignore_index=True)
    fold_metrics, per_drug, summary = evaluate(predictions)
    predictions.to_csv(OUT_DIR / "scdeal_strict_fair_predictions.csv", index=False)
    fold_metrics.to_csv(OUT_DIR / "scdeal_strict_fair_fold_metrics.csv", index=False)
    per_drug.to_csv(OUT_DIR / "scdeal_strict_fair_per_drug.csv", index=False)
    summary.to_csv(OUT_DIR / "scdeal_strict_fair_summary.csv", index=False)
    config = vars(args).copy()
    config["n_genes"] = len(genes)
    config["source_samples"] = len(source_expression)
    config["target_patients"] = len(target_expression)
    (OUT_DIR / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocols", default="pr0,pr1")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--drugs", default=",".join(DRUGS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--valid_size", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--bottleneck", type=int, default=128)
    parser.add_argument("--encoder_h_dims", default="512,256")
    parser.add_argument("--predictor_h_dims", default="128,64")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ae_epochs", type=int, default=30)
    parser.add_argument("--predictor_epochs", type=int, default=30)
    parser.add_argument("--adapter_epochs", type=int, default=30)
    parser.add_argument("--ae_lr", type=float, default=1e-3)
    parser.add_argument("--predictor_lr", type=float, default=1e-3)
    parser.add_argument("--adapter_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--dae_mask_prob", type=float, default=0.2)
    parser.add_argument("--mmd_weight", type=float, default=0.25)
    parser.add_argument("--mmd_gamma", type=float, default=1000.0)
    parser.add_argument("--max_source_rows", type=int, default=None)
    parser.add_argument("--max_target_train", type=int, default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
