#!/usr/bin/env python3
"""Run source-supervised, unlabeled-target UDA adapters on TransDRP data.

This script rebuilds DruID-style and GANDALF-style baselines under the
TransDRP zero-shot label boundary:

- supervised response training uses only labeled source cell-line data;
- target TCGA expression is allowed only as unlabeled UDA data;
- target TCGA response labels are used only after training for final PR0/PR1
  evaluation;
- the 5 folds are source-domain folds, and every fold evaluates the complete
  target fair-label set.

The adapters intentionally use the unified TransDRP expression feature space.
They are not byte-for-byte reproductions of the released mutation-input
DruID/GANDALF pipelines.
"""

from __future__ import annotations

import argparse
import os
import itertools
import json
import random
from dataclasses import dataclass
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

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
except Exception:  # pragma: no cover
    Chem = None
    AllChem = None
    DataStructs = None


REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSDRP_DATA = Path(os.environ.get("PATHDRP_DATA", str(REPO_ROOT / "data")))
OUT_ROOT = REPO_ROOT / "outputs/baselines/adapters"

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

DRUG_DIM = 2048


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(
    *arrays: np.ndarray, batch_size: int, shuffle: bool, seed: int
) -> DataLoader:
    tensors = [torch.from_numpy(np.asarray(a, dtype=np.float32)) for a in arrays]
    ds = TensorDataset(*tensors)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g,
        worker_init_fn=seed_worker,
    )


def load_expression() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(TRANSDRP_DATA / "preprocessed" / "1000gene_features.csv")
    df["id12"] = df["Sample"].astype(str).str[:12]
    feat_cols = [c for c in df.columns if c not in {"Sample", "Tissue", "id12"}]
    source = (
        df[~df["Sample"].astype(str).str.startswith("TCGA")]
        .set_index("Sample")[feat_cols]
        .astype("float32")
    )
    target = (
        df[df["Sample"].astype(str).str.startswith("TCGA")]
        .groupby("id12")[feat_cols]
        .mean()
        .astype("float32")
    )
    return source, target


def normalize_with_unlabeled_target(
    source: pd.DataFrame, target: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = pd.concat([source, target], axis=0)
    mean = both.mean(axis=0)
    std = both.std(axis=0).replace(0, 1.0)
    return ((source - mean) / std).astype("float32"), ((target - mean) / std).astype(
        "float32"
    )


def make_drug_fingerprints() -> pd.DataFrame:
    smiles_df = pd.read_csv(TRANSDRP_DATA / "raw_dat" / "GDSC" / "drug_smiles.csv")
    smiles = dict(
        zip(smiles_df["Drug_name"].astype(str), smiles_df["Isosmiles"].astype(str))
    )
    rows: dict[str, np.ndarray] = {}
    for drug in DRUGS:
        fp = np.zeros(DRUG_DIM, dtype=np.float32)
        smi = smiles.get(drug)
        if smi and Chem is not None:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                bitvect = AllChem.GetMorganFingerprintAsBitVect(
                    mol, radius=2, nBits=DRUG_DIM
                )
                arr = np.zeros((DRUG_DIM,), dtype=np.int8)
                DataStructs.ConvertToNumpyArray(bitvect, arr)
                fp = arr.astype(np.float32)
        rows[drug] = fp
    return pd.DataFrame.from_dict(rows, orient="index")


def source_pairs(source: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(TRANSDRP_DATA / "preprocessed" / "gdsc_ic50flag.csv")
    labels = labels[["Sample"] + DRUGS].copy()
    labels = labels[labels["Sample"].isin(source.index)]
    parts = []
    for drug in DRUGS:
        sub = labels.loc[labels[drug].notna(), ["Sample", drug]].copy()
        sub.columns = ["sample", "y"]
        sub["drug_name"] = drug
        sub["y"] = sub["y"].astype(int)
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def assign_source_folds(pairs: pd.DataFrame, seed: int, n_folds: int) -> pd.DataFrame:
    out = pairs.copy()
    out["fold"] = -1
    for drug, sub in out.groupby("drug_name", sort=False):
        y = sub["y"].astype(int).values
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(splitter.split(sub, y)):
            out.loc[sub.index[val_idx], "fold"] = fold
    return out


def target_rows(target: pd.DataFrame, protocol: str) -> pd.DataFrame:
    labels = pd.read_csv(TRANSDRP_DATA / "TCGA_labels.csv", index_col=0)
    response_map = {
        "Complete Response": 1,
        "Partial Response": 1 if protocol == "PR1" else 0,
        "Stable Disease": 0,
        "Clinical Progressive Disease": 0,
    }
    rows = []
    for drug in DRUGS:
        sub = labels[labels[drug].notna()]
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


def pair_arrays(
    rows: pd.DataFrame,
    expr: pd.DataFrame,
    fps: pd.DataFrame,
    label_col: str | None = None,
):
    x = expr.loc[
        rows["sample" if "sample" in rows.columns else "patient"].astype(str).values
    ].values
    d = fps.loc[rows["drug_name"].astype(str).values].values
    if label_col is None:
        return x.astype("float32"), d.astype("float32")
    y = rows[label_col].astype("float32").values
    return x.astype("float32"), d.astype("float32"), y.astype("float32")


def covariance(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    return x.T.matmul(x) / max(x.shape[0] - 1, 1)


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    d = source.shape[1]
    return torch.sum((covariance(source) - covariance(target)) ** 2) / (4.0 * d * d)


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


def mlp(
    input_dim: int, hidden: list[int], output_dim: int, dropout: float
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden:
        layers += [
            nn.Linear(prev, h),
            nn.BatchNorm1d(h),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


class DruidTransDRPUDA(nn.Module):
    def __init__(self, sample_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.source_encoder = mlp(sample_dim, [512, 256], latent_dim, dropout)
        self.target_encoder = mlp(sample_dim, [512, 256], latent_dim, dropout)
        self.drug_encoder = mlp(DRUG_DIM, [256, 128], latent_dim, dropout)
        self.head = mlp(latent_dim * 2, [128, 64], 1, dropout)

    def source_logits(self, x, d):
        z = self.source_encoder(x)
        dz = self.drug_encoder(d)
        return self.head(torch.cat([z, dz], dim=1)).squeeze(-1), z

    def target_logits(self, x, d):
        z = self.target_encoder(x)
        dz = self.drug_encoder(d)
        return self.head(torch.cat([z, dz], dim=1)).squeeze(-1), z


class VAEBlock(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.encoder = mlp(input_dim, [512, 256], latent_dim * 2, dropout)
        self.decoder = mlp(latent_dim, [256, 512], input_dim, dropout)

    def forward(self, x):
        stats = self.encoder(x)
        mu, logvar = stats.chunk(2, dim=1)
        std = torch.exp(0.5 * torch.clamp(logvar, -10, 10))
        z = mu + torch.randn_like(std) * std if self.training else mu
        recon = self.decoder(z)
        return z, mu, logvar, recon


class GandalfTransDRPUDA(nn.Module):
    def __init__(self, sample_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.source_vae = VAEBlock(sample_dim, latent_dim, dropout)
        self.target_vae = VAEBlock(sample_dim, latent_dim, dropout)
        self.drug_encoder = mlp(DRUG_DIM, [256, 128], latent_dim, dropout)
        self.head = mlp(latent_dim * 2, [128, 64], 1, dropout)

    def source_logits(self, x, d, noise_std: float = 0.0):
        z, mu, logvar, recon = self.source_vae(x)
        if noise_std:
            z = z + torch.randn_like(z) * noise_std
        dz = self.drug_encoder(d)
        return self.head(torch.cat([z, dz], dim=1)).squeeze(-1), z, mu, logvar, recon

    def target_logits(self, x, d):
        z, mu, logvar, recon = self.target_vae(x)
        dz = self.drug_encoder(d)
        return self.head(torch.cat([z, dz], dim=1)).squeeze(-1), z, mu, logvar, recon


@dataclass
class DataBundle:
    source: pd.DataFrame
    target: pd.DataFrame
    fps: pd.DataFrame
    pairs: pd.DataFrame


def build_data(seed: int, n_folds: int) -> DataBundle:
    source, target = load_expression()
    source, target = normalize_with_unlabeled_target(source, target)
    fps = make_drug_fingerprints()
    pairs = assign_source_folds(source_pairs(source), seed, n_folds)
    return DataBundle(source, target, fps, pairs)


def train_fold(method: str, fold: int, data: DataBundle, args, device: torch.device):
    train_rows = data.pairs[data.pairs["fold"] != fold].reset_index(drop=True)
    sx, sd, sy = pair_arrays(train_rows, data.source, data.fps, "y")
    tx = data.target.values.astype("float32")
    source_loader = make_loader(
        sx, sd, sy, batch_size=args.batch_size, shuffle=True, seed=args.seed + fold
    )
    target_loader = make_loader(
        tx, batch_size=args.batch_size, shuffle=True, seed=args.seed + fold + 1000
    )
    target_iter = itertools.cycle(target_loader)

    if method == "DruID_TransDRP_UDA":
        model = DruidTransDRPUDA(
            data.source.shape[1], args.latent_dim, args.dropout
        ).to(device)
    elif method == "GANDALF_TransDRP_UDA":
        model = GandalfTransDRPUDA(
            data.source.shape[1], args.latent_dim, args.dropout
        ).to(device)
    else:
        raise ValueError(method)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch_sx, batch_sd, batch_sy in source_loader:
            (batch_tx,) = next(target_iter)
            batch_sx = batch_sx.to(device)
            batch_sd = batch_sd.to(device)
            batch_sy = batch_sy.to(device)
            batch_tx = batch_tx.to(device)

            opt.zero_grad()
            if method == "DruID_TransDRP_UDA":
                logits, z_source = model.source_logits(batch_sx, batch_sd)
                z_target = model.target_encoder(batch_tx)
                loss_sup = F.binary_cross_entropy_with_logits(logits, batch_sy)
                loss_align = coral_loss(
                    z_source[: min(len(z_source), len(z_target))],
                    z_target[: min(len(z_source), len(z_target))],
                )
                loss = loss_sup + args.align_weight * loss_align
            else:
                logits, z_source, mu_s, logvar_s, recon_s = model.source_logits(
                    batch_sx, batch_sd, 0.0
                )
                logits_aug, _, _, _, _ = model.source_logits(
                    batch_sx, batch_sd, args.augment_noise
                )
                z_target, mu_t, logvar_t, recon_t = model.target_vae(batch_tx)
                loss_sup = F.binary_cross_entropy_with_logits(logits, batch_sy)
                loss_aug = F.binary_cross_entropy_with_logits(logits_aug, batch_sy)
                loss_recon = F.mse_loss(recon_s, batch_sx) + F.mse_loss(
                    recon_t, batch_tx
                )
                loss_kl = -0.5 * torch.mean(1 + logvar_s - mu_s.pow(2) - logvar_s.exp())
                loss_kl = loss_kl - 0.5 * torch.mean(
                    1 + logvar_t - mu_t.pow(2) - logvar_t.exp()
                )
                loss_align = coral_loss(
                    z_source[: min(len(z_source), len(z_target))],
                    z_target[: min(len(z_source), len(z_target))],
                )
                loss = (
                    loss_sup
                    + args.augment_weight * loss_aug
                    + args.recon_weight * loss_recon
                    + args.kl_weight * loss_kl
                    + args.align_weight * loss_align
                )
            loss.backward()
            opt.step()
            losses.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "supervised": float(loss_sup.detach().cpu()),
                    "align": float(loss_align.detach().cpu()),
                }
            )
        if epoch == 0 or (epoch + 1) % args.log_every == 0 or epoch == args.epochs - 1:
            row = {
                "fold": fold,
                "epoch": epoch + 1,
                "loss": float(np.mean([x["loss"] for x in losses])),
                "supervised": float(np.mean([x["supervised"] for x in losses])),
                "align": float(np.mean([x["align"] for x in losses])),
            }
            history.append(row)
            print(f"[{method}] {row}")
    return model, pd.DataFrame(history)


def predict_fold(
    method: str,
    fold: int,
    model: nn.Module,
    data: DataBundle,
    args,
    device: torch.device,
) -> pd.DataFrame:
    pred_parts = []
    model.eval()
    for protocol in ["PR0", "PR1"]:
        rows = target_rows(data.target, protocol)
        x, d = pair_arrays(rows, data.target, data.fps)
        scores = []
        with torch.no_grad():
            for batch_x, batch_d in make_loader(
                x, d, batch_size=args.batch_size, shuffle=False, seed=args.seed
            ):
                batch_x = batch_x.to(device)
                batch_d = batch_d.to(device)
                if method == "DruID_TransDRP_UDA":
                    logits, _ = model.target_logits(batch_x, batch_d)
                else:
                    logits, *_ = model.target_logits(batch_x, batch_d)
                scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
        out = rows.copy()
        out["score"] = scores
        out["y_pred"] = (out["score"] >= 0.5).astype(int)
        out["fold"] = fold
        out["protocol"] = protocol
        out["method"] = method
        pred_parts.append(out)
    return pd.concat(pred_parts, ignore_index=True)


def summarize(pred: pd.DataFrame, method: str):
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
                "positive_rate": float(df["y_true"].mean()),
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
    summary.insert(0, "method", method)
    summary.insert(1, "setting", "zero_shot_source_supervised_unlabeled_target_uda")
    return fold_metrics, per_drug, summary


def run_method(method: str, data: DataBundle, args, device: torch.device) -> None:
    out_dir = OUT_ROOT / method
    out_dir.mkdir(parents=True, exist_ok=True)
    all_pred = []
    histories = []
    for fold in range(args.n_folds):
        set_seed(args.seed + fold)
        model, hist = train_fold(method, fold, data, args, device)
        hist.insert(0, "method", method)
        histories.append(hist)
        all_pred.append(predict_fold(method, fold, model, data, args, device))
        torch.save(model.state_dict(), out_dir / f"{method}_fold{fold}.pt")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pred = pd.concat(all_pred, ignore_index=True)
    fold_metrics, per_drug, summary = summarize(pred, method)
    pred.to_csv(out_dir / f"{method}_predictions.csv", index=False)
    fold_metrics.to_csv(out_dir / f"{method}_fold_metrics.csv", index=False)
    per_drug.to_csv(out_dir / f"{method}_per_drug.csv", index=False)
    summary.to_csv(out_dir / f"{method}_summary.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        out_dir / f"{method}_train_history.csv", index=False
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="DruID_TransDRP_UDA,GANDALF_TransDRP_UDA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--align-weight", type=float, default=0.1)
    parser.add_argument("--recon-weight", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=0.001)
    parser.add_argument("--augment-weight", type=float, default=0.5)
    parser.add_argument("--augment-noise", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = build_data(args.seed, args.n_folds)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in methods:
        run_method(method, data, args, device)


if __name__ == "__main__":
    main()


def objective(model, method, args, batch_sx, batch_sd, batch_sy, batch_tx):
    if method == "DruID_TransDRP_UDA":
        logits, z_source = model.source_logits(batch_sx, batch_sd)
        z_target = model.target_encoder(batch_tx)
        loss_sup = F.binary_cross_entropy_with_logits(logits, batch_sy)
        loss_align = coral_loss(
            z_source[: min(len(z_source), len(z_target))],
            z_target[: min(len(z_source), len(z_target))],
        )
        loss = loss_sup + args.align_weight * loss_align
    else:
        logits, z_source, mu_s, logvar_s, recon_s = model.source_logits(
            batch_sx, batch_sd, 0.0
        )
        logits_aug, _, _, _, _ = model.source_logits(
            batch_sx, batch_sd, args.augment_noise
        )
        z_target, mu_t, logvar_t, recon_t = model.target_vae(batch_tx)
        loss_sup = F.binary_cross_entropy_with_logits(logits, batch_sy)
        loss_aug = F.binary_cross_entropy_with_logits(logits_aug, batch_sy)
        loss_recon = F.mse_loss(recon_s, batch_sx) + F.mse_loss(recon_t, batch_tx)
        loss_kl = -0.5 * torch.mean(1 + logvar_s - mu_s.pow(2) - logvar_s.exp())
        loss_kl = loss_kl - 0.5 * torch.mean(
            1 + logvar_t - mu_t.pow(2) - logvar_t.exp()
        )
        loss_align = coral_loss(
            z_source[: min(len(z_source), len(z_target))],
            z_target[: min(len(z_source), len(z_target))],
        )
        loss = (
            loss_sup
            + args.augment_weight * loss_aug
            + args.recon_weight * loss_recon
            + args.kl_weight * loss_kl
            + args.align_weight * loss_align
        )
    return loss
