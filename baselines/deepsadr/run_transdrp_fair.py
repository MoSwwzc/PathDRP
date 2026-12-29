#!/usr/bin/env python3
"""Fair TransDRP-style DeepSADR evaluation on the 9 TCGA drugs.

This keeps the DeepSADR model classes unchanged, but replaces the original
patient random split with source-domain 5-fold training and full TCGA testing.
TCGA labels are read from TransDRP/data/TCGA_labels.csv and scored under both
PR=0 and PR=1 protocols.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    auc,
)
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Data
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from DataLoader import smiles_to_graph
from rdkit import Chem
from rdkit.Chem import BRICS
from DeepModel.model import SupervisedVGAE, TransferLearningModel


ROOT = Path(__file__).resolve().parent
import os

TRANS_DRP = Path(
    os.environ.get("PATHDRP_ROOT", str(Path(__file__).resolve().parents[2]))
)
MVAEDA_DATA = Path(os.environ.get("DEEPSADR_DATA", str(TRANS_DRP / "data/MVAEDA")))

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

CELL_IN_DIM = [161, 122, 87, 166, 154, 80, 84, 56, 64, 152, 125, 86, 89]
DRUG_GRAPH_CACHE = {}
DRUG_BATCH_CACHE = {}


class PairDataset(Dataset):
    def __init__(self, rows: list[tuple[str, str, int]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, str, int]:
        return self.rows[index]


@dataclass
class DataBundle:
    source_features: pd.DataFrame
    target_features: pd.DataFrame
    source_response: pd.DataFrame
    cell_smiles: pd.Series
    target_smiles: pd.Series
    tcga_labels: pd.DataFrame


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_args(parsed: argparse.Namespace) -> argparse.Namespace:
    args = argparse.Namespace()
    args.out_dir = parsed.out_dir
    args.device = parsed.device
    args.seed = parsed.seed
    args.n_folds = parsed.n_folds
    args.low_fidelity_label = ["SD"]
    args.node_latent_dim = 50
    args.graph_latent_dim = 256
    args.cell_in_dim = CELL_IN_DIM
    args.cell_out_dim = 32
    args.pre_epochs = parsed.pre_epochs
    args.low_checkpoint = parsed.low_checkpoint
    args.epochs = parsed.epochs
    args.batch = parsed.batch_size
    args.in_dim = 32
    args.hidden_dim = 128
    args.latent_dim = 64
    args.dim_output = 64
    args.num_heads = 4
    args.thred = parsed.threshold
    args.fu_thred = 0.5
    args.skip = parsed.skip
    args.drugs = parsed.drugs or DRUGS
    args.num_layer = 6
    args.emb_dim = 32
    args.drop_ratio = 0.5
    args.graph_pooling = "mean"
    args.JK = "last"
    args.gnn_type = "GCN"
    args.virtual_node = False
    args.residual = False
    args.num_layers = 6
    args.s_in_dim = 9
    args.s_out_dim = 32
    args.s_hidden_dim = 32
    args.use_pe = True
    args.use_edge_feat = True
    args.use_norm = True
    args.use_residual = True
    args.use_ffn = True
    args.use_dropout = True
    args.dropout = 0.5
    return args


def load_data() -> DataBundle:
    features = pd.read_csv(MVAEDA_DATA / "wiser_1426gene_features.csv", index_col=0)
    features = features.drop(columns=["Tissue"], errors="ignore")
    source_features = features.loc[
        features.index.astype(str).str.startswith("ACH")
    ].copy()
    target_features = features.loc[
        features.index.astype(str).str.startswith("TCGA")
    ].copy()
    target_features.index = target_features.index.map(lambda x: str(x)[:12])
    target_features = target_features.groupby(level=0).mean()

    source_response = pd.read_csv(
        Path(os.environ.get("DEEPSADR_INPUT", ROOT / "data"))
        / "Cell"
        / "DC_response.csv"
    )
    source_response["drug_key"] = source_response["DRUG_NAME"].str.lower().str.strip()
    source_response = source_response.loc[
        source_response["COSMIC_ID"].isin(source_features.index)
        & source_response["drug_key"].isin([d.lower() for d in DRUGS])
    ].copy()

    cell_smiles_df = pd.read_csv(
        Path(os.environ.get("DEEPSADR_INPUT", ROOT / "data"))
        / "Cell"
        / "drugs_Smiles.csv"
    )
    cell_smiles_df["drug_key"] = cell_smiles_df["Name"].str.lower().str.strip()
    cell_smiles = cell_smiles_df.drop_duplicates("drug_key").set_index("drug_key")[
        "Ismiles"
    ]

    patient_smiles_df = pd.read_csv(
        Path(os.environ.get("DEEPSADR_INPUT", ROOT / "data"))
        / "Patient"
        / "drugs_Smiles.csv"
    )
    patient_smiles_df["drug_key"] = patient_smiles_df["Name"].str.lower().str.strip()
    target_smiles = (
        patient_smiles_df.drop_duplicates("drug_key")
        .set_index("drug_key")["Ismiles"]
        .copy()
    )
    aliases = {"5-fluorouracil": "fluorouracil"}
    for drug in DRUGS:
        key = drug.lower()
        if key not in target_smiles.index and aliases.get(key) in target_smiles.index:
            target_smiles.loc[key] = target_smiles.loc[aliases[key]]
        if key not in target_smiles.index and key in cell_smiles.index:
            target_smiles.loc[key] = cell_smiles.loc[key]

    labels = pd.read_csv(
        Path(os.environ.get("PATHDRP_LABELS", TRANS_DRP / "data/TCGA_labels.csv")),
        index_col=0,
    )
    return DataBundle(
        source_features,
        target_features,
        source_response,
        cell_smiles,
        target_smiles,
        labels,
    )


def split_gene(
    batch_gene_exp: pd.DataFrame, device: torch.device
) -> list[torch.Tensor]:
    values = batch_gene_exp.values.astype("float32")
    subs = []
    start = 0
    for width in CELL_IN_DIM:
        end = start + width
        subs.append(
            torch.tensor(values[:, start:end], dtype=torch.float32, device=device)
        )
        start = end
    return subs


def make_loader(
    rows: list[tuple[str, str, int]], batch_size: int, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        PairDataset(rows), batch_size=batch_size, shuffle=shuffle, num_workers=0
    )


def _drug_parts(smiles: str, skip: int):
    key = (smiles, skip)
    if key not in DRUG_GRAPH_CACHE:
        mol = Chem.MolFromSmiles(smiles)
        DRUG_GRAPH_CACHE[key] = [
            smiles_to_graph(sub_mol, skip)
            for sub_mol in BRICS.BRICSDecompose(mol, returnMols=True)
        ]
    return DRUG_GRAPH_CACHE[key]


def split_drug_smiles_cached(drugs_smiles, skip: int, device: torch.device):
    smiles_tuple = tuple(str(s) for s in drugs_smiles)
    cache_key = (smiles_tuple, skip, str(device))
    if cache_key in DRUG_BATCH_CACHE:
        return DRUG_BATCH_CACHE[cache_key]

    batch = []
    drug_cell_batch = []
    edge_idxes, edge_feats, node_feats, lstnode, sub_batch, pe = (
        [[], []],
        [],
        [],
        0,
        [],
        [],
    )
    sub_num = 0
    for sample_idx, smiles in enumerate(smiles_tuple):
        parts = _drug_parts(smiles, skip)
        batch.extend([sample_idx] * len(parts))
        drug_cell_batch.extend([sample_idx] * (len(parts) + 13))
        for x, edge_index, edge_attr, p in parts:
            node_feats.extend(x)
            pe.extend(p)
            edge_idxes[0].extend([idx + lstnode for idx in edge_index[0]])
            edge_idxes[1].extend([idx + lstnode for idx in edge_index[1]])
            edge_feats.extend(edge_attr)
            sub_batch.extend([sub_num] * len(x))
            lstnode += len(x)
            sub_num += 1

    data = Data(
        x=torch.tensor(np.array(node_feats), dtype=torch.long, device=device),
        edge_index=torch.tensor(np.array(edge_idxes), dtype=torch.long, device=device),
        edge_attr=torch.tensor(np.array(edge_feats), dtype=torch.long, device=device),
        pe=torch.tensor(np.array(pe), dtype=torch.float, device=device),
        batch=torch.tensor(np.array(sub_batch), dtype=torch.long, device=device),
    )
    batch_tensor = torch.tensor(np.array(batch), dtype=torch.long, device=device)
    drug_cell_batch_tensor = torch.tensor(
        np.array(drug_cell_batch), dtype=torch.long, device=device
    )
    DRUG_BATCH_CACHE[cache_key] = (data, batch_tensor, drug_cell_batch_tensor)
    return DRUG_BATCH_CACHE[cache_key]


def source_rows(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    return [
        (r.COSMIC_ID, r.drug_key, int(r.drug_response))
        for r in df.itertuples(index=False)
    ]


def target_rows(
    bundle: DataBundle, drug: str, protocol: str
) -> list[tuple[str, str, int]]:
    response_map = {
        "Complete Response": 1,
        "Partial Response": 1 if protocol == "PR1" else 0,
        "Clinical Progressive Disease": 0,
        "Stable Disease": 0,
    }
    label_df = bundle.tcga_labels.loc[bundle.tcga_labels[drug].notna(), [drug]]
    patients = label_df.index.intersection(bundle.target_features.index)
    rows = []
    for patient in patients:
        rows.append(
            (patient, drug.lower(), int(response_map[label_df.loc[patient, drug]]))
        )
    return rows


def forward_low(
    model: SupervisedVGAE,
    rows_batch,
    features: pd.DataFrame,
    smiles: pd.Series,
    args,
    device,
):
    names, drug_names, labels = rows_batch
    names = list(names)
    drug_names = [str(d).lower() for d in drug_names]
    labels = torch.as_tensor(labels, dtype=torch.float32, device=device)
    batch_features = features.loc[names]
    batch_smiles = smiles.loc[drug_names]
    cell_subs = split_gene(batch_features, device)
    drug_subs, batch, drug_cell_batch = split_drug_smiles_cached(
        batch_smiles, args.skip, device
    )
    pred, mu, logvar, z = model(cell_subs, drug_subs, batch, drug_cell_batch)
    return (
        pred.squeeze(),
        labels,
        mu,
        logvar,
        z,
        drug_cell_batch,
        cell_subs,
        drug_subs,
        batch,
    )


def train_low(
    args, bundle: DataBundle, device: torch.device, out_dir: Path
) -> SupervisedVGAE:
    ckpt = out_dir / "low_fidelity_model.pt"
    if args.low_checkpoint is not None:
        src_ckpt = Path(args.low_checkpoint)
        if not src_ckpt.exists():
            raise FileNotFoundError(f"Low-fidelity checkpoint not found: {src_ckpt}")
        if src_ckpt.resolve() != ckpt.resolve():
            shutil.copy2(src_ckpt, ckpt)
        return torch.load(ckpt, map_location=device, weights_only=False)

    if ckpt.exists():
        return torch.load(ckpt, map_location=device, weights_only=False)

    rows = source_rows(bundle.source_response)
    loader = make_loader(rows, args.batch, shuffle=True)
    model = SupervisedVGAE(args, readout_type="adaptive").to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    best_loss = float("inf")
    for epoch in range(args.pre_epochs):
        model.train()
        losses = []
        for batch_rows in tqdm(loader, desc=f"pretrain epoch {epoch}", leave=False):
            optimizer.zero_grad()
            pred, labels, mu, logvar, _, drug_batch, _, _, _ = forward_low(
                model,
                batch_rows,
                bundle.source_features,
                bundle.cell_smiles,
                args,
                device,
            )
            loss = model.loss(pred, labels, mu, logvar, drug_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else float("inf")
        print(f"pretrain epoch {epoch}: loss={mean_loss:.6f}")
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model, ckpt)
    return torch.load(ckpt, map_location=device, weights_only=False)


def predict_high(high_model, low_model_no, loader, features, smiles, args, device):
    high_model.eval()
    low_model_no.eval()
    all_names, all_drugs, all_labels, all_preds = [], [], [], []
    with torch.no_grad():
        for rows_batch in loader:
            names, drug_names, labels_raw = rows_batch
            names_l = list(names)
            drug_l = [str(d).lower() for d in drug_names]
            labels = torch.as_tensor(labels_raw, dtype=torch.float32, device=device)
            batch_features = features.loc[names_l]
            batch_smiles = smiles.loc[drug_l]
            cell_subs = split_gene(batch_features, device)
            drug_subs, batch, graph_batch = split_drug_smiles_cached(
                batch_smiles, args.skip, device
            )
            _, _, _, z = low_model_no(
                [x.clone() for x in cell_subs], drug_subs, batch, graph_batch
            )
            l_g = low_model_no.get_graph_embedding(z, graph_batch)
            pred = high_model(cell_subs, drug_subs, batch, graph_batch, l_g).squeeze()
            all_names.extend(names_l)
            all_drugs.extend(drug_l)
            all_labels.extend(labels.detach().cpu().numpy().reshape(-1).tolist())
            all_preds.extend(pred.detach().cpu().numpy().reshape(-1).tolist())
    return pd.DataFrame(
        {
            "sample": all_names,
            "drug_key": all_drugs,
            "true_label": all_labels,
            "pred_prob": all_preds,
        }
    )


def metrics(y_true, y_score) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score > 0.5).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return {
        "auc": float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) > 1
        else 0.5,
        "aupr": float(average_precision_score(y_true, y_score)),
        "aupr_trapezoid": float(auc(recall, precision)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_and_eval_drug(
    drug: str,
    fold: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    low_model,
    args,
    bundle,
    device,
    out_dir: Path,
):
    set_seed(args.seed + fold)
    low_for_high = torch.load(
        out_dir / "low_fidelity_model.pt", map_location=device, weights_only=False
    )
    low_no = torch.load(
        out_dir / "low_fidelity_model.pt", map_location=device, weights_only=False
    )
    high = TransferLearningModel(low_for_high, args, freeze_gnn=True).to(device)
    optimizer = optim.Adam(high.parameters(), lr=1e-4)
    train_loader = make_loader(source_rows(train_df), args.batch, shuffle=True)
    val_loader = make_loader(source_rows(val_df), args.batch, shuffle=False)

    best_val_auc = -1.0
    best_state = None
    for epoch in range(args.epochs):
        high.train()
        for rows_batch in tqdm(
            train_loader, desc=f"{drug} fold {fold} epoch {epoch}", leave=False
        ):
            optimizer.zero_grad()
            names, drug_names, labels_raw = rows_batch
            names_l = list(names)
            drug_l = [str(d).lower() for d in drug_names]
            labels = torch.as_tensor(labels_raw, dtype=torch.float32, device=device)
            batch_features = bundle.source_features.loc[names_l]
            batch_smiles = bundle.cell_smiles.loc[drug_l]
            cell_subs = split_gene(batch_features, device)
            drug_subs, batch, graph_batch = split_drug_smiles_cached(
                batch_smiles, args.skip, device
            )
            low_no.eval()
            with torch.no_grad():
                _, _, _, z = low_no(
                    [x.clone() for x in cell_subs], drug_subs, batch, graph_batch
                )
                l_g = low_no.get_graph_embedding(z, graph_batch)
            pred = high(
                cell_subs, drug_subs, batch, graph_batch, l_g.requires_grad_(True)
            ).squeeze()
            loss = F.mse_loss(pred, labels)
            loss.backward()
            optimizer.step()

        val_pred = predict_high(
            high,
            low_no,
            val_loader,
            bundle.source_features,
            bundle.cell_smiles,
            args,
            device,
        )
        val_metrics = metrics(val_pred["true_label"], val_pred["pred_prob"])
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = {k: v.detach().cpu() for k, v in high.state_dict().items()}
    if best_state is not None:
        high.load_state_dict(best_state)
    return high, low_no, best_val_auc


def run(args) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_data()
    low_model = train_low(args, bundle, device, out_dir)
    del low_model

    all_fold_metrics = []
    all_predictions = []
    for drug in args.drugs:
        drug_key = drug.lower()
        df = bundle.source_response.loc[
            bundle.source_response["drug_key"] == drug_key
        ].copy()
        skf = StratifiedKFold(
            n_splits=args.n_folds, shuffle=True, random_state=args.seed
        )
        y = df["drug_response"].astype(int).values
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, y)):
            train_df, val_df = df.iloc[train_idx].copy(), df.iloc[val_idx].copy()
            high, low_no, best_val_auc = train_and_eval_drug(
                drug_key, fold, train_df, val_df, None, args, bundle, device, out_dir
            )
            for protocol in ["PR0", "PR1"]:
                rows = target_rows(bundle, drug, protocol)
                test_loader = make_loader(rows, args.batch, shuffle=False)
                pred_df = predict_high(
                    high,
                    low_no,
                    test_loader,
                    bundle.target_features,
                    bundle.target_smiles,
                    args,
                    device,
                )
                pred_df.insert(0, "protocol", protocol)
                pred_df.insert(1, "fold", fold)
                pred_df.insert(2, "drug", drug)
                pred_df["best_source_val_auc"] = best_val_auc
                all_predictions.append(pred_df)
                m = metrics(pred_df["true_label"], pred_df["pred_prob"])
                m.update(
                    {
                        "protocol": protocol,
                        "drug": drug,
                        "fold": fold,
                        "n_test": len(pred_df),
                        "n_pos": int(np.sum(pred_df["true_label"])),
                        "pos_ratio": float(np.mean(pred_df["true_label"])),
                        "best_source_val_auc": best_val_auc,
                    }
                )
                all_fold_metrics.append(m)

            fold_dir = out_dir / "checkpoints" / drug.replace("/", "_") / f"fold-{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(high.state_dict(), fold_dir / "high_model_state.pt")

    fold_metrics = pd.DataFrame(all_fold_metrics)
    predictions = pd.concat(all_predictions, ignore_index=True)
    per_drug = (
        fold_metrics.groupby(["protocol", "drug"], sort=False)
        .mean(numeric_only=True)
        .reset_index()
    )
    summary = (
        per_drug.groupby("protocol", sort=False)[
            ["auc", "aupr", "aupr_trapezoid", "acc", "f1"]
        ]
        .mean()
        .reset_index()
    )

    fold_metrics.to_csv(
        out_dir / "deepsadr_transdrp_fair_fold_metrics.csv", index=False
    )
    per_drug.to_csv(out_dir / "deepsadr_transdrp_fair_per_drug.csv", index=False)
    summary.to_csv(out_dir / "deepsadr_transdrp_fair_summary.csv", index=False)
    predictions.to_csv(out_dir / "deepsadr_transdrp_fair_predictions.csv", index=False)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(summary.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(ROOT / "results_transdrp_fair"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--pre-epochs", type=int, default=200)
    parser.add_argument("--low-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--skip", type=int, default=10)
    parser.add_argument("--drugs", nargs="*", default=None)
    return make_args(parser.parse_args())


if __name__ == "__main__":
    run(parse_args())
