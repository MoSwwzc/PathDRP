from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from mog_graph import load_source_labeled_samples


DEFAULT_GDSC_OMICS_DIR = Path("/media/4T2/zc/data1111111/GDSC_DATASET_S1-S12")
GDSC_OMICS_FILES = {
    "rna": "Table_S1_GDSC_Gene_expression.csv",
    "meth": "Table_S2_GDSC_Methylation.csv",
    "mut": "Table_S3_GDSC_Mutation.csv",
    "cnv": "Table_S4_GDSC_Copy_number_variation.csv",
}


def _read_omics_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


def _standardize_values(df: pd.DataFrame) -> np.ndarray:
    values = df.values.astype(np.float32)
    if np.isnan(values).any():
        med = np.nanmedian(values, axis=0)
        med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        rows, cols = np.where(np.isnan(values))
        values[rows, cols] = med[cols]
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return ((values - mean) / np.where(std < 1e-6, 1.0, std)).astype(np.float32)


def build_gdsc_privileged_bank(
    gex_features_df: pd.DataFrame,
    drug: list[str],
    measurement: str,
    omics_dir: str | Path = DEFAULT_GDSC_OMICS_DIR,
):
    """Build a CPU tensor bank of GDSC four-omics aligned to TransDRP source rows."""
    source_sample_ids = load_source_labeled_samples(
        gex_features_df=gex_features_df,
        drug=drug,
        measurement=measurement,
    )
    ccle_sample_info = pd.read_csv(config.ccle_sample_file)
    depmap_to_cosmic = dict(zip(ccle_sample_info["ModelID"].astype(str), ccle_sample_info["COSMICID"]))

    omics_dir = Path(omics_dir)
    tables = {
        modality: _read_omics_table(omics_dir / filename)
        for modality, filename in GDSC_OMICS_FILES.items()
    }
    standardized = {
        modality: pd.DataFrame(_standardize_values(table), index=table.index, columns=table.columns)
        for modality, table in tables.items()
    }

    input_dims = {modality: int(table.shape[1]) for modality, table in tables.items()}
    tensors = {
        modality: torch.zeros((len(source_sample_ids), input_dims[modality]), dtype=torch.float32)
        for modality in tables
    }
    available = torch.zeros(len(source_sample_ids), dtype=torch.bool)
    mapped = 0
    per_modality_counts = {modality: 0 for modality in tables}

    for source_idx, depmap_id in enumerate(source_sample_ids):
        cosmic_id = depmap_to_cosmic.get(str(depmap_id))
        if pd.isna(cosmic_id):
            continue
        mapped += 1
        gdsc_id = str(int(float(cosmic_id)))
        has_all = True
        for modality, table in standardized.items():
            if gdsc_id not in table.index:
                has_all = False
                continue
            values = table.loc[gdsc_id].values.astype(np.float32)
            tensors[modality][source_idx] = torch.from_numpy(values)
            per_modality_counts[modality] += 1
        if has_all:
            available[source_idx] = True

    bank = {
        "modalities": tensors,
        "available": available,
        "input_dims": input_dims,
        "source_sample_ids": list(source_sample_ids),
    }
    stats = pd.DataFrame([{
        "n_source_samples": len(source_sample_ids),
        "n_mapped_to_cosmic": mapped,
        "n_complete_all4": int(available.sum().item()),
        **{f"n_{modality}": count for modality, count in per_modality_counts.items()},
        **{f"dim_{modality}": dim for modality, dim in input_dims.items()},
    }])
    return bank, stats


def gather_privileged_modalities(bank: dict, source_indices: torch.Tensor, device):
    """Gather a batch of privileged modalities and complete-case mask."""
    source_indices_cpu = source_indices.detach().cpu().long()
    available = bank["available"][source_indices_cpu].to(device)
    modalities = {}
    for modality, tensor in bank["modalities"].items():
        data = tensor[source_indices_cpu].to(device)
        modalities[modality] = {"data": data, "mask": available}
    return modalities, available
