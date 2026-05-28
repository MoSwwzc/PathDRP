from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

import config


DEFAULT_OMICS_DIR = Path(
    "/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/omicsdata/CCLE_DATASET_S13-S26"
)
DEFAULT_SAMPLE_INFO = Path(
    "/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/origindata/ccle_sample_info.csv"
)
DEFAULT_OMICS_FILES = {
    "expression": "Table_S13_CCLE_Gene_expression.csv",
    "cnv": "Table_S18_CCLE_Copy_number_variation.csv",
    "mutation": "Table_S17_CCLE_Mutation.csv",
    "methylation": "Table_S16_CCLE_Methylation.csv",
}


def parse_modalities(value):
    if isinstance(value, str):
        return [item.strip().lower() for item in value.split(",") if item.strip()]
    return [str(item).strip().lower() for item in value if str(item).strip()]


def load_source_labeled_samples(gex_features_df, drug, measurement):
    """Return the TransDRP source sample order used by the labeled GDSC loader."""
    drugs_to_keep = [item.lower() for item in drug]
    gex_no_tissue = gex_features_df.drop(columns="Tissue")

    gdsc1_response = pd.read_csv(config.gdsc_target_file1)
    gdsc2_response = pd.read_csv(config.gdsc_target_file2)
    gdsc1_sensitivity_df = gdsc1_response[["COSMIC_ID", "DRUG_NAME", measurement]]
    gdsc2_sensitivity_df = gdsc2_response[["COSMIC_ID", "DRUG_NAME", measurement]]
    gdsc1_sensitivity_df.loc[:, "DRUG_NAME"] = gdsc1_sensitivity_df["DRUG_NAME"].str.lower()
    gdsc2_sensitivity_df.loc[:, "DRUG_NAME"] = gdsc2_sensitivity_df["DRUG_NAME"].str.lower()
    gdsc1_sensitivity_df = gdsc1_sensitivity_df.loc[gdsc1_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]
    gdsc2_sensitivity_df = gdsc2_sensitivity_df.loc[gdsc2_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]

    gdsc1_target_df = gdsc1_sensitivity_df.groupby(["COSMIC_ID", "DRUG_NAME"]).mean()
    gdsc2_target_df = gdsc2_sensitivity_df.groupby(["COSMIC_ID", "DRUG_NAME"]).mean()
    gdsc1_target_df = gdsc1_target_df.loc[gdsc1_target_df.index.difference(gdsc2_target_df.index)]
    gdsc_target_df = pd.concat([gdsc1_target_df, gdsc2_target_df])
    target_df = gdsc_target_df.reset_index().pivot_table(
        values=measurement, index="COSMIC_ID", columns="DRUG_NAME"
    )

    ccle_sample_info = pd.read_csv(config.ccle_sample_file, index_col=1)
    ccle_sample_info = ccle_sample_info.loc[ccle_sample_info.index.dropna()]
    ccle_sample_info.index = ccle_sample_info.index.astype("int")
    gdsc_sample_info = pd.read_csv(config.gdsc_sample_file, header=0, index_col=1)
    gdsc_sample_info = gdsc_sample_info.loc[gdsc_sample_info.index.dropna()]
    gdsc_sample_info.index = gdsc_sample_info.index.astype("int")
    gdsc_sample_mapping = gdsc_sample_info.merge(
        ccle_sample_info, left_index=True, right_index=True, how="inner"
    )[["ModelID"]]
    target_df.index = target_df.index.map(gdsc_sample_mapping.to_dict()["ModelID"])
    target_df = target_df.loc[target_df.index.dropna()]
    ccle_target_df = target_df[drugs_to_keep]
    return list(gex_no_tissue.index.intersection(ccle_target_df.index))


def _standardize_block(df):
    values = df.values.astype(np.float32)
    if np.isnan(values).any():
        med = np.nanmedian(values, axis=0)
        med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        rows, cols = np.where(np.isnan(values))
        values[rows, cols] = med[cols]
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    values = (values - mean) / np.where(std < 1e-6, 1.0, std)
    row_norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.where(row_norm < 1e-6, 1.0, row_norm)


def build_source_mog_graph(
    source_sample_ids,
    modalities,
    k=10,
    omics_dir=DEFAULT_OMICS_DIR,
    sample_info_path=DEFAULT_SAMPLE_INFO,
):
    """Build a source-only CCLE multi-omics KNN graph indexed by source rows."""
    modalities = parse_modalities(modalities)
    missing = [item for item in modalities if item not in DEFAULT_OMICS_FILES]
    if missing:
        raise ValueError(f"Unknown MOG modalities: {missing}")

    sample_info_path = Path(sample_info_path)
    omics_dir = Path(omics_dir)
    if not sample_info_path.exists():
        raise FileNotFoundError(f"Missing CCLE sample info for MOG graph: {sample_info_path}")
    sample_info = pd.read_csv(sample_info_path)
    if "DepMap_ID" not in sample_info.columns or "CCLE_Name" not in sample_info.columns:
        raise ValueError("MOG sample info must contain DepMap_ID and CCLE_Name columns")
    depmap_to_ccle = dict(zip(sample_info["DepMap_ID"].astype(str), sample_info["CCLE_Name"].astype(str)))

    omics_tables = {}
    for modality in modalities:
        path = omics_dir / DEFAULT_OMICS_FILES[modality]
        if not path.exists():
            raise FileNotFoundError(f"Missing CCLE {modality} table for MOG graph: {path}")
        omics_tables[modality] = pd.read_csv(path, index_col=0)

    paired_source_indices = []
    paired_source_ids = []
    paired_ccle_ids = []
    per_modality_rows = {modality: [] for modality in modalities}
    for source_idx, depmap_id in enumerate(source_sample_ids):
        ccle_name = depmap_to_ccle.get(str(depmap_id))
        if ccle_name is None:
            continue
        if any(ccle_name not in omics_tables[modality].index for modality in modalities):
            continue
        paired_source_indices.append(source_idx)
        paired_source_ids.append(str(depmap_id))
        paired_ccle_ids.append(ccle_name)
        for modality in modalities:
            per_modality_rows[modality].append(omics_tables[modality].loc[ccle_name])

    if len(paired_source_indices) < 2:
        empty_edges = pd.DataFrame(columns=["source_i", "source_j", "sample_i", "sample_j", "weight"])
        stats = pd.DataFrame([{
            "n_source_samples": len(source_sample_ids),
            "n_paired_source_samples": len(paired_source_indices),
            "n_edges": 0,
            "mog_graph_k": k,
            "modalities": ",".join(modalities),
            "mean_edge_weight": 0.0,
            "min_edge_weight": 0.0,
            "max_edge_weight": 0.0,
        }])
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32), stats, empty_edges

    blocks = []
    for modality in modalities:
        block_df = pd.DataFrame(per_modality_rows[modality], index=paired_source_ids)
        blocks.append(_standardize_block(block_df))
    features = np.concatenate(blocks, axis=1).astype(np.float32)
    k_eff = max(1, min(int(k), len(paired_source_indices) - 1))

    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine")
    nbrs.fit(features)
    distances, indices = nbrs.kneighbors(features)

    edge_to_weight = {}
    for local_i in range(len(paired_source_indices)):
        global_i = int(paired_source_indices[local_i])
        for dist, local_j in zip(distances[local_i, 1:], indices[local_i, 1:]):
            global_j = int(paired_source_indices[int(local_j)])
            sim = max(0.0, 1.0 - float(dist))
            if global_i == global_j or sim <= 0:
                continue
            edge_to_weight[(global_i, global_j)] = max(sim, edge_to_weight.get((global_i, global_j), 0.0))
            edge_to_weight[(global_j, global_i)] = max(sim, edge_to_weight.get((global_j, global_i), 0.0))

    edges = list(edge_to_weight)
    weights = [edge_to_weight[item] for item in edges]
    if not edges:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(weights, dtype=torch.float32)

    edge_rows = []
    source_ids_by_idx = {idx: sid for idx, sid in zip(paired_source_indices, paired_source_ids)}
    for (src, dst), weight in zip(edges, weights):
        edge_rows.append({
            "source_i": src,
            "source_j": dst,
            "sample_i": source_ids_by_idx.get(src, ""),
            "sample_j": source_ids_by_idx.get(dst, ""),
            "weight": weight,
        })
    edges_df = pd.DataFrame(edge_rows)
    stats_df = pd.DataFrame([{
        "n_source_samples": len(source_sample_ids),
        "n_paired_source_samples": len(paired_source_indices),
        "n_edges": len(edges),
        "mog_graph_k": k_eff,
        "modalities": ",".join(modalities),
        "feature_dim": features.shape[1],
        "mean_edge_weight": float(np.mean(weights)) if weights else 0.0,
        "min_edge_weight": float(np.min(weights)) if weights else 0.0,
        "max_edge_weight": float(np.max(weights)) if weights else 0.0,
    }])
    return edge_index, edge_weight, stats_df, edges_df
