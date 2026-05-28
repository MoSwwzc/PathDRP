from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def collect_source_stats(train_dataloader, n_categories, n_drugs):
    category_counts = np.zeros(n_categories, dtype=np.float32)
    label_counts = np.zeros(n_drugs, dtype=np.float32)
    for batch in train_dataloader:
        y = batch[1].detach().cpu().numpy()
        mask = batch[2].detach().cpu().numpy()
        tissue = batch[3].detach().cpu().numpy().astype(int)
        for item in tissue:
            if 0 <= item < n_categories:
                category_counts[item] += 1
        label_counts += (mask > 0).sum(axis=0)
    return category_counts, label_counts


def _clip_gamma(gamma, gamma_min, gamma_max):
    return float(np.clip(gamma, gamma_min, gamma_max))


def build_confidence_weighted_spg_graph(
    base_graph,
    tissue_names,
    drug_names,
    train_dataloader,
    mode="category_size",
    gamma=0.1,
    min_category_size=20,
    label_threshold=100,
    gamma_min=0.0,
    gamma_max=0.1,
    graph_agreement=None,
    source_val_auc_by_drug=None,
    fold=0,
):
    """Build a pure-UDA residual SPG graph with data-driven gamma values."""
    mode = str(mode).lower()
    base_graph = np.asarray(base_graph, dtype=np.float32)
    n_categories = base_graph.shape[0]
    n_drugs = len(drug_names)
    category_counts, label_counts = collect_source_stats(train_dataloader, n_categories, n_drugs)
    gamma = float(gamma)
    gamma_min = float(gamma_min)
    gamma_max = float(gamma_max)
    eye = np.eye(n_categories, dtype=np.float32)
    rows = []

    if mode == "none":
        gamma_by_category = np.full(n_categories, _clip_gamma(gamma, gamma_min, gamma_max), dtype=np.float32)
        final_graph = np.vstack([
            (1.0 - gamma_by_category[c]) * eye[c] + gamma_by_category[c] * base_graph[c]
            for c in range(n_categories)
        ])
        for d_name in drug_names:
            for c, tissue in enumerate(tissue_names):
                rows.append({
                    "fold": fold,
                    "drug": d_name,
                    "category": tissue,
                    "gamma_eff": gamma_by_category[c],
                    "confidence_mode": mode,
                    "confidence_value": 1.0,
                })
        return final_graph.astype(np.float32), pd.DataFrame(rows)

    if mode == "category_size":
        denom = max(float(min_category_size), 1.0)
        confidence = np.clip(category_counts / denom, 0.0, 1.0)
        gamma_by_category = np.array([
            _clip_gamma(gamma * conf, gamma_min, gamma_max)
            for conf in confidence
        ], dtype=np.float32)
        final_graph = np.vstack([
            (1.0 - gamma_by_category[c]) * eye[c] + gamma_by_category[c] * base_graph[c]
            for c in range(n_categories)
        ])
        for d_name in drug_names:
            for c, tissue in enumerate(tissue_names):
                rows.append({
                    "fold": fold,
                    "drug": d_name,
                    "category": tissue,
                    "gamma_eff": gamma_by_category[c],
                    "confidence_mode": mode,
                    "confidence_value": float(confidence[c]),
                })
        return final_graph.astype(np.float32), pd.DataFrame(rows)

    if mode == "graph_confidence":
        if graph_agreement is None:
            graph_agreement = np.ones_like(base_graph, dtype=np.float32)
        agreement = np.clip(np.asarray(graph_agreement, dtype=np.float32), 0.0, 1.0)
        final_graph = np.zeros_like(base_graph, dtype=np.float32)
        gamma_edge = np.clip(gamma * agreement, gamma_min, gamma_max)
        for c in range(n_categories):
            off = np.arange(n_categories) != c
            final_graph[c, off] = gamma_edge[c, off] * base_graph[c, off]
            final_graph[c, c] = max(0.0, 1.0 - final_graph[c, off].sum())
        row_gamma = gamma_edge.mean(axis=1)
        row_conf = agreement.mean(axis=1)
        for d_name in drug_names:
            for c, tissue in enumerate(tissue_names):
                rows.append({
                    "fold": fold,
                    "drug": d_name,
                    "category": tissue,
                    "gamma_eff": float(row_gamma[c]),
                    "confidence_mode": mode,
                    "confidence_value": float(row_conf[c]),
                })
        return final_graph.astype(np.float32), pd.DataFrame(rows)

    if mode == "source_label_density":
        denom = max(float(label_threshold), 1.0)
        confidence = np.clip(label_counts / denom, 0.0, 1.0)
        gamma_by_drug = np.array([
            _clip_gamma(gamma * conf, gamma_min, gamma_max)
            for conf in confidence
        ], dtype=np.float32)
        graph_gamma = float(gamma_by_drug.mean()) if gamma_by_drug.size else 0.0
        final_graph = (1.0 - graph_gamma) * eye + graph_gamma * base_graph
        for d, d_name in enumerate(drug_names):
            for tissue in tissue_names:
                rows.append({
                    "fold": fold,
                    "drug": d_name,
                    "category": tissue,
                    "gamma_eff": float(gamma_by_drug[d]),
                    "confidence_mode": mode,
                    "confidence_value": float(confidence[d]),
                })
        return final_graph.astype(np.float32), pd.DataFrame(rows)

    if mode == "source_val_stability":
        source_val_auc_by_drug = source_val_auc_by_drug or {}
        confidence = []
        for d_name in drug_names:
            auc = source_val_auc_by_drug.get(d_name, np.nan)
            if auc is None or not np.isfinite(auc):
                confidence.append(0.0)
            else:
                confidence.append(float(np.clip((float(auc) - 0.5) / 0.5, 0.0, 1.0)))
        confidence = np.asarray(confidence, dtype=np.float32)
        gamma_by_drug = np.array([
            _clip_gamma(gamma * conf, gamma_min, gamma_max)
            for conf in confidence
        ], dtype=np.float32)
        graph_gamma = float(gamma_by_drug.mean()) if gamma_by_drug.size else 0.0
        final_graph = (1.0 - graph_gamma) * eye + graph_gamma * base_graph
        for d, d_name in enumerate(drug_names):
            for tissue in tissue_names:
                rows.append({
                    "fold": fold,
                    "drug": d_name,
                    "category": tissue,
                    "gamma_eff": float(gamma_by_drug[d]),
                    "confidence_mode": mode,
                    "confidence_value": float(confidence[d]),
                })
        return final_graph.astype(np.float32), pd.DataFrame(rows)

    raise ValueError(f"Unknown spg_confidence_mode: {mode}")
