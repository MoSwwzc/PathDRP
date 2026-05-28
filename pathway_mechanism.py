from __future__ import annotations

import os
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import config
from phenotype_graph import load_gmt


def _load_gene_sets(gmt_paths, min_overlap=3):
    gene_sets = {}
    for gmt_path in str(gmt_paths).split(","):
        gmt_path = gmt_path.strip()
        if not gmt_path:
            continue
        for name, genes in load_gmt(gmt_path, min_overlap=min_overlap).items():
            key = name
            if key in gene_sets:
                key = f"{Path(gmt_path).stem}:{name}"
            gene_sets[key] = genes
    if not gene_sets:
        raise ValueError(f"No gene sets loaded from {gmt_paths}")
    return gene_sets


def _source_drug_labels(gex_features_df, drug, measurement, threshold_gdsc):
    drugs_to_keep = [item.lower() for item in drug]
    gdsc1_response = pd.read_csv(config.gdsc_target_file1, header=0)
    gdsc2_response = pd.read_csv(config.gdsc_target_file2, header=0)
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
        values=measurement, index="COSMIC_ID", columns="DRUG_NAME")

    ccle_sample_info = pd.read_csv(config.ccle_sample_file, index_col=1)
    ccle_sample_info = ccle_sample_info.loc[ccle_sample_info.index.dropna()]
    ccle_sample_info.index = ccle_sample_info.index.astype("int")
    gdsc_sample_info = pd.read_csv(config.gdsc_sample_file, header=0, index_col=1)
    gdsc_sample_info = gdsc_sample_info.loc[gdsc_sample_info.index.dropna()]
    gdsc_sample_info.index = gdsc_sample_info.index.astype("int")
    gdsc_sample_mapping = gdsc_sample_info.merge(
        ccle_sample_info, left_index=True, right_index=True, how="inner")[["ModelID"]]
    target_df.index = target_df.index.map(gdsc_sample_mapping.to_dict()["ModelID"])
    target_df = target_df.loc[target_df.index.dropna()]
    ccle_target_df = target_df[drugs_to_keep]
    ccle_labeled_samples = gex_features_df.index.intersection(ccle_target_df.index)
    ccle_values = ccle_target_df.loc[ccle_labeled_samples]
    mask_df = ~ccle_values.isnull()
    if threshold_gdsc is None:
        threshold_gdsc = list(ccle_values.mean(axis=0))
    labels = ccle_values.copy()
    for i in range(len(labels)):
        for j in range(len(drugs_to_keep)):
            if np.isnan(labels.iloc[i, j]):
                labels.iloc[i, j] = 0
            else:
                labels.iloc[i, j] = (labels.iloc[i, j] < threshold_gdsc).astype(int)
    labels.columns = drug
    mask_df.columns = drug
    return ccle_labeled_samples, labels.astype(np.float32), mask_df.astype(bool)


def _pathway_matrix(gene_cols, gene_sets, min_overlap):
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_cols)}
    pathway_names = []
    matrix_cols = []
    overlap_counts = []
    for pathway, genes in gene_sets.items():
        overlap = [gene_to_idx[gene] for gene in genes if gene in gene_to_idx]
        if len(overlap) < min_overlap:
            continue
        col = np.zeros(len(gene_cols), dtype=np.float32)
        col[overlap] = 1.0 / float(len(overlap))
        pathway_names.append(pathway)
        matrix_cols.append(col)
        overlap_counts.append(len(overlap))
    if not matrix_cols:
        raise ValueError("No pathway gene sets overlap the expression feature columns.")
    return pathway_names, np.stack(matrix_cols, axis=1).astype(np.float32), overlap_counts


def _compute_pathway_scores(expr_values, gene_mean, gene_std, pathway_mat):
    z = (expr_values.astype(np.float32) - gene_mean) / gene_std
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return z @ pathway_mat


def _safe_auc_signed(y, score):
    if len(y) == 0 or np.unique(y).size < 2:
        return 0.0, np.nan
    auc_value = float(roc_auc_score(y, score))
    return auc_value - 0.5, auc_value


def _point_biserial(y, score):
    if len(y) == 0 or np.unique(y).size < 2:
        return 0.0
    y = y.astype(np.float32)
    score = score.astype(np.float32)
    y_std = y.std()
    s_std = score.std()
    if y_std < 1e-8 or s_std < 1e-8:
        return 0.0
    return float(np.corrcoef(y, score)[0, 1])


def build_pathway_mechanism_bank(
    gex_features_df,
    drug,
    measurement,
    threshold_gdsc,
    gmt_path,
    top_k=10,
    signature_method="mean_diff",
    min_overlap=3,
):
    gene_cols = [col for col in gex_features_df.columns if col != "Tissue"]
    source_df = gex_features_df.loc[~gex_features_df.index.astype(str).str.startswith("TCGA"), gene_cols]
    gene_mean = source_df.mean(axis=0).values.astype(np.float32)
    gene_std = source_df.std(axis=0).replace(0.0, 1.0).values.astype(np.float32)
    gene_std = np.where(gene_std < 1e-8, 1.0, gene_std).astype(np.float32)

    gene_sets = _load_gene_sets(gmt_path, min_overlap=min_overlap)
    pathway_names, pathway_mat, overlap_counts = _pathway_matrix(gene_cols, gene_sets, min_overlap)
    source_samples, labels_df, mask_df = _source_drug_labels(
        gex_features_df, drug, measurement, threshold_gdsc)
    source_expr = gex_features_df.loc[source_samples, gene_cols].values.astype(np.float32)
    source_scores = _compute_pathway_scores(source_expr, gene_mean, gene_std, pathway_mat)

    n_drugs = len(drug)
    n_pathways = len(pathway_names)
    signatures = np.zeros((n_drugs, n_pathways), dtype=np.float32)
    assoc_auc = np.full((n_drugs, n_pathways), np.nan, dtype=np.float32)
    rows = []
    top_rows = []
    topk_indices = np.zeros((n_drugs, min(top_k, n_pathways)), dtype=np.int64)
    topk_signatures = np.zeros_like(topk_indices, dtype=np.float32)

    for drug_idx, drug_name in enumerate(drug):
        observed = mask_df[drug_name].values.astype(bool)
        y = labels_df.loc[observed, drug_name].values.astype(np.float32)
        scores_d = source_scores[observed]
        pos = y == 1.0
        neg = y == 0.0
        if pos.sum() == 0 or neg.sum() == 0:
            effect = np.zeros(n_pathways, dtype=np.float32)
        elif signature_method == "mean_diff":
            effect = scores_d[pos].mean(axis=0) - scores_d[neg].mean(axis=0)
        elif signature_method == "auroc":
            effect = np.zeros(n_pathways, dtype=np.float32)
            for p_idx in range(n_pathways):
                signed, auc_value = _safe_auc_signed(y, scores_d[:, p_idx])
                effect[p_idx] = signed
                assoc_auc[drug_idx, p_idx] = np.nan if np.isnan(auc_value) else auc_value
        elif signature_method == "point_biserial":
            effect = np.array([
                _point_biserial(y, scores_d[:, p_idx])
                for p_idx in range(n_pathways)
            ], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported pathway_signature_method: {signature_method}")
        signatures[drug_idx] = np.nan_to_num(effect, nan=0.0, posinf=0.0, neginf=0.0)
        if signature_method != "auroc":
            for p_idx in range(n_pathways):
                _, auc_value = _safe_auc_signed(y, scores_d[:, p_idx])
                assoc_auc[drug_idx, p_idx] = np.nan if np.isnan(auc_value) else auc_value

        order = np.argsort(np.abs(signatures[drug_idx]))[::-1][:topk_indices.shape[1]]
        topk_indices[drug_idx, :len(order)] = order
        topk_signatures[drug_idx, :len(order)] = signatures[drug_idx, order]
        selected = set(int(idx) for idx in order)
        ranks = {int(idx): rank + 1 for rank, idx in enumerate(order)}
        for p_idx, pathway in enumerate(pathway_names):
            row = {
                "drug": drug_name,
                "pathway": pathway,
                "signature": float(signatures[drug_idx, p_idx]),
                "abs_signature": float(abs(signatures[drug_idx, p_idx])),
                "source_auc": float(assoc_auc[drug_idx, p_idx]) if not np.isnan(assoc_auc[drug_idx, p_idx]) else np.nan,
                "selected": p_idx in selected,
                "rank": ranks.get(p_idx, 0),
                "n_pos": int(pos.sum()),
                "n_neg": int(neg.sum()),
                "method": signature_method,
            }
            rows.append(row)
            if p_idx in selected:
                top_rows.append(row)

    return {
        "gene_mean": torch.tensor(gene_mean, dtype=torch.float32),
        "gene_std": torch.tensor(gene_std, dtype=torch.float32),
        "pathway_mat": torch.tensor(pathway_mat, dtype=torch.float32),
        "topk_indices": torch.tensor(topk_indices, dtype=torch.long),
        "topk_signatures": torch.tensor(topk_signatures, dtype=torch.float32),
        "pathway_names": pathway_names,
        "overlap_counts": overlap_counts,
        "signature_df": pd.DataFrame(rows),
        "top_pathways_df": pd.DataFrame(top_rows),
        "n_source_samples": int(len(source_samples)),
        "n_pathways": int(n_pathways),
    }


def _primary_rna(inputs):
    if isinstance(inputs, dict):
        entry = inputs.get("rna")
        if isinstance(entry, dict):
            return entry.get("data")
        return entry
    return inputs


class PathwayMechanismExpert(nn.Module):
    def __init__(
        self,
        bank,
        drug_num,
        beta=0.05,
        mode="linear",
        hidden_dim=16,
        dropout=0.1,
    ):
        super().__init__()
        self.mode = mode
        self.beta = float(beta)
        self.drug_num = int(drug_num)
        self.register_buffer("gene_mean", bank["gene_mean"].float())
        self.register_buffer("gene_std", bank["gene_std"].float())
        self.register_buffer("pathway_mat", bank["pathway_mat"].float())
        self.register_buffer("topk_indices", bank["topk_indices"].long())
        self.register_buffer("topk_signatures", bank["topk_signatures"].float())
        top_k = self.topk_indices.shape[1]
        if mode == "linear":
            self.weight = nn.Parameter(self.topk_signatures.clone())
            self.bias = nn.Parameter(torch.zeros(drug_num, dtype=torch.float32))
        elif mode == "mlp":
            self.mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(top_k, hidden_dim),
                    nn.SELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(drug_num)
            ])
        elif mode == "cosine_signature":
            pass
        else:
            raise ValueError(f"Unsupported pathway_residual_mode: {mode}")

    def pathway_scores(self, inputs):
        x = _primary_rna(inputs)
        if x is None:
            raise ValueError("RNA expression is required for pathway mechanism residual.")
        z = (x - self.gene_mean.to(x.device)) / self.gene_std.to(x.device)
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z @ self.pathway_mat.to(x.device)

    def topk_scores(self, inputs):
        scores = self.pathway_scores(inputs)
        idx = self.topk_indices.to(scores.device)
        expanded = idx.unsqueeze(0).expand(scores.shape[0], -1, -1)
        return torch.gather(scores.unsqueeze(1).expand(-1, self.drug_num, -1), 2, expanded)

    def forward(self, inputs, scaled=True):
        top_scores = self.topk_scores(inputs)
        if self.mode == "linear":
            logits = (top_scores * self.weight.to(top_scores.device).unsqueeze(0)).sum(dim=-1)
            logits = logits + self.bias.to(top_scores.device).unsqueeze(0)
        elif self.mode == "mlp":
            logits = torch.cat([
                mlp(top_scores[:, drug_idx, :]).reshape(-1, 1)
                for drug_idx, mlp in enumerate(self.mlps)
            ], dim=1)
        else:
            sig = self.topk_signatures.to(top_scores.device).unsqueeze(0)
            logits = F.cosine_similarity(top_scores, sig.expand_as(top_scores), dim=-1)
        return logits * self.beta if scaled else logits

    def l1_penalty(self):
        if self.mode == "linear":
            return self.weight.abs().mean()
        if self.mode == "mlp":
            terms = [param.abs().mean() for mlp in self.mlps for param in mlp.parameters()]
            return torch.stack(terms).mean() if terms else self.pathway_mat.sum() * 0.0
        return self.pathway_mat.sum() * 0.0


def append_pathway_residual_contribution(model, loader, drug, device, params_str, fold, domain):
    expert = None
    if hasattr(model, "pathway_expert"):
        expert = model.pathway_expert
    elif hasattr(model, "classifier") and hasattr(model.classifier, "pathway_expert"):
        expert = model.classifier.pathway_expert
    elif hasattr(model, "decoder") and hasattr(model.decoder, "pathway_expert"):
        expert = model.decoder.pathway_expert
    if expert is None:
        return
    expert.eval()
    values = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0]
            if isinstance(x, dict):
                moved = {}
                for modality, entry in x.items():
                    if isinstance(entry, dict):
                        moved[modality] = {
                            "data": None if entry.get("data") is None else entry["data"].to(device),
                            "mask": None if entry.get("mask") is None else entry["mask"].to(device),
                        }
                    else:
                        moved[modality] = entry.to(device) if torch.is_tensor(entry) else entry
                x = moved
            else:
                x = x.to(device)
            values.append(expert(x, scaled=True).detach().cpu())
    if not values:
        return
    residual = torch.cat(values, dim=0).numpy()
    rows = []
    for idx, drug_name in enumerate(drug):
        rows.append({
            "fold": fold,
            "domain": domain,
            "drug": drug_name,
            "mean_residual": float(np.mean(residual[:, idx])),
            "mean_abs_residual": float(np.mean(np.abs(residual[:, idx]))),
            "std_residual": float(np.std(residual[:, idx])),
        })
    path = os.path.join("results", f"{params_str}_pathway_residual_contribution.csv")
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
