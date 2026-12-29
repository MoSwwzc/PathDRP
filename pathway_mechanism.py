from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    return (
        pathway_names,
        np.stack(matrix_cols, axis=1).astype(np.float32),
        overlap_counts,
    )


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
            self.mlps = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(top_k, hidden_dim),
                        nn.SELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, 1),
                    )
                    for _ in range(drug_num)
                ]
            )
        elif mode == "cosine_signature":
            pass
        else:
            raise ValueError(f"Unsupported pathway_residual_mode: {mode}")

    def pathway_scores(self, inputs):
        x = _primary_rna(inputs)
        if x is None:
            raise ValueError(
                "RNA expression is required for pathway mechanism residual."
            )
        z = (x - self.gene_mean.to(x.device)) / self.gene_std.to(x.device)
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z @ self.pathway_mat.to(x.device)

    def topk_scores(self, inputs):
        scores = self.pathway_scores(inputs)
        idx = self.topk_indices.to(scores.device)
        expanded = idx.unsqueeze(0).expand(scores.shape[0], -1, -1)
        return torch.gather(
            scores.unsqueeze(1).expand(-1, self.drug_num, -1), 2, expanded
        )

    def forward(self, inputs, scaled=True):
        top_scores = self.topk_scores(inputs)
        if self.mode == "linear":
            logits = (top_scores * self.weight.to(top_scores.device).unsqueeze(0)).sum(
                dim=-1
            )
            logits = logits + self.bias.to(top_scores.device).unsqueeze(0)
        elif self.mode == "mlp":
            logits = torch.cat(
                [
                    mlp(top_scores[:, drug_idx, :]).reshape(-1, 1)
                    for drug_idx, mlp in enumerate(self.mlps)
                ],
                dim=1,
            )
        else:
            sig = self.topk_signatures.to(top_scores.device).unsqueeze(0)
            logits = F.cosine_similarity(top_scores, sig.expand_as(top_scores), dim=-1)
        return logits * self.beta if scaled else logits

    def l1_penalty(self):
        if self.mode == "linear":
            return self.weight.abs().mean()
        if self.mode == "mlp":
            terms = [
                param.abs().mean() for mlp in self.mlps for param in mlp.parameters()
            ]
            return torch.stack(terms).mean() if terms else self.pathway_mat.sum() * 0.0
        return self.pathway_mat.sum() * 0.0
