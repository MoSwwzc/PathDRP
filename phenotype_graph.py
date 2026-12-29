from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_DESCRIPTION_HINTS = {
    "adrenal gland": "adrenal gland endocrine adrenal cortical tumor hormone steroid metabolism",
    "bladder": "bladder urothelial carcinoma urinary tract epithelial tumor FGFR DNA damage",
    "bone": "bone sarcoma osteosarcoma mesenchymal tumor extracellular matrix",
    "brain": "brain central nervous system glioma neural tumor blood brain barrier",
    "breast": "breast carcinoma mammary epithelial tumor estrogen receptor HER2 DNA repair",
    "colon": "colon colorectal carcinoma gastrointestinal epithelial tumor WNT APC KRAS MSI",
    "esophagus/stomach": "esophagus stomach gastroesophageal carcinoma gastrointestinal epithelial tumor squamous adenocarcinoma",
    "eye": "eye ocular melanoma retinoblastoma neural crest pigmentation",
    "fibroblast": "fibroblast stromal mesenchymal connective tissue extracellular matrix",
    "gallbladder": "gallbladder biliary tract carcinoma gastrointestinal epithelial tumor",
    "hair": "hair follicle skin adnexal epithelial keratinocyte",
    "head and neck": "head and neck squamous cell carcinoma aerodigestive epithelial tumor HPV",
    "kidney": "kidney renal cell carcinoma clear cell hypoxia VHL angiogenesis",
    "leukemia": "leukemia hematologic blood myeloid lymphoid malignancy",
    "liver": "liver hepatocellular carcinoma hepatic metabolism bile inflammation",
    "lung": "lung carcinoma non small cell lung cancer adenocarcinoma squamous EGFR KRAS ALK",
    "lymphoid": "lymphoid lymphoma B cell T cell hematologic immune malignancy",
    "muscle": "muscle myogenic sarcoma mesenchymal contractile tissue",
    "myeloid": "myeloid leukemia hematologic bone marrow AML differentiation",
    "nervous system": "nervous system neural crest neuroblastoma peripheral nerve tumor",
    "other": "other cancer miscellaneous tumor",
    "ovarian": "ovarian carcinoma gynecologic epithelial tumor homologous recombination DNA repair BRCA",
    "pancreas": "pancreatic carcinoma gastrointestinal epithelial tumor KRAS stroma metabolism",
    "prostate": "prostate adenocarcinoma androgen receptor glandular epithelial tumor",
    "sarcoma": "sarcoma mesenchymal soft tissue bone extracellular matrix",
    "skin": "skin melanoma squamous basal epithelial tumor MAPK BRAF UV",
    "soft tissue": "soft tissue sarcoma mesenchymal connective extracellular matrix",
    "stomach": "stomach gastric carcinoma gastrointestinal epithelial tumor HER2 MSI",
    "testis": "testicular germ cell tumor reproductive germline pluripotency",
    "thymoma": "thymoma thymic epithelial tumor immune T cell",
    "thyroid": "thyroid carcinoma endocrine epithelial tumor MAPK BRAF RET",
    "uterine": "uterine endometrial gynecologic epithelial tumor hormone MSI PI3K",
    "vagina": "vaginal gynecologic squamous epithelial tumor HPV",
}


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def _cosine_nonnegative(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    sim = cosine_similarity(x)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def _postprocess_graph(
    sim: np.ndarray, top_k: int = 5, threshold: float = 0.0
) -> np.ndarray:
    sim = np.nan_to_num(sim.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = sim.shape[0]
    out = np.zeros_like(sim, dtype=np.float32)
    for i in range(n):
        row = sim[i].copy()
        row[row < threshold] = 0.0
        row[i] = max(row[i], 1.0)
        if top_k > 0 and top_k < n:
            keep = np.argsort(row)[-(top_k + 1) :]
            sparse = np.zeros_like(row)
            sparse[keep] = row[keep]
            row = sparse
            row[i] = max(row[i], 1.0)
        denom = row.sum()
        if denom <= 0:
            row[i] = 1.0
            denom = 1.0
        out[i] = row / denom
    return out


def load_gmt(gmt_path: str | Path, min_overlap: int = 3) -> dict[str, list[str]]:
    gene_sets = {}
    with open(gmt_path, "r") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = [gene.strip() for gene in parts[2:] if gene.strip()]
            if len(genes) >= min_overlap:
                gene_sets[name] = genes
    return gene_sets


def pathway_activity_matrix(
    gex_features_df: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    min_overlap: int = 3,
) -> pd.DataFrame:
    gene_cols = [col for col in gex_features_df.columns if col != "Tissue"]
    gene_set = set(gene_cols)
    scores = {}
    expr = gex_features_df[gene_cols]
    for pathway, genes in gene_sets.items():
        overlap = [gene for gene in genes if gene in gene_set]
        if len(overlap) < min_overlap:
            continue
        scores[pathway] = expr[overlap].mean(axis=1)
    if not scores:
        raise ValueError("No pathway gene sets overlap the expression feature columns.")
    return pd.DataFrame(scores, index=gex_features_df.index)


def build_pathway_similarity(
    gex_features_df: pd.DataFrame,
    tissue_map: dict[str, int],
    gmt_path: str | Path,
    domain: str = "target",
    min_overlap: int = 3,
) -> np.ndarray:
    domain = str(domain).lower()
    if domain == "target":
        use_df = gex_features_df.loc[
            gex_features_df.index.astype(str).str.startswith("TCGA")
        ]
    elif domain == "source":
        use_df = gex_features_df.loc[
            ~gex_features_df.index.astype(str).str.startswith("TCGA")
        ]
    elif domain == "all":
        use_df = gex_features_df
    else:
        raise ValueError(f"Unknown pathway phenotype domain: {domain}")

    gene_sets = load_gmt(gmt_path, min_overlap=min_overlap)
    pathway_scores = pathway_activity_matrix(use_df, gene_sets, min_overlap=min_overlap)
    tissue_names = [
        name for name, _ in sorted(tissue_map.items(), key=lambda item: item[1])
    ]
    centroids = []
    all_scores = pathway_scores.mean(axis=0).values.astype(np.float32)
    for tissue in tissue_names:
        mask = use_df["Tissue"].astype(str) == str(tissue)
        if mask.sum() == 0:
            centroids.append(all_scores)
        else:
            centroids.append(
                pathway_scores.loc[mask].mean(axis=0).values.astype(np.float32)
            )
    return _cosine_nonnegative(np.vstack(centroids))


def build_semantic_similarity(tissue_map: dict[str, int]) -> np.ndarray:
    tissue_names = [
        name for name, _ in sorted(tissue_map.items(), key=lambda item: item[1])
    ]
    descriptions = []
    for tissue in tissue_names:
        key = _normalize_name(tissue)
        hint = DEFAULT_DESCRIPTION_HINTS.get(key, "")
        descriptions.append(
            f"The phenotype is {tissue}. "
            f"It is a cancer or tissue category in oncology. {hint}"
        )
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)
    emb = vectorizer.fit_transform(descriptions)
    sim = cosine_similarity(emb)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def build_phenotype_graph(
    gex_features_df: pd.DataFrame,
    tissue_map: dict[str, int],
    graph_source: str,
    gmt_path: str | Path,
    pathway_domain: str = "target",
    pathway_weight: float = 0.5,
    semantic_weight: float = 0.5,
    top_k: int = 5,
    threshold: float = 0.0,
    min_overlap: int = 3,
) -> tuple[np.ndarray, pd.DataFrame]:
    graph_source = str(graph_source).lower()
    n = len(tissue_map)
    pathway_sim = None
    semantic_sim = None
    if graph_source in {"pathway", "fusion"}:
        pathway_sim = build_pathway_similarity(
            gex_features_df=gex_features_df,
            tissue_map=tissue_map,
            gmt_path=gmt_path,
            domain=pathway_domain,
            min_overlap=min_overlap,
        )
    if graph_source in {"semantic", "fusion"}:
        semantic_sim = build_semantic_similarity(tissue_map)
    if graph_source == "identity":
        sim = np.eye(n, dtype=np.float32)
    elif graph_source == "pathway":
        sim = pathway_sim
    elif graph_source == "semantic":
        sim = semantic_sim
    elif graph_source == "fusion":
        denom = max(pathway_weight + semantic_weight, 1e-8)
        sim = (pathway_weight * pathway_sim + semantic_weight * semantic_sim) / denom
    else:
        raise ValueError(f"Unknown phenotype graph source: {graph_source}")

    graph = _postprocess_graph(sim, top_k=top_k, threshold=threshold)
    tissue_names = [
        name for name, _ in sorted(tissue_map.items(), key=lambda item: item[1])
    ]
    graph_df = pd.DataFrame(graph, index=tissue_names, columns=tissue_names)
    return graph.astype(np.float32), graph_df
