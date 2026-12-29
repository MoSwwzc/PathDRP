"""PathDRP model fitting and prediction utilities."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as fn
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import (
    auc as sk_auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import AdversarialNetwork, EncoderDecoder, FeatMLP, GraphMLP
from pathway_mechanism import _load_gene_sets, _pathway_matrix
from phenotype_graph import build_phenotype_graph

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
SEEDS = [4101, 4102, 4103, 4104, 4105]
FOLDS = 5
SPLIT_SEED = 2024
CR_POS = {"Complete Response"}
CR_PR_POS = {"Complete Response", "Partial Response"}

DEFAULT_HP = {
    "lam_pw": 2.0,
    "lam_rank": 0.5,
    "cont_rank_margin": 0.25,
    "eb_kappa": 10.0,
    "sphere_tau": 0.15,
    "ema_decay": 0.99,
    "lr": 1e-4,
    "epochs": [100, 400, 300],
}

_GUARD_INSTALLED = False
_GUARD_ACTIVE = False
_BLOCKED_NAMES = {"TCGA_labels.csv"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if not _GUARD_ACTIVE:
        return
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        name = Path(os.fsdecode(args[0])).name
        if (
            name in _BLOCKED_NAMES
            or Path(os.fsdecode(args[0])).resolve().name in _BLOCKED_NAMES
        ):
            raise RuntimeError(
                f"Patient-isolation guard blocked file access during tuning/training: {name}"
            )


def install_label_guard(extra_blocked: list[str] | None = None) -> None:
    global _GUARD_INSTALLED, _GUARD_ACTIVE
    if extra_blocked:
        _BLOCKED_NAMES.update(extra_blocked)
    if not _GUARD_INSTALLED:
        sys.addaudithook(_audit_hook)
        _GUARD_INSTALLED = True
    _GUARD_ACTIVE = True


def resolve_paths(
    data_dir: str | Path | None = None, gmt_path: str | Path | None = None
) -> tuple[Path, Path]:
    d = Path(
        data_dir or os.getenv("PATHDRP_DATA", "") or (REPO_ROOT / "data")
    ).resolve()
    g_env = gmt_path or os.getenv("PATHDRP_GMT", "")
    if g_env:
        g = Path(g_env).resolve()
    else:
        cand = [
            d / "h.all.v2026.1.Hs.symbols.gmt",
            REPO_ROOT / "data/h.all.v2026.1.Hs.symbols.gmt",
        ]
        g = next((p for p in cand if p.exists()), cand[0])
    return d, g


class ConnectNetwork(nn.Module):
    def __init__(
        self, encoder: nn.Module, decoder: nn.Module, noise_flag: bool = False
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.noise_flag = noise_flag

    def forward(
        self, inputs: torch.Tensor, node_x: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder(self.encoder(inputs), node_x, adj)


class DenseGAT(GraphMLP):
    """Exact two-head GATConv forward pass over a shared 9-drug dense adjacency matrix."""

    def forward(
        self, x: torch.Tensor, nodes: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        n = len(nodes)
        h = torch.cat(
            [x[:, None, :].expand(-1, n, -1), nodes.expand(len(x), -1, -1)], dim=-1
        )
        for layer in self.convseq.children():
            if not hasattr(layer, "att_src"):
                h = layer(h)
                continue
            z = layer.lin(h).reshape(len(x), n, layer.heads, -1)
            src = (z * layer.att_src).sum(-1).transpose(1, 2)
            dst = (z * layer.att_dst).sum(-1).transpose(1, 2)
            score = fn.leaky_relu(
                dst.unsqueeze(-1) + src.unsqueeze(-2), layer.negative_slope
            )
            w = score.masked_fill(~adj.T, -torch.inf).softmax(-1)
            h = (w @ z.transpose(1, 2)).mean(1) + layer.bias
        return self.output_layer(h).squeeze(-1)


class PureECFP256BilinearHead(nn.Module):
    """Pure 256-bit Morgan ECFP4 cell-drug bilinear+MLP predictor (ZERO 64-bit RDK, ZERO GAT)."""

    def __init__(
        self,
        fp_dim: int = 256,
        latent_dim: int = 64,
        proj_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.d_enc = nn.Sequential(
            nn.Linear(fp_dim, proj_dim),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.SELU(),
        )
        self.z_enc = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.SELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(proj_dim * 3, 64),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self, z: torch.Tensor, nodes: torch.Tensor, adj: torch.Tensor | None = None
    ) -> torch.Tensor:
        hz = self.z_enc(z)[:, None, :].expand(-1, nodes.shape[0], -1)
        hd = self.d_enc(nodes)[None, :, :].expand(len(z), -1, -1)
        return self.head(torch.cat([hz, hd, hz * hd], dim=-1)).squeeze(-1)


def find_smiles_csv(data_dir: Path) -> Path:
    for p in [
        data_dir / "raw_dat/GDSC/drug_smiles.csv",
        REPO_ROOT / "data/raw_dat/GDSC/drug_smiles.csv",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"drug_smiles.csv not found in {data_dir} or {REPO_ROOT / 'data'}"
    )


def drug_graph_rdk64(
    y_train: pd.DataFrame, smiles_csv: Path
) -> tuple[torch.Tensor, torch.Tensor]:
    positive = y_train.fillna(0).to_numpy()
    count = positive.T @ positive
    adj = count / count.sum(0).clip(min=1) >= 0.1
    np.fill_diagonal(adj, True)
    adj_t = (~torch.tensor(adj)).fill_diagonal_(True)
    smiles = pd.read_csv(smiles_csv, index_col=0).Isosmiles
    smiles.index = smiles.index.str.lower()
    nodes = np.stack(
        [
            np.asarray(
                Chem.RDKFingerprint(Chem.MolFromSmiles(smiles[d.lower()]), fpSize=64)
            )
            for d in DRUGS
        ]
    )
    return torch.tensor(nodes, dtype=torch.float32), adj_t


def morgan_fp_256(smiles_csv: Path, device: torch.device) -> torch.Tensor:
    smiles = pd.read_csv(smiles_csv, index_col=0).Isosmiles
    smiles.index = smiles.index.str.lower()
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
        fps = [
            gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[d.lower()])).astype(
                np.float32
            )
            for d in DRUGS
        ]
    except Exception:
        fps = [
            np.asarray(
                AllChem.GetMorganFingerprintAsBitVect(
                    Chem.MolFromSmiles(smiles[d.lower()]), 2, nBits=256
                ),
                dtype=np.float32,
            )
            for d in DRUGS
        ]
    mat = np.stack(fps)
    assert len({tuple(r.tolist()) for r in mat}) == 9, (
        "Expected 9/9 unique Morgan ECFP4 fingerprints"
    )
    return torch.tensor(mat, dtype=torch.float32, device=device)


def pw_scores_row_std(x: torch.Tensor, pmat_t: torch.Tensor) -> torch.Tensor:
    xm = x.mean(dim=1, keepdim=True)
    xs = x.std(dim=1, keepdim=True).clamp_min(1e-5)
    return ((x - xm) / xs) @ pmat_t


def cont_ranking_loss(
    logit: torch.Tensor, sens_z: torch.Tensor, mask: torch.Tensor, margin: float = 0.25
) -> torch.Tensor:
    diff = sens_z[:, None, :] - sens_z[None, :, :]
    valid = mask[:, None, :] & mask[None, :, :] & (diff > margin)
    w = diff.clamp(min=0.0, max=3.0) * valid
    loss = (fn.softplus(logit[None, :, :] - logit[:, None, :]) * w).sum((0, 1))
    denom = w.sum((0, 1)).clamp_min(1e-6)
    active = (w.sum((0, 1)) > 0).float().sum().clamp_min(1.0)
    return (loss / denom).sum() / active


def binary_ranking_loss(
    logit: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    pairs = ((labels == 1) & mask)[:, None, :] & ((labels == 0) & mask)[None, :, :]
    n = pairs.sum((0, 1))
    loss = (fn.softplus(logit[None, :, :] - logit[:, None, :]) * pairs).sum((0, 1))
    return (loss / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)


def prototypes(
    encoder: nn.Module, x: torch.Tensor, types: torch.Tensor, n_tissues: int
) -> tuple[torch.Tensor, torch.Tensor]:
    hot = fn.one_hot(types, n_tissues).float().T
    with torch.no_grad():
        z = encoder(x).detach()
    return fn.normalize(hot, p=1, dim=1) @ z, hot.sum(1) > 0


def adaptive_pcra_prototypes(
    ps: torch.Tensor,
    available: torch.Tensor,
    s_counts: torch.Tensor,
    g_mat: torch.Tensor,
    kappa: float = 10.0,
    use_graph: bool = True,
    abundant_thresh: float | None = None,
) -> torch.Tensor:
    eye = torch.eye(len(s_counts), device=ps.device)
    w_exact = eye * available.float()[None, :]
    if not use_graph or kappa <= 0:
        return fn.normalize(w_exact, p=1, dim=1) @ ps
    alpha = s_counts / (s_counts + kappa)
    if abundant_thresh is not None:
        alpha = torch.where(s_counts >= abundant_thresh, torch.ones_like(alpha), alpha)
    alpha = alpha.unsqueeze(1)
    wg = g_mat * available.float()[None, :]
    wg = torch.where(wg.sum(1, keepdim=True) > 0, wg, available.float()[None, :])
    wg = fn.normalize(wg, p=1, dim=1)
    return fn.normalize(alpha * w_exact + (1.0 - alpha) * wg, p=1, dim=1) @ ps


def predictive_r2_and_pearson_r2(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float]:
    sse = ((y_true - y_pred) ** 2).sum(axis=0)
    sst = ((y_true - y_true.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2_pred = float(np.mean(1.0 - sse / np.maximum(sst, 1e-12)))
    corrs = [
        np.corrcoef(y_true[:, j], y_pred[:, j])[0, 1] ** 2
        for j in range(y_true.shape[1])
        if np.std(y_pred[:, j]) > 1e-8
    ]
    return r2_pred, (float(np.mean(corrs)) if corrs else 0.0)


def trapezoidal_aupr(y: np.ndarray, score: np.ndarray) -> float:
    """Exact trapezoidal area under the precision-recall curve."""
    precision, recall, _ = precision_recall_curve(y, score)
    return float(sk_auc(recall, precision))


def load_gdsc_labels_and_ic50(
    data_dir: Path, line_ids: pd.Index
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gdir = data_dir / "raw_dat/GDSC"
    ccle_file = data_dir / "raw_dat/CCLE/sample_info.csv"
    gd_file = gdir / "gdsc_cell_line_annotation.csv"
    low_to_d = {d.lower(): d for d in DRUGS}

    g1 = pd.read_csv(
        gdir / "GDSC1_fitted_dose_response_25Feb20.csv",
        usecols=["COSMIC_ID", "DRUG_NAME", "Z_SCORE", "LN_IC50"],
    )
    g2 = pd.read_csv(
        gdir / "GDSC2_fitted_dose_response_25Feb20.csv",
        usecols=["COSMIC_ID", "DRUG_NAME", "Z_SCORE", "LN_IC50"],
    )
    g1["drug"] = g1.DRUG_NAME.str.lower().map(low_to_d)
    g2["drug"] = g2.DRUG_NAME.str.lower().map(low_to_d)
    g1 = (
        g1.dropna(subset=["drug"])
        .groupby(["COSMIC_ID", "drug"])[["Z_SCORE", "LN_IC50"]]
        .mean()
    )
    g2 = (
        g2.dropna(subset=["drug"])
        .groupby(["COSMIC_ID", "drug"])[["Z_SCORE", "LN_IC50"]]
        .mean()
    )
    both = pd.concat([g1.drop(g2.index, errors="ignore"), g2])

    ccle_map = (
        pd.read_csv(ccle_file, usecols=["ModelID", "COSMICID"])
        .dropna()
        .set_index("COSMICID")
    )
    gd_idx = pd.read_csv(gd_file, index_col=1).index.dropna()
    ccle_map = ccle_map.loc[ccle_map.index.isin(gd_idx)]

    z_tab = both["Z_SCORE"].unstack()[DRUGS]
    ic_tab = both["LN_IC50"].unstack()[DRUGS]
    matched = ccle_map.loc[
        ccle_map.index.isin(z_tab.index) & ccle_map.ModelID.isin(line_ids)
    ]
    assert matched.index.is_unique and matched.ModelID.is_unique
    z_df = z_tab.loc[matched.index].set_axis(matched.ModelID).sort_index()
    ic_df = ic_tab.loc[matched.index].set_axis(matched.ModelID).sort_index()
    y_bin = (z_df < 0).astype(float).where(z_df.notna())
    keep = line_ids.intersection(y_bin.index)
    return y_bin.loc[keep], ic_df.loc[keep]


def fit_apply_zscore(
    fit_df: pd.DataFrame, targets: list[pd.DataFrame], gene_cols: list[str]
) -> tuple[pd.Series, pd.Series, list[pd.DataFrame]]:
    """Fit per-gene z-score strictly on `fit_df` and apply to `targets` (preserving `Tissue` if present)."""
    mu = fit_df[gene_cols].mean(axis=0)
    sd = fit_df[gene_cols].std(axis=0, ddof=0).replace(0, 1.0).fillna(1.0)
    out = []
    for df in targets:
        scaled = (df[gene_cols] - mu) / sd
        if "Tissue" in df.columns:
            scaled = scaled.copy()
            scaled["Tissue"] = df["Tissue"].values
        out.append(scaled)
    return mu, sd, out


def make_fold_ctx(ctx_base: dict[str, Any], fold: int) -> dict[str, Any]:
    """Return a fold-specific shallow view where `lines` is fold-train z-scored when `strict_inductive=True`."""
    if not ctx_base.get("strict_inductive", False):
        return ctx_base
    tr, va = ctx_base["folds"][fold]
    tr_ids = ctx_base["y"].index[tr]
    va_ids = ctx_base["y"].index[va]
    gcols = ctx_base["gene_cols"]
    lines_raw = ctx_base["lines_raw"]
    _, _, [tr_sc, va_sc] = fit_apply_zscore(
        lines_raw.loc[tr_ids], [lines_raw.loc[tr_ids], lines_raw.loc[va_ids]], gcols
    )
    c = dict(ctx_base)
    c["lines"] = pd.concat([tr_sc, va_sc])
    return c


def _build_unlabeled_splits(
    lines: pd.DataFrame,
    ad: pd.DataFrame,
    data_dir: Path,
    km: dict[str, int],
    split_seed: int,
    dev: torch.device,
    strict_inductive: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Exact stratified unlabeled splits matching upstream dataload.get_unlabeled_dataloaders ([1143, 374, 8611, 2153])."""
    ccle_info_path = data_dir / "raw_dat/CCLE/sample_info.csv"
    tcga_pheno_path = (
        data_dir / "raw_dat/TCGA/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"
    )
    combined = pd.concat([lines, ad])
    if ccle_info_path.exists() and tcga_pheno_path.exists():
        ccle_info = pd.read_csv(ccle_info_path, index_col=0)
        with gzip.open(tcga_pheno_path, "rt") as f:
            tcga_info = pd.read_csv(f, sep="\t", index_col=0)
        tcga_samples = tcga_info.index.intersection(combined.index)
        ccle_samples = combined.index.difference(tcga_samples)
        tcga_info = tcga_info.loc[tcga_samples]
        ccle_info = ccle_info.loc[ccle_samples.intersection(ccle_info.index)]
        tcga_df = combined.loc[tcga_samples]
        ccle_df = combined.loc[ccle_samples]

        excl = list(ccle_df.index.difference(ccle_info.index))
        rare_dis = ccle_info.OncotreePrimaryDisease.value_counts()[
            ccle_info.OncotreePrimaryDisease.value_counts() < 2
        ].index
        excl.extend(
            ccle_info[ccle_info.OncotreePrimaryDisease.isin(rare_dis)].index.tolist()
        )
        to_split = ccle_df[~ccle_df.index.isin(excl)]
        tr_ccle, va_ccle = train_test_split(
            to_split,
            test_size=0.25,
            stratify=ccle_info.loc[to_split.index].OncotreePrimaryDisease,
            random_state=split_seed,
        )
        tr_ccle_full = pd.concat([tr_ccle, ccle_df.loc[excl]])
        _, va_tcga = train_test_split(
            tcga_df,
            test_size=0.25,
            stratify=tcga_info["_primary_disease"],
            random_state=split_seed,
        )
        dfs = [tr_ccle_full, va_ccle, tcga_df, va_tcga]
    else:
        raise FileNotFoundError(
            "Missing CCLE sample_info or TCGA phenotype metadata for stratification"
        )

    if strict_inductive:
        gcols = [c for c in lines.columns if c != "Tissue"]
        _, _, [tr_sc, va_sc] = fit_apply_zscore(dfs[0], [dfs[0], dfs[1]], gcols)
        dfs = [tr_sc, va_sc, dfs[2], dfs[3]]

    out = []
    for df in dfs:
        x = torch.tensor(
            df.drop(columns="Tissue").values.astype(np.float32), device=dev
        )
        c = torch.tensor(df["Tissue"].map(km).values.astype(np.int64), device=dev)
        out.append((x, c))
    return out


def load_blind_data(
    data_dir: str | Path | None = None,
    gmt_path: str | Path | None = None,
    device: torch.device | None = None,
    split_seed: int = SPLIT_SEED,
    strict_inductive: bool = True,
) -> dict[str, Any]:
    """Load cell lines + non-evaluation TCGA adaptation pool ONLY (evaluation rows filtered before fitting)."""
    install_label_guard()
    d_dir, g_path = resolve_paths(data_dir, gmt_path)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exclude_csv = d_dir / "exclude.csv"
    if not exclude_csv.exists():
        exclude_csv = REPO_ROOT / "data/exclude.csv"
    if not exclude_csv.exists():
        raise FileNotFoundError(
            f"exclude.csv not found in {REPO_ROOT / 'data'} or {d_dir}"
        )
    eval_ids = pd.read_csv(exclude_csv).Patient.sort_values().to_numpy(str)

    raw = pd.read_csv(d_dir / "preprocessed/1000gene_features.csv", index_col=0)
    lines = raw[~raw.index.str.startswith("TCGA")].copy()
    t = raw[raw.index.str.startswith("TCGA")]
    mask = t.index.str[:12].isin(eval_ids)
    ad_raw = t[~mask].copy()
    del raw, t
    if (
        len(lines) != 1517
        or len(ad_raw) != 8611
        or len(set(eval_ids)) != 1186
        or len(eval_ids) != 1186
    ):
        raise ValueError("Unexpected cohort size or duplicate evaluation IDs")
    assert not (set(eval_ids) & set(ad_raw.index.str[:12])), (
        "Evaluation patient leaked into adaptation pool!"
    )
    gene_cols_init = [c for c in lines.columns if c != "Tissue"]
    if strict_inductive:
        # Algebraically cancels any upstream global TCGA z-score using ONLY the 8,611 non-eval aliquots!
        mu_ad, sd_ad, [ad] = fit_apply_zscore(ad_raw, [ad_raw], gene_cols_init)
    else:
        mu_ad, sd_ad, ad = None, None, ad_raw

    t_order_path = REPO_ROOT / "data/tissue_order.json"
    t_order = (
        json.loads(t_order_path.read_text())
        if t_order_path.exists()
        else sorted(set(lines["Tissue"].unique()) | set(ad["Tissue"].unique()))
    )
    km = {name: idx for idx, name in enumerate(t_order)}
    for name in sorted(set(lines["Tissue"].unique()) | set(ad["Tissue"].unique())):
        if name not in km:
            km[name] = len(km)

    ds = _build_unlabeled_splits(
        lines, ad, d_dir, km, split_seed, dev, strict_inductive=strict_inductive
    )
    y_bin, ic50 = load_gdsc_labels_and_ic50(d_dir, lines.index)
    folds = list(KFold(FOLDS, shuffle=True, random_state=split_seed).split(y_bin))
    gene_cols = [c for c in lines.columns if c != "Tissue"]
    pnames, pmat, _ = _pathway_matrix(gene_cols, _load_gene_sets(g_path), 3)
    pmat_t = torch.tensor(pmat, dtype=torch.float32, device=dev)

    if len(gene_cols) != 1306 or len(pnames) != 49 or len(y_bin) != 715:
        raise ValueError("Unexpected panel or labeled source dimensions")
    grp = ad.drop(columns="Tissue").groupby(ad.index.str[:12]).mean()
    tt = ad["Tissue"].groupby(ad.index.str[:12])
    assert tt.nunique().max() == 1
    chosen = grp.sample(n=len(eval_ids), random_state=split_seed).sort_index()
    assert not (set(chosen.index) & set(eval_ids))
    rest_ids = grp.index.difference(chosen.index)
    ad_val_ids = (
        pd.Index(rest_ids)
        .to_series()
        .sample(n=min(1000, len(rest_ids)), random_state=split_seed)
        .sort_index()
        .index
    )

    tx = torch.tensor(chosen.values.astype(np.float32), device=dev)
    ct = torch.tensor(
        tt.first().loc[chosen.index].map(km).values.astype(np.int64), device=dev
    )
    target_batches = list(zip(tx.split(64), ct.split(64)))
    tx_val = torch.tensor(grp.loc[ad_val_ids].values.astype(np.float32), device=dev)
    ct_val = torch.tensor(
        tt.first().loc[ad_val_ids].map(km).values.astype(np.int64), device=dev
    )

    s_counts = torch.zeros(len(km), device=dev)
    for t_name, cnt in lines["Tissue"].value_counts().items():
        if t_name in km:
            s_counts[km[t_name]] = float(cnt)

    return dict(
        data_dir=d_dir,
        gmt_path=g_path,
        smiles_csv=find_smiles_csv(d_dir),
        device=dev,
        strict_inductive=strict_inductive,
        lines_raw=lines,
        mu_ad=mu_ad,
        sd_ad=sd_ad,
        lines=lines,
        ad=ad,
        eval_ids=eval_ids,
        gene_cols=gene_cols,
        km=km,
        ds=ds,
        y=y_bin,
        ic50=ic50,
        folds=folds,
        pnames=pnames,
        pmat_t=pmat_t,
        target_batches=target_batches,
        tx=tx,
        ct=ct,
        tx_val=tx_val,
        ct_val=ct_val,
        ad_val_ids=ad_val_ids,
        s_counts=s_counts,
        g_fusion=torch.tensor(
            build_phenotype_graph(ad, km, "fusion", g_path)[0],
            dtype=torch.float32,
            device=dev,
        ),
        g_pathway=torch.tensor(
            build_phenotype_graph(ad, km, "pathway", g_path)[0],
            dtype=torch.float32,
            device=dev,
        ),
        g_semantic=torch.tensor(
            build_phenotype_graph(ad, km, "semantic", g_path)[0],
            dtype=torch.float32,
            device=dev,
        ),
    )


def load_eval_expression_only(
    data_dir: Path,
    eval_ids: np.ndarray,
    device: torch.device,
    mu_ad: pd.Series | None = None,
    sd_ad: pd.Series | None = None,
) -> torch.Tensor:
    """Called ONLY AFTER training finishes and checkpoints are frozen in eval() mode (zero labels read).
    When `mu_ad`/`sd_ad` are provided (strict inductive mode), applies the frozen scaler fit on
    the 8,611 non-evaluation adaptation aliquots BEFORE patient-level averaging.
    """
    raw = pd.read_csv(data_dir / "preprocessed/1000gene_features.csv", index_col=0)
    t = raw[raw.index.str.startswith("TCGA")]
    mask = t.index.str[:12].isin(eval_ids)
    ev = t.loc[mask].drop(columns="Tissue")
    if mu_ad is not None and sd_ad is not None:
        ev = (ev - mu_ad) / sd_ad
    test = ev.groupby(t.index[mask].str[:12]).mean().loc[eval_ids]
    np.testing.assert_array_equal(test.index.to_numpy(str), eval_ids)
    return torch.tensor(test.values.astype(np.float32), device=device)


def get_or_train_stage1_encoder(
    ctx: dict[str, Any], seed: int, cache_dir: Path, epochs: int = 100
) -> FeatMLP:
    """Seeded Stage-1 shared-private AE pretraining (seeds RNG strictly BEFORE model init)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt = cache_dir / f"pre_{seed}_ep{epochs}.pt"
    dev = ctx["device"]
    in_dim = len(ctx["gene_cols"])
    if ckpt.exists():
        enc = FeatMLP(in_dim, 64, [512, 256, 64], 0.2).to(dev)
        enc.load_state_dict(
            torch.load(ckpt, map_location=dev, weights_only=True)["encoder"],
            strict=True,
        )
        return enc.eval()

    # Seed strictly BEFORE model instantiation to control the initialization stream.
    seed_everything(seed)
    enc = FeatMLP(in_dim, 64, [512, 256, 64], 0.2)
    dec = FeatMLP(128, in_dim, [128, 256, 512], 0.2)
    nets = nn.ModuleList(
        [
            EncoderDecoder(
                enc, dec, in_dim, 64, [512, 256, 64], norm_flag=True, noise_flag=True
            )
            for _ in (0, 1)
        ]
    ).to(dev)
    use_cuda = dev.type == "cuda"
    opt = torch.optim.AdamW(
        nets.parameters(), lr=1e-4, fused=use_cuda, capturable=use_cuda
    )
    xs_b, vs_b, xt_b, vt_b = [p[0].split(128) for p in ctx["ds"]]

    def _epoch() -> torch.Tensor:
        nets.train()
        opt.zero_grad(set_to_none=False)
        for k, x in enumerate(xt_b):
            val_loss = nets[0].loss_function(*nets[0](xs_b[k % len(xs_b)])) + nets[
                1
            ].loss_function(*nets[1](x))
            val_loss.backward()
            opt.step()
        nets.eval()
        with torch.no_grad():
            return sum(
                nets[i].loss_function(*nets[i](x)) / len(x)
                for i, v in enumerate((vs_b, vt_b))
                for x in v
            )

    best, best_state, best_ep = float("inf"), copy.deepcopy(enc.state_dict()), 1
    g_cg = None
    for ep in range(epochs):
        if not use_cuda or ep == 0:
            val_t = _epoch()
        else:
            if ep == 1:
                g_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_cg):
                    val_t = _epoch()
            g_cg.replay()
        score = float(val_t.item())
        assert np.isfinite(score)
        if score < best:
            best, best_state, best_ep = score, copy.deepcopy(enc.state_dict()), ep + 1
    if g_cg is not None:
        del g_cg
    enc.load_state_dict(best_state, strict=True)
    torch.save(dict(encoder=best_state, epoch=best_ep, loss=best, seed=seed), ckpt)
    return enc.eval()


def eval_gdsc_metrics(
    y_val_df: pd.DataFrame, pred_np: np.ndarray, tissues_va: np.ndarray
) -> tuple[float, float, float]:
    own_l, oth_l, wt_l = [], [], []
    for j, d in enumerate(DRUGS):
        obs = y_val_df[d].notna().values
        yv = y_val_df[d].values[obs]
        own_l.append(roc_auc_score(yv, pred_np[obs, j]))
        oth_l.append(
            np.mean([roc_auc_score(yv, pred_np[obs, k]) for k in range(9) if k != j])
        )
        ts = tissues_va[obs]
        num = den = 0.0
        for t in np.unique(ts):
            m = ts == t
            n1, n0 = (yv[m] == 1).sum(), (yv[m] == 0).sum()
            if n1 > 0 and n0 > 0:
                num += n1 * n0 * roc_auc_score(yv[m], pred_np[obs, j][m])
                den += n1 * n0
        wt_l.append(num / den)
    return (
        float(np.mean(own_l)),
        float(np.mean(wt_l)),
        float(np.mean(own_l) - np.mean(oth_l)),
    )


def train_single_arm(
    ctx: dict[str, Any],
    enc0: FeatMLP,
    seed: int,
    fold: int,
    cfg: dict[str, Any],
    s2_epochs: int = 400,
    s3_epochs: int = 300,
) -> dict[str, Any]:
    """Train one arm (Stage 2 + Stage 3) strictly without evaluation patients. The main protocol uses 100/400/300 epochs."""
    dev = ctx["device"]
    use_cuda = dev.type == "cuda"
    b = seed * 10 + fold
    tr, va = ctx["folds"][fold]
    lab, val = ctx["y"].iloc[tr], ctx["y"].iloc[va]
    ic_tr = ctx["ic50"].iloc[tr]
    mu, sd = ic_tr.mean(axis=0), ic_tr.std(axis=0).replace(0, 1.0)
    sens_tr = -(ic_tr - mu) / sd

    if cfg.get("pure_ecfp256_bilinear", False):
        nodes = morgan_fp_256(ctx["smiles_csv"], dev)
        adj = torch.eye(len(DRUGS), dtype=torch.bool, device=dev)
    else:
        nodes, adj = drug_graph_rdk64(lab, ctx["smiles_csv"])
        nodes, adj = nodes.to(dev), adj.to(dev)
    raw_tr = ctx["lines"].loc[lab.index].drop(columns="Tissue")
    xval = torch.tensor(
        ctx["lines"].loc[val.index].drop(columns="Tissue").values.astype(np.float32),
        device=dev,
    )
    source_batches = list(
        zip(
            *[
                z.split(64)
                for z in [
                    torch.tensor(raw_tr.values.astype(np.float32), device=dev),
                    torch.tensor(lab.fillna(0).values.astype(np.float32), device=dev),
                    torch.tensor(lab.notna().values, dtype=torch.bool, device=dev),
                    torch.tensor(
                        sens_tr.fillna(0).values.astype(np.float32), device=dev
                    ),
                ]
            ]
        )
    )
    sign = torch.tensor(val.values.astype(np.float32), device=dev)
    pairs = ((sign[:, None, :] == 1) & (sign[None, :, :] == 0)).double()
    pairs /= pairs.sum((0, 1))

    with torch.no_grad():
        ps, available = prototypes(enc0, *ctx["ds"][0], len(ctx["km"]))
        pt, _ = prototypes(enc0, *ctx["ds"][2], len(ctx["km"]))
    available = available.to(dev)

    g_mode = cfg.get("graph_mode", "fusion")
    if g_mode == "pathway":
        g_mat = ctx["g_pathway"]
    elif g_mode == "semantic":
        g_mat = ctx["g_semantic"]
    elif g_mode == "random":
        perm = np.random.default_rng(seed * 100 + 7).permutation(len(ctx["km"]))
        g_mat = ctx["g_fusion"][perm][:, perm]
    else:
        g_mat = ctx["g_fusion"]

    positive = adaptive_pcra_prototypes(
        ps,
        available,
        ctx["s_counts"],
        g_mat,
        kappa=float(cfg.get("kappa", 10.0)),
        use_graph=bool(cfg.get("use_eb_graph", True)),
        abundant_thresh=cfg.get("ab_thr", None),
    )

    pmat_t = ctx["pmat_t"]
    if cfg.get("rand_geneset", False):
        pmat_t = pmat_t[
            np.random.default_rng(seed * 100 + fold).permutation(pmat_t.shape[0])
        ]

    lam_pw = float(cfg.get("lam_pw", 2.0))
    lam_rk = float(cfg.get("lam_rank", 0.5))
    rank_mode = cfg.get("rank_mode", "cont")
    use_sphere = bool(cfg.get("use_sphere", True))
    use_pcra = bool(cfg.get("use_pcra", True))
    tau = float(cfg.get("tau", 0.15))
    ema_d = float(cfg.get("ema", 0.99))

    # Stage 2
    seed_everything(100000 + b)
    head = (
        PureECFP256BilinearHead(256, 64, 64, 0.2)
        if cfg.get("pure_ecfp256_bilinear", False)
        else DenseGAT(128, 1, [64, 32, 16], 9, 0.2)
    )
    model = ConnectNetwork(copy.deepcopy(enc0), head).to(dev)
    pw_dec = nn.Linear(64, pmat_t.shape[1]).to(dev) if lam_pw > 0 else None
    s2_params = list(model.parameters()) + (list(pw_dec.parameters()) if pw_dec else [])
    opt2 = torch.optim.AdamW(s2_params, lr=1e-4, fused=use_cuda, capturable=use_cuda)

    def _s2_exec() -> torch.Tensor:
        model.train()
        if pw_dec:
            pw_dec.train()
        for xb, lb, mb, sb in source_batches:
            opt2.zero_grad(set_to_none=False)
            z = model.encoder(xb)
            pred = model.decoder(z, nodes, adj)
            loss = (
                fn.binary_cross_entropy_with_logits(pred, lb.double(), reduction="none")
                * mb
            ).sum() / mb.sum()
            if lam_rk > 0:
                loss = loss + lam_rk * (
                    cont_ranking_loss(pred, sb, mb, 0.25)
                    if rank_mode == "cont"
                    else binary_ranking_loss(pred, lb, mb)
                )
            if pw_dec:
                loss = loss + lam_pw * fn.mse_loss(
                    pw_dec(z), pw_scores_row_std(xb, pmat_t)
                )
            loss.backward()
            opt2.step()
        model.eval()
        with torch.no_grad():
            zv = model.encoder(xval)
            pv = model.decoder(zv, nodes, adj)
            return (
                ((pv[:, None, :] - pv[None, :, :]).sign() + 1) * 0.5 * pairs
            ).sum() / 9

    best2, best_ep = -1.0, 1
    best_h = copy.deepcopy(head.state_dict())
    best_pw = copy.deepcopy(pw_dec.state_dict()) if pw_dec else None
    g2_cg = None
    for ep in range(s2_epochs):
        if not use_cuda or ep == 0:
            sc2 = _s2_exec()
        else:
            if ep == 1:
                g2_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g2_cg):
                    sc2 = _s2_exec()
            g2_cg.replay()
        validation_score = float(sc2.item())
        assert np.isfinite(validation_score)
        if validation_score > best2:
            best2, best_ep = validation_score, ep + 1
            best_h = copy.deepcopy(head.state_dict())
            if pw_dec:
                best_pw = copy.deepcopy(pw_dec.state_dict())
    if g2_cg is not None:
        del g2_cg
    head.load_state_dict(best_h, strict=True)
    if pw_dec and best_pw:
        pw_dec.load_state_dict(best_pw, strict=True)

    # Stage 3
    seed_everything(200000 + b)
    net = AdversarialNetwork(model.encoder, head, fix_source=False).to(dev)
    ema_net = copy.deepcopy(net)
    s3_params = list(net.parameters()) + (list(pw_dec.parameters()) if pw_dec else [])
    opt3 = torch.optim.AdamW(s3_params, lr=1e-4, fused=use_cuda, capturable=use_cuda)
    n_src = len(source_batches)
    offset = torch.zeros((), device=dev)

    def _s3_exec() -> torch.Tensor:
        net.train()
        if pw_dec:
            pw_dec.train()
        vals = []
        for i, (x_t, c) in enumerate(ctx["target_batches"]):
            opt3.zero_grad(set_to_none=False)
            xb, lb, mb, sb = source_batches[i % n_src]
            alpha = torch.tanh(5.0 * (offset * n_src + i) / max(1, s3_epochs * n_src))
            dom_s, p_s, z_s = net(xb, alpha, nodes, adj)
            dom_t, _, z_t = net(x_t, alpha, nodes, adj)
            adv = (fn.softplus(dom_s).sum() + fn.softplus(-dom_t).sum()) / (
                len(xb) + len(x_t)
            )
            cls_l = (
                fn.binary_cross_entropy_with_logits(p_s, lb.double(), reduction="none")
                * mb
            ).sum() / mb.sum()
            if lam_rk > 0:
                cls_l = cls_l + lam_rk * (
                    cont_ranking_loss(p_s, sb, mb, 0.25)
                    if rank_mode == "cont"
                    else binary_ranking_loss(p_s, lb, mb)
                )
            if use_pcra:
                if use_sphere:
                    zn, pos_n, pt_n = (
                        fn.normalize(z_t, dim=1),
                        fn.normalize(positive[c], dim=1),
                        fn.normalize(pt[c], dim=1),
                    )
                    has_pos, has_neg = (
                        positive[c].norm(dim=1) > 1e-6,
                        pt[c].norm(dim=1) > 1e-6,
                    )
                    pos = (
                        fn.softplus(-(zn * pos_n).sum(1) / tau) * has_pos
                    ).sum() / has_pos.sum().clamp_min(1)
                    neg = (
                        fn.softplus((zn * pt_n).sum(1) / tau) * has_neg
                    ).sum() / has_neg.sum().clamp_min(1)
                else:

                    def _local(v: torch.Tensor) -> torch.Tensor:
                        keep = v != 0
                        return (
                            -torch.log(torch.sigmoid(v) + 1e-8) * keep
                        ).sum() / keep.sum().clamp_min(1)

                    pos = _local((z_t * positive[c]).sum(1))
                    neg = _local(-(z_t * pt[c]).sum(1))
                loss = 0.6 * cls_l + 0.2 * adv + 0.15 * (pos + neg)
            else:
                loss = 0.6 * cls_l + 0.2 * adv
            if pw_dec:
                loss = loss + lam_pw * 0.5 * (
                    fn.mse_loss(pw_dec(z_s), pw_scores_row_std(xb, pmat_t))
                    + fn.mse_loss(pw_dec(z_t), pw_scores_row_std(x_t, pmat_t))
                )
            loss.backward()
            opt3.step()
            if ema_d > 0:
                with torch.no_grad():
                    for pe_, pn_ in zip(ema_net.parameters(), net.parameters()):
                        pe_.mul_(ema_d).add_(pn_, alpha=1.0 - ema_d)
            vals.append(loss.detach())
        return torch.stack(vals).sum()

    g3_cg = None
    for ep in range(s3_epochs):
        offset.fill_(ep)
        if not use_cuda or ep == 0:
            sc3 = _s3_exec()
        else:
            if ep == 1:
                g3_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g3_cg):
                    sc3 = _s3_exec()
            g3_cg.replay()
        assert np.isfinite(float(sc3.item()))
    if g3_cg is not None:
        del g3_cg

    eval_net = (ema_net if ema_d > 0 else net).eval()
    eval_pw = pw_dec.eval() if pw_dec else None

    with torch.no_grad():
        zv = eval_net.encoder(xval)
        pv = (eval_net.classifier(zv, nodes, adj)).cpu().numpy()
        g_ov, g_wt, g_spec = eval_gdsc_metrics(
            val, pv, ctx["lines"].loc[val.index, "Tissue"].values
        )

        zt = eval_net.encoder(ctx["tx_val"])
        zt_c = zt - zt.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(zt_c)
        p_sv = (sv**2) / (sv**2).sum()
        ad_rank = float(torch.exp(-(p_sv * (p_sv + 1e-12).log()).sum()).item())
        zs_all = eval_net.encoder(ctx["ds"][0][0])
        ad_cos = float(
            np.mean(
                [
                    fn.cosine_similarity(
                        zs_all[ctx["ds"][0][1] == tid].mean(0, keepdim=True),
                        zt[ctx["ct_val"] == tid].mean(0, keepdim=True),
                    ).item()
                    for tid in range(len(ctx["km"]))
                    if (ctx["ds"][0][1] == tid).sum() >= 3
                    and (ctx["ct_val"] == tid).sum() >= 3
                ]
            )
        )
        p_true = pw_scores_row_std(ctx["tx_val"], ctx["pmat_t"]).cpu().numpy()
        # Uniform ridge linear probe (fit on unlabeled tx -> evaluated on disjoint ad_val)
        ztr = eval_net.encoder(ctx["tx"]).cpu().numpy()
        ptr = pw_scores_row_std(ctx["tx"], ctx["pmat_t"]).cpu().numpy()
        ztr_b = np.hstack([ztr, np.ones((len(ztr), 1), dtype=np.float32)])
        zt_b = np.hstack([zt.cpu().numpy(), np.ones((len(zt), 1), dtype=np.float32)])
        w_ridge = np.linalg.solve(
            ztr_b.T @ ztr_b + 1e-2 * np.eye(ztr_b.shape[1]), ztr_b.T @ ptr
        )
        r2_ridge, r2_ridge_pear = predictive_r2_and_pearson_r2(p_true, zt_b @ w_ridge)
        if eval_pw is not None and not cfg.get("rand_geneset", False):
            r2_dec, r2_dec_pear = predictive_r2_and_pearson_r2(
                p_true, eval_pw(zt).cpu().numpy()
            )
        else:
            r2_dec, r2_dec_pear = float("nan"), float("nan")
        pa_val = (eval_net.classifier(zt, nodes, adj)).cpu().numpy()

    return dict(
        net=eval_net,
        pw_dec=eval_pw,
        nodes=nodes,
        adj=adj,
        val_pred=pv,
        ad_val_pred=pa_val,
        metrics=dict(
            s2_epoch=best_ep,
            s2_val=best2,
            gdsc_ov=g_ov,
            gdsc_wt=g_wt,
            gdsc_spec=g_spec,
            ad_eff_rank=ad_rank,
            ad_same_cos=ad_cos,
            ad_pw_ridge_R2=r2_ridge,
            ad_pw_ridge_pearson_r2=r2_ridge_pear,
            ad_pw_dec_R2=r2_dec,
            ad_pw_dec_pearson_r2=r2_dec_pear,
        ),
    )


def within_cancer_auroc(y: np.ndarray, score: np.ndarray, cancers: np.ndarray) -> float:
    num = den = 0.0
    for c in np.unique(cancers):
        m = cancers == c
        yc, sc = y[m], score[m]
        n1, n0 = int((yc == 1).sum()), int((yc == 0).sum())
        if n1 > 0 and n0 > 0:
            num += n1 * n0 * roc_auc_score(yc, sc)
            den += n1 * n0
    return np.nan if den == 0 else float(num / den)


def score_tcga_predictions(
    preds_by_arm: dict[str, np.ndarray], label_csv: Path, eval_ids: np.ndarray
) -> pd.DataFrame:
    """Evaluate predictions of shape (N_runs, N_patients, 9) reporting exact trapezoidal AUPR AND sklearn AP."""
    if _GUARD_ACTIVE:
        raise RuntimeError("Run scoring in a fresh process after training")
    lab = pd.read_csv(label_csv).set_index("Patient").loc[eval_ids]
    rows = []
    for ep, pos_set in [("CR", CR_POS), ("CR_PR", CR_PR_POS)]:
        for arm, arr in preds_by_arm.items():
            aucs, auprs, aps, withins = [], [], [], []
            for r in range(arr.shape[0]):
                da, dp, dap, dw = [], [], [], []
                for j, d in enumerate(DRUGS):
                    obs = lab[d].notna().values
                    y = lab.loc[obs, d].isin(pos_set).to_numpy(int)
                    c = lab.loc[obs, "Cancer"].str.strip().to_numpy(str)
                    s = arr[r, obs, j]
                    if y.sum() > 0 and (1 - y).sum() > 0:
                        da.append(roc_auc_score(y, s))
                        dp.append(trapezoidal_aupr(y, s))
                        dap.append(average_precision_score(y, s))
                        w = within_cancer_auroc(y, s, c)
                        if not np.isnan(w):
                            dw.append(w)
                aucs.append(float(np.mean(da)))
                auprs.append(float(np.mean(dp)))
                aps.append(float(np.mean(dap)))
                withins.append(float(np.mean(dw)))
            rows.append(
                dict(
                    endpoint=ep,
                    arm=arm,
                    n_runs=arr.shape[0],
                    auc=float(np.mean(aucs)),
                    aupr=float(np.mean(auprs)),
                    ap=float(np.mean(aps)),
                    within=float(np.mean(withins)),
                )
            )
    return pd.DataFrame(rows)


def fold_isolated_oof_lookup_check(
    preds_arr: np.ndarray,
    label_csv: Path,
    eval_ids: np.ndarray,
    split_seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Exact patient-level 5-fold OOF cancer-type lookup comparison.

    Protocol
      - Splits the 1,186 TCGA patients ONCE via KFold(5, shuffle=True, random_state=split_seed).
      - Evaluates all valid (pos, neg) pairs within the same held-out patient fold (`holdout`)
        and within the same held-out fold AND same cancer type (`holdout_within`).
      - Averages pairwise AUROC across ALL individual runs in `preds_arr` of shape (N_runs, N_patients, 9)
        (or (N_patients, 9) if 2-D) and macro-averages across all 9 drugs.
      - Lookup rates are fit strictly on the 4 non-held-out patient folds (`fold != h`).
    """
    if _GUARD_ACTIVE:
        raise RuntimeError("Run scoring in a fresh process after training")
    arr = np.asarray(preds_arr, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    assert (
        arr.ndim == 3 and arr.shape[1] == len(eval_ids) and arr.shape[2] == len(DRUGS)
    )

    lab = pd.read_csv(label_csv).set_index("Patient").loc[eval_ids]
    c = pd.factorize(lab["Cancer"].str.strip())[0]
    n_c = int(c.max()) + 1
    fold = np.zeros(len(lab), dtype=int)
    for h, (_, te) in enumerate(
        KFold(5, shuffle=True, random_state=split_seed).split(lab)
    ):
        fold[te] = h

    rows = []
    for ep, pos_set in [("CR", CR_POS), ("CR_PR", CR_PR_POS)]:
        mod_ov_d, lkp_ov_d, mod_wt_d, lkp_wt_d = [], [], [], []
        for j, d in enumerate(DRUGS):
            obs = lab[d].notna().values
            y = np.where(obs, lab[d].isin(pos_set).astype(float), np.nan)
            p, q = np.where((y[:, None] == 1.0) & (y[None, :] == 0.0))

            sub_ho = fold[p] == fold[q]
            a_ho, b_ho = p[sub_ho], q[sub_ho]
            z_j = arr[:, :, j]
            win_ho = 0.5 + 0.5 * np.sign(z_j[:, a_ho] - z_j[:, b_ho])
            mod_ov_d.append(float(win_ho.mean()))

            lkp_wins = 0.0
            for h in range(5):
                tr = (fold != h) & np.isfinite(y)
                prior = float(y[tr].mean())
                rates = np.full(n_c, prior, dtype=np.float64)
                for cid in range(n_c):
                    cm = tr & (c == cid)
                    if cm.any():
                        rates[cid] = float(y[cm].mean())
                mh = fold[a_ho] == h
                if mh.any():
                    lkp_wins += float(
                        (
                            0.5 + 0.5 * np.sign(rates[c[a_ho[mh]]] - rates[c[b_ho[mh]]])
                        ).sum()
                    )
            lkp_ov_d.append(lkp_wins / len(a_ho))

            sub_wt = sub_ho & (c[p] == c[q])
            a_wt, b_wt = p[sub_wt], q[sub_wt]
            win_wt = 0.5 + 0.5 * np.sign(z_j[:, a_wt] - z_j[:, b_wt])
            mod_wt_d.append(float(win_wt.mean()))
            lkp_wt_d.append(0.5)

        rows.append(
            dict(
                endpoint=ep,
                n_runs=int(arr.shape[0]),
                model_oof_ov=float(np.mean(mod_ov_d)),
                lookup_oof_ov=float(np.mean(lkp_ov_d)),
                model_oof_within=float(np.mean(mod_wt_d)),
                lookup_oof_within=float(np.mean(lkp_wt_d)),
                delta_within=float(np.mean(mod_wt_d) - np.mean(lkp_wt_d)),
            )
        )
    return pd.DataFrame(rows)
