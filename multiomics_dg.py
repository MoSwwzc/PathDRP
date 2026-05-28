from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.autograd import Function
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F


MODALITIES = ("rna", "mut", "cnv")


class _DimInfo:
    def __init__(self, dim: int) -> None:
        self.in_features = dim
        self.out_features = dim


@dataclass(frozen=True)
class MultiOmicsPaths:
    rna: str | Path | None = None
    mut: str | Path | None = None
    cnv: str | Path | None = None
    ic50: str | Path | None = None


def _read_matrix(path: str | Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


class MultiOmicsDataset(Dataset):
    """
    Multi-omics cell-line dataset that keeps the union of cell lines.

    Missing modalities are returned as None per sample. Labels are read from an
    IC50 matrix. If drug_name is provided, a single drug column is used;
    otherwise all IC50 columns are returned as a vector.
    """

    def __init__(
        self,
        rna_path: str | Path | None,
        mut_path: str | Path | None,
        cnv_path: str | Path | None,
        ic50_path: str | Path,
        drug_name: str | None = None,
        require_label: bool = True,
        transform: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.tables = {
            "rna": _read_matrix(rna_path),
            "mut": _read_matrix(mut_path),
            "cnv": _read_matrix(cnv_path),
        }
        self.ic50 = _read_matrix(ic50_path)
        if self.ic50 is None:
            raise ValueError("ic50_path is required")
        if drug_name is not None and drug_name not in self.ic50.columns:
            raise KeyError(f"drug_name={drug_name!r} not found in {ic50_path}")
        self.drug_name = drug_name
        self.transform = transform
        self.dtype = dtype

        sample_ids = set()
        for table in self.tables.values():
            if table is not None:
                sample_ids.update(table.index)
        if require_label:
            sample_ids = sample_ids.intersection(set(self.ic50.index))
            if drug_name is not None:
                labeled = self.ic50.index[self.ic50[drug_name].notna()].astype(str)
                sample_ids = sample_ids.intersection(set(labeled))
        else:
            sample_ids = sample_ids.union(set(self.ic50.index))
        self.sample_ids = sorted(sample_ids)

        self.modality_dims = {
            name: (0 if table is None else int(table.shape[1]))
            for name, table in self.tables.items()
        }
        self.label_dim = 1 if drug_name is not None else int(self.ic50.shape[1])

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _get_modality(self, sample_id: str, modality: str) -> torch.Tensor | None:
        table = self.tables[modality]
        if table is None or sample_id not in table.index:
            return None
        values = table.loc[sample_id].values.astype(np.float32)
        if np.isnan(values).all():
            return None
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        tensor = torch.as_tensor(values, dtype=self.dtype)
        if self.transform is not None:
            tensor = self.transform(tensor, modality)
        return tensor

    def _get_label(self, sample_id: str) -> torch.Tensor:
        if sample_id not in self.ic50.index:
            values = np.full((self.label_dim,), np.nan, dtype=np.float32)
        elif self.drug_name is None:
            values = self.ic50.loc[sample_id].values.astype(np.float32)
        else:
            values = np.asarray([self.ic50.loc[sample_id, self.drug_name]], dtype=np.float32)
        return torch.as_tensor(values, dtype=self.dtype)

    def __getitem__(self, idx: int):
        sample_id = self.sample_ids[idx]
        modalities = {
            modality: self._get_modality(sample_id, modality)
            for modality in MODALITIES
        }
        return {
            "sample_id": sample_id,
            "modalities": modalities,
            "ic50_label": self._get_label(sample_id),
        }


def multiomics_collate_fn(batch: list[dict]):
    """
    Collate variable-modality samples.

    Output modalities are dictionaries:
      batch["modalities"]["rna"] = {"data": Tensor[B, D] or None,
                                    "mask": BoolTensor[B]}
    If a modality is absent for every sample in the batch, data is None.
    """
    sample_ids = [item["sample_id"] for item in batch]
    labels = torch.stack([item["ic50_label"] for item in batch], dim=0)
    collated = {}
    for modality in MODALITIES:
        tensors = [item["modalities"][modality] for item in batch]
        present = torch.tensor([tensor is not None for tensor in tensors], dtype=torch.bool)
        if not bool(present.any()):
            collated[modality] = {"data": None, "mask": present}
            continue
        dim = next(tensor.numel() for tensor in tensors if tensor is not None)
        dtype = next(tensor.dtype for tensor in tensors if tensor is not None)
        data = torch.zeros((len(batch), dim), dtype=dtype)
        for i, tensor in enumerate(tensors):
            if tensor is not None:
                data[i] = tensor
        collated[modality] = {"data": data, "mask": present}
    return {
        "sample_id": sample_ids,
        "modalities": collated,
        "ic50_label": labels,
    }


class IterativeOmicsEncoder(nn.Module):
    """
    HEALNet-inspired iterative latent encoder for missing multi-omics batches.

    It supports modality entries either as:
      {"data": Tensor[B, D], "mask": BoolTensor[B]}
    or as a raw Tensor[B, D]. None modalities are skipped.
    """

    def __init__(
        self,
        input_dims: dict[str, int],
        latent_dim: int = 128,
        num_latent_tokens: int = 8,
        num_heads: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        modalities: Iterable[str] = MODALITIES,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.latent_dim = latent_dim
        self.num_latent_tokens = num_latent_tokens
        # Compatibility shim for the original TransDRP code, which reads
        # encoder.output_layer[0].in_features/out_features to size auxiliary
        # discriminators and contrastive heads.
        self.output_layer = [_DimInfo(latent_dim)]
        self.latent = nn.Parameter(torch.randn(num_latent_tokens, latent_dim) * 0.02)
        self.projections = nn.ModuleDict({
            modality: nn.Linear(input_dims[modality], latent_dim)
            for modality in self.modalities
            if input_dims.get(modality, 0) > 0
        })
        self.attn = nn.ModuleDict({
            modality: nn.MultiheadAttention(
                embed_dim=latent_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            for modality in self.projections
        })
        self.norm_attn = nn.ModuleDict({
            modality: nn.LayerNorm(latent_dim)
            for modality in self.projections
        })
        self.norm_ffn = nn.ModuleDict({
            modality: nn.LayerNorm(latent_dim)
            for modality in self.projections
        })
        self.ffn = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(latent_dim, latent_dim * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim * ffn_mult, latent_dim),
                nn.Dropout(dropout),
            )
            for modality in self.projections
        })

    @staticmethod
    def _parse_entry(entry, device):
        if entry is None:
            return None, None
        if isinstance(entry, dict):
            data = entry.get("data")
            mask = entry.get("mask")
        else:
            data = entry
            mask = None
        if data is None:
            return None, None
        data = data.to(device)
        if mask is None:
            mask = torch.ones(data.shape[0], dtype=torch.bool, device=device)
        else:
            mask = mask.to(device=device, dtype=torch.bool)
        return data, mask

    def forward(self, batch_modalities: dict[str, object] | torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(batch_modalities):
            batch_modalities = {"rna": batch_modalities}
        batch_size = None
        device = self.latent.device
        for entry in batch_modalities.values():
            data, mask = self._parse_entry(entry, device)
            if data is not None:
                batch_size = data.shape[0]
                break
            if mask is not None:
                batch_size = mask.shape[0]
                break
        if batch_size is None:
            raise ValueError("At least one modality with data is required")

        s = self.latent.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        for modality in self.modalities:
            if modality not in self.projections:
                continue
            data, mask = self._parse_entry(batch_modalities.get(modality), device)
            if data is None or mask is None or not bool(mask.any()):
                continue
            idx = torch.where(mask)[0]
            s_sub = s[idx]
            x = self.projections[modality](data[idx]).unsqueeze(1)
            attn_out, _ = self.attn[modality](query=s_sub, key=x, value=x, need_weights=False)
            updated = self.norm_attn[modality](s_sub + attn_out)
            updated = self.norm_ffn[modality](updated + self.ffn[modality](updated))
            s = s.clone()
            s[idx] = updated
        return s.mean(dim=1)


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return GradientReversalFunction.apply(x, lambda_)


class DrugResponseUDA(nn.Module):
    def __init__(self, encoder: IterativeOmicsEncoder, latent_dim: int, output_dim: int = 1):
        super().__init__()
        self.encoder = encoder
        self.predictor = nn.Linear(latent_dim, output_dim)

    def forward(self, modalities: dict[str, object]):
        features = self.encoder(modalities)
        logits = self.predictor(features)
        return logits, features


def _move_modalities_to_device(modalities, device):
    moved = {}
    for modality, entry in modalities.items():
        if entry is None:
            moved[modality] = None
        elif isinstance(entry, dict):
            moved[modality] = {
                "data": None if entry.get("data") is None else entry["data"].to(device),
                "mask": entry.get("mask").to(device) if entry.get("mask") is not None else None,
            }
        else:
            moved[modality] = entry.to(device)
    return moved


def train_uda_step(
    source_batch: dict,
    target_batch: dict,
    model: DrugResponseUDA,
    discriminator: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cuda",
    grl_lambda: float = 1.0,
    task_loss_type: str = "bce",
):
    """
    One DANN UDA step for asymmetric modalities.

    Source may contain RNA/MUT/CNV. Target may contain only RNA; the shared
    IterativeOmicsEncoder naturally skips missing target modalities.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(device)
    discriminator.to(device)
    model.train()
    discriminator.train()
    optimizer.zero_grad()

    source_modalities = _move_modalities_to_device(source_batch["modalities"], device)
    target_modalities = _move_modalities_to_device(target_batch["modalities"], device)
    y_source = source_batch["ic50_label"].to(device)

    source_logits, source_features = model(source_modalities)
    _, target_features = model(target_modalities)

    if task_loss_type == "bce":
        valid = torch.isfinite(y_source)
        task_loss = F.binary_cross_entropy_with_logits(
            source_logits[valid], y_source[valid].float()
        )
    elif task_loss_type == "mse":
        valid = torch.isfinite(y_source)
        task_loss = F.mse_loss(source_logits[valid], y_source[valid].float())
    else:
        raise ValueError(f"Unsupported task_loss_type: {task_loss_type}")

    domain_features = torch.cat([source_features, target_features], dim=0)
    domain_logits = discriminator(grad_reverse(domain_features, grl_lambda)).view(-1)
    domain_labels = torch.cat([
        torch.zeros(source_features.size(0), device=device),
        torch.ones(target_features.size(0), device=device),
    ])
    domain_loss = F.binary_cross_entropy_with_logits(domain_logits, domain_labels)

    loss = task_loss + domain_loss
    loss.backward()
    optimizer.step()
    return {
        "loss": float(loss.detach().cpu()),
        "task_loss": float(task_loss.detach().cpu()),
        "domain_loss": float(domain_loss.detach().cpu()),
    }


def make_mock_ccle_dataloader(batch_size: int = 16, drug_name: str = "AEW541"):
    base = Path("/media/4T2/zc/data1111111/CCLE_DATASET_S13-S26")
    dataset = MultiOmicsDataset(
        rna_path=base / "Table_S13_CCLE_Gene_expression.csv",
        mut_path=base / "Table_S17_CCLE_Mutation.csv",
        cnv_path=base / "Table_S18_CCLE_Copy_number_variation.csv",
        ic50_path=base / "Table_S19_CCLE_Drug_response_IC50.csv",
        drug_name=drug_name,
        require_label=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=multiomics_collate_fn,
    )
    return dataset, loader


if __name__ == "__main__":
    dataset, loader = make_mock_ccle_dataloader(batch_size=4)
    batch = next(iter(loader))
    input_dims = dataset.modality_dims
    encoder = IterativeOmicsEncoder(input_dims=input_dims, latent_dim=64, num_latent_tokens=4)
    pooled = encoder(batch["modalities"])
    print("samples:", batch["sample_id"])
    print("modality_dims:", input_dims)
    print("pooled:", tuple(pooled.shape))
