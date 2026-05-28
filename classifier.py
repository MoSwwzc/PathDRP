import os
import torch
import numpy as np
import pandas as pd
from models import ConnectNetwork, GraphMLP
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, auc, precision_recall_curve
import config
from utility import classification_metric, edge_extract
from myloss import masked_pairwise_auc_loss
from multiomics_dg import IterativeOmicsEncoder
from privileged_distill import gather_privileged_modalities
from pathway_mechanism import PathwayMechanismExpert


def _as_lambda_tensor(lambda_value, yp, device):
    if torch.is_tensor(lambda_value):
        return lambda_value.to(device=device, dtype=yp.dtype)
    return torch.full((yp.shape[1],), float(lambda_value), device=device, dtype=yp.dtype)


def move_batch_x(x, device):
    if isinstance(x, dict):
        moved = {}
        for modality, entry in x.items():
            if isinstance(entry, dict):
                moved[modality] = {
                    "data": None if entry.get("data") is None else entry["data"].to(device),
                    "mask": None if entry.get("mask") is None else entry["mask"].to(device),
                }
            elif torch.is_tensor(entry):
                moved[modality] = entry.to(device)
            else:
                moved[modality] = entry
        return moved
    return x.to(device)


def batch_size_of(x):
    if isinstance(x, dict):
        for entry in x.values():
            if isinstance(entry, dict):
                data = entry.get("data")
                mask = entry.get("mask")
                if data is not None:
                    return data.shape[0]
                if mask is not None:
                    return mask.shape[0]
            elif torch.is_tensor(entry):
                return entry.shape[0]
    return x.size(0)


def source_batch_laplacian_loss(z, batch_indices, edge_index, edge_weight, device):
    if edge_index is None or edge_weight is None or edge_index.numel() == 0 or batch_indices is None:
        return z.sum() * 0.0
    global_to_local = {
        int(global_i): local_i
        for local_i, global_i in enumerate(batch_indices.detach().cpu().tolist())
    }
    edge_cpu = edge_index.detach().cpu()
    weight_cpu = edge_weight.detach().cpu()
    local_edges = []
    local_weights = []
    for edge_id in range(edge_cpu.shape[1]):
        src = int(edge_cpu[0, edge_id])
        dst = int(edge_cpu[1, edge_id])
        if src in global_to_local and dst in global_to_local:
            local_edges.append((global_to_local[src], global_to_local[dst]))
            local_weights.append(float(weight_cpu[edge_id]))
    if not local_edges:
        return z.sum() * 0.0
    local_edge_index = torch.tensor(local_edges, dtype=torch.long, device=device).t().contiguous()
    i, j = local_edge_index[0], local_edge_index[1]
    sq_dist = (z[i] - z[j]).pow(2).sum(dim=-1) / max(1, z.shape[1])
    weights = torch.tensor(local_weights, dtype=z.dtype, device=device)
    return (sq_dist * weights).sum() / weights.sum().clamp_min(1e-8)

def auprc(y_true, y_score):
    lr_precision, lr_recall, _ = precision_recall_curve(y_true=y_true, y_score=y_score)
    return auc(lr_recall, lr_precision)

def eval_epoch(model, node_x, edge_index, loader, loss_fn, device):
    y_true, y_pred, y_mask = [], [], []
    auc_list, aupr_list, f1_list, acc_list = [], [], [], []
    avg_loss = 0
    edge_index = edge_index.to(device)
    node_x = node_x.to(device)
    for batch in loader:
        x, y, mask = batch[0], batch[1], batch[2]
        x = move_batch_x(x, device)
        y = y.to(device)
        mask_tmp = (mask > 0).to(device)
        with torch.no_grad():
            yp = model(x, node_x, edge_index)
            yp = yp.squeeze(dim=1)
            loss_mat = loss_fn(yp, y.double())
            loss_mat = torch.where(mask_tmp, loss_mat,
                                   torch.zeros(loss_mat.shape).to(device))
            loss = torch.sum(loss_mat) / torch.sum(mask_tmp)
            y_true += y.cpu().detach().numpy().tolist()
            y_pred += yp.cpu().detach().numpy().tolist()
            y_mask += mask.cpu().detach().numpy().tolist()
            avg_loss += loss / batch_size_of(x)
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_mask = np.array(y_mask)
    # results = classification_metric(y_true, y_pred)
    for i in range(y_true.shape[1]):
        # AUC is only defined when there is at least one positive data.
        if np.sum(y_true[:, i] == 1.0) > 0 and np.sum(y_true[:, i] == 0.0) > 0:
            is_valid = (y_mask[:, i] > 0)
            auc_list.append(roc_auc_score(y_true[is_valid, i], y_pred[is_valid, i]))
            aupr_list.append(auprc(y_true[is_valid, i], y_pred[is_valid, i]))
            f1_list.append(f1_score(y_true[is_valid, i], (y_pred[is_valid, i]>=0.5).astype('int')))
            acc_list.append(accuracy_score(y_true[is_valid, i], (y_pred[is_valid, i]>=0.5).astype('int')))
        else:
            print('{} is invalid'.format(i))
    all_results = [auc_list, aupr_list, acc_list, f1_list]
    
    return np.array(all_results), avg_loss.cpu().detach().item()

def multi_classifier_train_step(
    model,
    node_x,
    edge_index,
    batch,
    device,
    optimizer,
    loss_fn,
    scheduler=None,
    lambda_pairwise_auc=0.0,
    use_mog_graph=False,
    lambda_mog_graph=0.0,
    mog_edge_index=None,
    mog_edge_weight=None,
    privileged_teacher=None,
    privileged_teacher_bank=None,
    lambda_privileged_distill=0.0,
    privileged_distill_loss="mse",
    privileged_distill_temperature=2.0,
    privileged_distill_projector=None,
    privileged_distill_lambda_by_drug=None,
    pathway_residual_l1=0.0,
):
    x = move_batch_x(batch[0], device)
    y = batch[1].to(device)
    mask = batch[2].to(device)
    source_indices = batch[4].to(device) if len(batch) > 4 else None
    mask = (mask > 0)
    edge_index = edge_index.to(device)
    node_x = node_x.to(device)

    needs_encoded = (
        (use_mog_graph and lambda_mog_graph > 0)
        or (privileged_teacher is not None and lambda_privileged_distill > 0)
    )
    if needs_encoded:
        encoded = model.encode(x)
        yp = model.decoder(encoded, node_x, edge_index)
        if hasattr(model.decoder, "pathway_expert") and model.decoder.pathway_expert is not None:
            yp = yp + model.decoder.pathway_expert(x, scaled=True)
    else:
        encoded = None
        yp = model(x, node_x, edge_index)
    loss_mat = loss_fn(yp, y.double())
    loss_mat = torch.where(mask, loss_mat,
                           torch.zeros(loss_mat.shape).to(device))
    loss = torch.sum(loss_mat) / torch.sum(mask)
    if lambda_pairwise_auc > 0:
        loss = loss + lambda_pairwise_auc * masked_pairwise_auc_loss(yp, y, mask)
    if (
        pathway_residual_l1 > 0
        and hasattr(model.decoder, "pathway_expert")
        and model.decoder.pathway_expert is not None
    ):
        loss = loss + pathway_residual_l1 * model.decoder.pathway_expert.l1_penalty()
    if use_mog_graph and lambda_mog_graph > 0:
        loss = loss + lambda_mog_graph * source_batch_laplacian_loss(
            encoded, source_indices, mog_edge_index, mog_edge_weight, device)
    if (
        privileged_teacher is not None
        and privileged_teacher_bank is not None
        and source_indices is not None
    ):
        lambda_vec = _as_lambda_tensor(
            privileged_distill_lambda_by_drug
            if privileged_distill_lambda_by_drug is not None
            else lambda_privileged_distill,
            yp,
            device,
        )
        if not bool((lambda_vec > 0).any()):
            lambda_vec = None
    else:
        lambda_vec = None
    if (
        lambda_vec is not None
        and privileged_teacher is not None
        and privileged_teacher_bank is not None
        and source_indices is not None
    ):
        teacher_modalities, complete_mask = gather_privileged_modalities(
            privileged_teacher_bank, source_indices, device)
        if bool(complete_mask.any()):
            with torch.no_grad():
                teacher_yp, teacher_z = privileged_teacher(teacher_modalities, node_x, edge_index)
            if privileged_distill_loss == "logit_mse":
                valid = complete_mask.unsqueeze(1) & mask
                sq_error = (yp - teacher_yp).pow(2)
                denom = valid.sum(dim=0).clamp_min(1).to(sq_error.dtype)
                distill_loss_d = torch.where(
                    valid.any(dim=0),
                    (sq_error * valid.to(sq_error.dtype)).sum(dim=0) / denom,
                    torch.zeros(yp.shape[1], dtype=yp.dtype, device=device),
                )
                distill_loss = (lambda_vec * distill_loss_d).sum()
            elif privileged_distill_loss == "logit_bce":
                valid = complete_mask.unsqueeze(1) & mask
                soft_target = torch.sigmoid(teacher_yp[valid] / privileged_distill_temperature)
                bce_flat = F.binary_cross_entropy_with_logits(
                    yp[valid] / privileged_distill_temperature,
                    soft_target,
                    reduction="none",
                ) * (privileged_distill_temperature ** 2)
                bce_mat = torch.zeros_like(yp, dtype=yp.dtype)
                bce_mat[valid] = bce_flat.to(yp.dtype)
                denom = valid.sum(dim=0).clamp_min(1).to(yp.dtype)
                distill_loss_d = torch.where(
                    valid.any(dim=0),
                    bce_mat.sum(dim=0) / denom,
                    torch.zeros(yp.shape[1], dtype=yp.dtype, device=device),
                )
                distill_loss = (lambda_vec * distill_loss_d).sum()
            elif privileged_distill_loss == "cosine":
                distill_loss = 1.0 - F.cosine_similarity(
                    encoded[complete_mask], teacher_z[complete_mask], dim=1).mean()
                distill_loss = lambda_vec.mean() * distill_loss
            elif privileged_distill_loss == "mse":
                distill_loss = F.mse_loss(encoded[complete_mask], teacher_z[complete_mask])
                distill_loss = lambda_vec.mean() * distill_loss
            elif privileged_distill_loss in {"projected_mse", "projected_cosine", "contrastive"}:
                if privileged_distill_projector is None:
                    raise ValueError(f"{privileged_distill_loss} requires privileged_distill_projector")
                student_z = privileged_distill_projector(encoded[complete_mask])
                target_z = teacher_z[complete_mask]
                if privileged_distill_loss == "projected_mse":
                    distill_loss = F.mse_loss(student_z, target_z)
                elif privileged_distill_loss == "projected_cosine":
                    distill_loss = 1.0 - F.cosine_similarity(student_z, target_z, dim=1).mean()
                else:
                    student_norm = F.normalize(student_z, p=2, dim=1)
                    teacher_norm = F.normalize(target_z, p=2, dim=1)
                    logits_st = student_norm @ teacher_norm.t() / privileged_distill_temperature
                    logits_ts = teacher_norm @ student_norm.t() / privileged_distill_temperature
                    labels = torch.arange(student_norm.size(0), device=device)
                    distill_loss = 0.5 * (
                        F.cross_entropy(logits_st, labels)
                        + F.cross_entropy(logits_ts, labels)
                    )
                distill_loss = lambda_vec.mean() * distill_loss
            else:
                raise ValueError(f"Unsupported privileged_distill_loss: {privileged_distill_loss}")
            loss = loss + distill_loss
    loss.backward()
    optimizer.step()

    if scheduler is not None:
        scheduler.step()
    return loss / batch_size_of(x)


class PrivilegedTeacher(nn.Module):
    def __init__(
        self,
        input_dims,
        latent_dim,
        node_x,
        drug_num,
        classifier_hidden_dims,
        drop,
        num_latent_tokens=8,
        num_heads=4,
    ):
        super().__init__()
        self.encoder = IterativeOmicsEncoder(
            input_dims=input_dims,
            latent_dim=latent_dim,
            num_latent_tokens=num_latent_tokens,
            num_heads=num_heads,
            dropout=drop,
            modalities=("rna", "meth", "mut", "cnv"),
        )
        self.decoder = GraphMLP(
            input_dim=latent_dim + node_x.size(1),
            output_dim=1,
            hidden_dims=classifier_hidden_dims,
            drug_num=drug_num,
            drop=drop,
        )

    def forward(self, modalities, node_x, edge_index):
        z = self.encoder(modalities)
        logits = self.decoder(z, node_x, edge_index)
        return logits, z


def _eval_teacher_on_loader(teacher, loader, bank, node_x, edge_index, device):
    teacher.eval()
    y_true, y_pred, y_mask = [], [], []
    with torch.no_grad():
        for batch in loader:
            source_indices = batch[4].to(device) if len(batch) > 4 else None
            if source_indices is None:
                continue
            modalities, complete_mask = gather_privileged_modalities(bank, source_indices, device)
            if not bool(complete_mask.any()):
                continue
            y = batch[1].to(device)
            mask = (batch[2].to(device) > 0)
            logits, _ = teacher(modalities, node_x, edge_index)
            valid = complete_mask.unsqueeze(1) & mask
            y_true.append(y[valid].detach().cpu())
            y_pred.append(logits[valid].detach().cpu())
            y_mask.append(valid.detach().cpu())
    if not y_true:
        return {"teacher_train_bce": np.nan, "teacher_train_observed_logits": 0}
    y_true_flat = torch.cat(y_true).float()
    y_pred_flat = torch.cat(y_pred).float()
    bce = F.binary_cross_entropy_with_logits(y_pred_flat, y_true_flat)
    return {
        "teacher_train_bce": float(bce.detach().cpu()),
        "teacher_train_observed_logits": int(y_true_flat.numel()),
    }


def train_privileged_teacher(train_dataloader, drug, node_x, edge_index, **kwargs):
    bank = kwargs.get("privileged_teacher_bank")
    if bank is None:
        return None
    teacher = PrivilegedTeacher(
        input_dims=bank["input_dims"],
        latent_dim=kwargs["latent_dim"],
        node_x=node_x,
        drug_num=len(drug),
        classifier_hidden_dims=kwargs["classifier_hidden_dims"],
        drop=kwargs["drop"],
        num_latent_tokens=kwargs.get("privileged_teacher_latent_tokens", 8),
        num_heads=kwargs.get("privileged_teacher_num_heads", 4),
    ).to(kwargs["device"])
    optimizer = torch.optim.AdamW(
        teacher.parameters(),
        lr=kwargs.get("privileged_teacher_lr", kwargs["lr"]),
        weight_decay=kwargs.get("privileged_teacher_weight_decay", 0.0),
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    epochs = int(kwargs.get("privileged_teacher_epochs", 300))
    pairwise_lambda = kwargs.get("privileged_teacher_pairwise_lambda", 0.0)
    print("\n================Training privileged multi-omics teacher================")
    print("Privileged complete source samples:", int(bank["available"].sum().item()))
    for epoch in range(epochs):
        teacher.train()
        train_loss = 0.0
        n_steps = 0
        for batch in train_dataloader:
            optimizer.zero_grad()
            source_indices = batch[4].to(kwargs["device"]) if len(batch) > 4 else None
            if source_indices is None:
                continue
            modalities, complete_mask = gather_privileged_modalities(
                bank, source_indices, kwargs["device"])
            if not bool(complete_mask.any()):
                continue
            y = batch[1].to(kwargs["device"])
            mask = (batch[2].to(kwargs["device"]) > 0)
            logits, _ = teacher(modalities, node_x, edge_index)
            valid = complete_mask.unsqueeze(1) & mask
            if not bool(valid.any()):
                continue
            loss_mat = loss_fn(logits, y.double())
            loss = torch.sum(torch.where(valid, loss_mat, torch.zeros_like(loss_mat))) / valid.sum()
            if pairwise_lambda > 0:
                teacher_mask = mask & complete_mask.unsqueeze(1)
                loss = loss + pairwise_lambda * masked_pairwise_auc_loss(logits, y, teacher_mask)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach().cpu())
            n_steps += 1
        if (epoch + 1) % 50 == 0 or epoch == 0:
            denom = max(1, n_steps)
            print("privileged teacher epoch = {}, loss = {:.4f}".format(epoch + 1, train_loss / denom))
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    stats = _eval_teacher_on_loader(teacher, train_dataloader, bank, node_x, edge_index, kwargs["device"])
    stats.update({
        "fold": kwargs.get("fold", -1),
        "teacher_epochs": epochs,
        "n_complete_bank": int(bank["available"].sum().item()),
    })
    stats_path = os.path.join(
        kwargs["model_save_folder"],
        f"privileged_teacher_fold{kwargs.get('fold', 0)}.pt",
    )
    torch.save(teacher.state_dict(), stats_path)
    stats_csv = os.path.join(
        "results",
        f"{kwargs.get('params_str', 'privileged')}_privileged_teacher_stats.csv",
    )
    os.makedirs("results", exist_ok=True)
    import pandas as pd
    pd.DataFrame([stats]).to_csv(stats_csv, mode="a", header=not os.path.exists(stats_csv), index=False)
    return teacher


def _safe_auc(y_true, y_score):
    if len(y_true) == 0 or np.unique(y_true).size < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def _normalize_01(value, low=0.5, high=1.0):
    if np.isnan(value):
        return 0.0
    return float(np.clip((value - low) / max(1e-8, high - low), 0.0, 1.0))


def compute_source_val_distill_reliability(
    predictor,
    teacher,
    val_dataloader,
    bank,
    drug,
    node_x,
    edge_index,
    device,
    metric="combined",
    base_lambda=0.001,
    min_reliability=0.0,
    fold=-1,
    params_str="",
    save_weights=True,
):
    predictor.eval()
    teacher.eval()
    rows = []
    y_by_drug = [[] for _ in drug]
    teacher_by_drug = [[] for _ in drug]
    student_by_drug = [[] for _ in drug]
    with torch.no_grad():
        for batch in val_dataloader:
            x = move_batch_x(batch[0], device)
            y = batch[1].to(device)
            mask = (batch[2].to(device) > 0)
            source_indices = batch[4].to(device) if len(batch) > 4 else None
            if source_indices is None:
                continue
            modalities, complete_mask = gather_privileged_modalities(bank, source_indices, device)
            if not bool(complete_mask.any()):
                continue
            student_logits = predictor(x, node_x, edge_index)
            teacher_logits, _ = teacher(modalities, node_x, edge_index)
            valid = complete_mask.unsqueeze(1) & mask
            for drug_idx in range(len(drug)):
                valid_d = valid[:, drug_idx]
                if not bool(valid_d.any()):
                    continue
                y_by_drug[drug_idx].extend(y[valid_d, drug_idx].detach().cpu().numpy().tolist())
                teacher_by_drug[drug_idx].extend(teacher_logits[valid_d, drug_idx].detach().cpu().numpy().tolist())
                student_by_drug[drug_idx].extend(student_logits[valid_d, drug_idx].detach().cpu().numpy().tolist())

    lambda_values = []
    for drug_idx, drug_name in enumerate(drug):
        y_true = np.asarray(y_by_drug[drug_idx], dtype=np.float32)
        teacher_score = np.asarray(teacher_by_drug[drug_idx], dtype=np.float32)
        student_score = np.asarray(student_by_drug[drug_idx], dtype=np.float32)
        teacher_auc = _safe_auc(y_true, teacher_score)
        student_auc = _safe_auc(y_true, student_score)
        if y_true.size == 0:
            agreement = 0.0
            brier = np.nan
            calibration = 0.0
            label_balance = 0.0
        else:
            teacher_prob = 1.0 / (1.0 + np.exp(-teacher_score))
            student_prob = 1.0 / (1.0 + np.exp(-student_score))
            agreement = float(np.clip(1.0 - np.mean(np.abs(teacher_prob - student_prob)), 0.0, 1.0))
            brier = float(np.mean((teacher_prob - y_true) ** 2))
            calibration = float(np.clip(1.0 - brier / 0.25, 0.0, 1.0))
            pos_rate = float(np.mean(y_true))
            label_balance = float(np.clip(2.0 * min(pos_rate, 1.0 - pos_rate), 0.0, 1.0))

        teacher_auc_rel = _normalize_01(teacher_auc)
        advantage_rel = 0.0 if np.isnan(teacher_auc) or np.isnan(student_auc) else float(np.clip((teacher_auc - student_auc) / 0.5, 0.0, 1.0))
        if metric == "teacher_auc":
            reliability = teacher_auc_rel * label_balance
        elif metric == "teacher_advantage":
            reliability = advantage_rel * label_balance
        elif metric == "agreement":
            reliability = agreement * label_balance
        elif metric == "combined":
            reliability = (
                0.35 * teacher_auc_rel
                + 0.35 * advantage_rel
                + 0.20 * agreement
                + 0.10 * calibration
            ) * label_balance
        else:
            raise ValueError(f"Unsupported distill_reliability_metric: {metric}")
        reliability = float(max(min_reliability, np.clip(reliability, 0.0, 1.0)))
        lambda_d = float(base_lambda * reliability)
        lambda_values.append(lambda_d)
        rows.append({
            "fold": fold,
            "drug": drug_name,
            "teacher_auc_source": teacher_auc,
            "student_auc_source": student_auc,
            "agreement": agreement,
            "label_balance": label_balance,
            "teacher_brier": brier,
            "reliability": reliability,
            "lambda_d": lambda_d,
            "metric": metric,
            "n_source_val": int(y_true.size),
        })

    weights_df = pd.DataFrame(rows)
    if save_weights:
        path = os.path.join("results", f"{params_str}_distill_reliability_weights.csv")
        os.makedirs("results", exist_ok=True)
        weights_df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print("Reliability-weighted distillation lambdas:")
    print(weights_df[["drug", "teacher_auc_source", "student_auc_source", "agreement", "label_balance", "reliability", "lambda_d"]].to_string(index=False))
    return torch.tensor(lambda_values, dtype=torch.float32, device=device), weights_df

def multi_training(encoder, train_dataloader, val_dataloader, drug, **kwargs):
    node_x = torch.from_numpy(config.drug_feat.astype('float32'))
    edge_index = edge_extract(config.label_graph)
    edge_index = torch.from_numpy(edge_index.astype('int'))
    residual_drug_names = set(name.strip().lower() for name in kwargs.get("residual_expert_drugs", []) if name.strip())
    residual_expert_indices = [
        idx for idx, name in enumerate(drug)
        if name.lower() in residual_drug_names
    ]
    classifier = GraphMLP(input_dim=kwargs['latent_dim']+node_x.size(1), output_dim=1,
                              hidden_dims=kwargs['classifier_hidden_dims'],
                              drug_num=len(drug),
                              drop=kwargs['drop'],
                              use_residual_experts=kwargs.get("use_residual_experts", False),
                              residual_expert_indices=residual_expert_indices,
                              residual_hidden_dim=kwargs.get("residual_expert_hidden_dim", 32)).to(kwargs['device'])
    if kwargs.get("use_pathway_mechanism_residual", False):
        classifier.pathway_expert = PathwayMechanismExpert(
            bank=kwargs["pathway_mechanism_bank"],
            drug_num=len(drug),
            beta=kwargs.get("beta_pathway_residual", 0.05),
            mode=kwargs.get("pathway_residual_mode", "linear"),
            hidden_dim=kwargs.get("pathway_residual_hidden_dim", 16),
            dropout=kwargs.get("drop", 0.1),
        ).to(kwargs["device"])
        print(
            "Pathway mechanism residual enabled: "
            f"mode={kwargs.get('pathway_residual_mode', 'linear')}, "
            f"beta={kwargs.get('beta_pathway_residual', 0.05)}"
        )
    predictor = ConnectNetwork(encoder, classifier, noise_flag=False).to(kwargs['device'])
    privileged_teacher = None
    privileged_distill_projector = None
    if kwargs.get("use_privileged_distillation", False):
        privileged_teacher = train_privileged_teacher(
            train_dataloader=train_dataloader,
            drug=drug,
            node_x=node_x.to(kwargs["device"]),
            edge_index=edge_index.to(kwargs["device"]),
            **kwargs,
        )
        if kwargs.get("privileged_distill_loss", "mse") in {"projected_mse", "projected_cosine", "contrastive"}:
            hidden_dim = kwargs.get("privileged_projector_hidden_dim", kwargs["latent_dim"])
            privileged_distill_projector = nn.Sequential(
                nn.Linear(kwargs["latent_dim"], hidden_dim),
                nn.SELU(),
                nn.Linear(hidden_dim, kwargs["latent_dim"]),
            ).to(kwargs["device"])
    
    trainable_params = list(predictor.parameters())
    if privileged_distill_projector is not None:
        trainable_params += list(privileged_distill_projector.parameters())
    cl_optimizer = torch.optim.AdamW(trainable_params, lr=kwargs['lr'])
    classifier_loss = nn.BCEWithLogitsLoss(reduction='none') #Filter itself
    print("\n================Pre-training for drug response classifier================")
    best_auc = 0
    best_auc_by_drug = {name: np.nan for name in drug}
    reliability_lambda_by_drug = None
    reliability_warmup_epochs = int(kwargs.get("distill_reliability_warmup_epochs", 50))
    if kwargs.get("use_reliability_weighted_distill", False):
        reliability_lambda_by_drug = torch.zeros(len(drug), dtype=torch.float32, device=kwargs["device"])
    for epoch in range(int(kwargs['train_num_epochs'])):
        train_loss = 0
        # Training    
        predictor.train()
        cl_optimizer.zero_grad()
        for step, batch in enumerate(train_dataloader):
            loss = multi_classifier_train_step(model=predictor,
                                        node_x=node_x,
                                        edge_index=edge_index,
                                        batch=batch,
                                        device=kwargs['device'],
                                        optimizer=cl_optimizer,
                                        loss_fn=classifier_loss,
                                        lambda_pairwise_auc=kwargs.get("lambda_pairwise_auc", 0.0),
                                        use_mog_graph=kwargs.get("use_mog_graph", False),
                                        lambda_mog_graph=kwargs.get("lambda_mog_graph", 0.0),
                                        mog_edge_index=kwargs.get("mog_edge_index"),
                                        mog_edge_weight=kwargs.get("mog_edge_weight"),
                                        privileged_teacher=privileged_teacher,
                                        privileged_teacher_bank=kwargs.get("privileged_teacher_bank"),
                                        lambda_privileged_distill=kwargs.get("lambda_privileged_distill", 0.0),
                                        privileged_distill_loss=kwargs.get("privileged_distill_loss", "mse"),
                                        privileged_distill_temperature=kwargs.get("privileged_distill_temperature", 2.0),
                                        privileged_distill_projector=privileged_distill_projector,
                                        privileged_distill_lambda_by_drug=reliability_lambda_by_drug,
                                        pathway_residual_l1=kwargs.get("pathway_residual_l1", 0.0))
            train_loss += loss.cpu().detach().item()
        if (epoch+1) % 50 == 0:
            print('classification training epoch = {}'.format(epoch+1))
            print('training loss : {:.4f}'.format(train_loss))
        # Evaluating
        predictor.eval()
        metrics, valid_loss = eval_epoch(model=predictor,
                                    node_x=node_x,
                                    edge_index=edge_index,
                                    loader=val_dataloader,
                                    loss_fn=classifier_loss,
                                    device=kwargs['device'])
        if epoch % 50 == 0:
            print('validating loss : {:.4f}'.format(valid_loss))
            print('validation avg (GDSC) metrics (auc,aupr,f1,acc): {}'.format(np.around(metrics.mean(axis=1), 4)))
        if (
            kwargs.get("use_reliability_weighted_distill", False)
            and privileged_teacher is not None
            and kwargs.get("privileged_teacher_bank") is not None
            and (epoch + 1) == reliability_warmup_epochs
        ):
            if kwargs.get("distill_reliability_source", "source_val") != "source_val":
                raise ValueError("Only source_val reliability is supported")
            reliability_lambda_by_drug, _ = compute_source_val_distill_reliability(
                predictor=predictor,
                teacher=privileged_teacher,
                val_dataloader=val_dataloader,
                bank=kwargs.get("privileged_teacher_bank"),
                drug=drug,
                node_x=node_x.to(kwargs["device"]),
                edge_index=edge_index.to(kwargs["device"]),
                device=kwargs["device"],
                metric=kwargs.get("distill_reliability_metric", "combined"),
                base_lambda=kwargs.get("lambda_privileged_distill_base", kwargs.get("lambda_privileged_distill", 0.001)),
                min_reliability=kwargs.get("distill_min_reliability", 0.0),
                fold=kwargs.get("fold", -1),
                params_str=kwargs.get("params_str", "privileged"),
                save_weights=kwargs.get("distill_save_drug_weights", False),
            )
            
        if metrics[0].mean() > best_auc:
            predictor_state = predictor.decoder.state_dict()
            torch.save(predictor_state, os.path.join(kwargs['model_save_folder'], 'predictor.pt'))
            if kwargs.get("fold") is not None:
                torch.save(
                    predictor_state,
                    os.path.join(kwargs['model_save_folder'], f"predictor_fold{kwargs['fold']}.pt"),
                )
            best_auc = metrics[0].mean()
            best_auc_by_drug = {
                name: float(metrics[0][idx]) if idx < len(metrics[0]) else np.nan
                for idx, name in enumerate(drug)
            }
    
    classifier.source_val_auc_by_drug = best_auc_by_drug
    return predictor.decoder
