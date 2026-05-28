# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import pandas as pd
from copy import deepcopy
from collections import defaultdict
from models import AdversarialNetwork
import torch.nn as nn
from myloss import Adversarial_loss, InfoMax_loss, SoftInfoMax_loss
from myloss import masked_pairwise_auc_loss
from myloss import response_conditional_coral_loss
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, auc, precision_recall_curve
from itertools import cycle
import config
from utility import classification_metric, edge_extract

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


def auprc(y_true, y_score):
    lr_precision, lr_recall, _ = precision_recall_curve(y_true=y_true, y_score=y_score)
    return auc(lr_recall, lr_precision)

def multi_eval_epoch(model, loader, node_x, edge_index, drug, device):
    model.eval()
    total_loss = 0
    alpha = 0
    y_true, y_pred, y_mask = [], [], []
    auc_list, aupr_list, acc_list, f1_list = [], [], [], []
    for batch in loader:
        x, y, mask = batch[0], batch[1], batch[2]
        x = move_batch_x(x, device)
        y = y.to(device)
        mask = mask.to(device)
        mask = (mask > 0)
        with torch.no_grad():
            _, yp, _ = model(x, alpha, node_x, edge_index)
            loss_mat = nn.BCEWithLogitsLoss()(yp, y.double())
            loss_mat = torch.where(
                mask, loss_mat,
                torch.zeros(loss_mat.shape).to(device).to(loss_mat.dtype))
            loss = torch.sum(loss_mat) / torch.sum(mask)
            total_loss += loss
            y_true += y.cpu().detach().numpy().tolist()
            y_pred += yp.cpu().detach().numpy().tolist()
            y_mask += mask.cpu().detach().numpy().tolist()
              
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_mask = np.array(y_mask)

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
    
    all_results=[auc_list, aupr_list, acc_list, f1_list]
    
    return total_loss/len(loader), np.array(all_results), y_true, y_pred, y_mask


def _rcca_ramp_weight(epoch, start_epoch, ramp_epochs):
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch - start_epoch + 1) / float(ramp_epochs))


def _update_ema_model(ema_model, model, decay=0.99):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def _save_rcca_group_stats(params_str, rows):
    if not rows:
        return
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)
    group_cols = ["epoch", "fold", "drug"]
    value_cols = ["n_source_high", "n_source_low", "n_target_high", "n_target_low", "rcca_loss_d"]
    df = df.groupby(group_cols, as_index=False)[value_cols].mean()
    ordered = group_cols + value_cols
    path = os.path.join("results", f"{params_str}_rcca_group_stats.csv")
    df[ordered].to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def training(encoder, classifier, s_dataloader, t_dataloader, drug, prototype, params_str, **kwargs):
    use_rcca = kwargs.get("use_rcca", False)
    # The released TransDRP call passed len(drug) into this slot; because
    # AdversarialNetwork checks "fix_source == True", that did not freeze the
    # encoder. Keep the encoder trainable for faithful reproduction and for
    # RCCA/CORAL gradients.
    da_network = AdversarialNetwork(encoder, classifier, fix_source=False).to(kwargs['device'])
    optimizer = torch.optim.AdamW(da_network.parameters(), lr=kwargs['lr'])
    LossFunc_domain = nn.BCEWithLogitsLoss()
    LossFunc_class = nn.BCEWithLogitsLoss(reduction='none')
    best_loss_sum = np.inf

    node_x = torch.from_numpy(config.drug_feat.astype('float32'))
    node_x = node_x.to(kwargs['device'])
    edge_index = edge_extract(config.label_graph)
    edge_index = torch.from_numpy(edge_index.astype('int'))
    edge_index = edge_index.to(kwargs['device'])
    if kwargs.get("use_soft_la", False):
        contrastive_criterion = SoftInfoMax_loss(
            da_network.encoder.output_layer[0].in_features,
            kwargs["phenotype_graph"],
        )
    else:
        contrastive_criterion = InfoMax_loss(da_network.encoder.output_layer[0].in_features)

    ema_network = None
    if use_rcca and kwargs.get("rcca_use_ema_teacher", False):
        ema_network = deepcopy(da_network).to(kwargs['device'])
        ema_network.eval()
        for param in ema_network.parameters():
            param.requires_grad = False

    rcca_stats_rows = []
    print("\n============Domain adaptation for TCGA data================")
    for epoch in range(int(kwargs['uda_num_epochs'])):
        return_loss_sum = 0
        len_loader = min(len(s_dataloader), len(t_dataloader))
        da_network.train(True)
        optimizer.zero_grad()
        # Begining domain training
        for i, batch in enumerate(zip(t_dataloader, cycle(s_dataloader))):
            # Domain adapation loss
            p = float(i + epoch * len_loader) / int(kwargs['uda_num_epochs']) / len_loader
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            s_x = move_batch_x(batch[1][0], kwargs['device'])
            s_y = batch[1][1].to(kwargs['device'])
            s_mask = batch[1][2].to(kwargs['device'])
            t_x = move_batch_x(batch[0][0], kwargs['device'])
            alpha_forward = 0.0 if use_rcca else alpha
            domain_s, s_yp, s_feat = da_network(s_x, alpha_forward, node_x, edge_index)
            domain_t, t_yp, t_feat = da_network(t_x, alpha_forward, node_x, edge_index)
            if use_rcca:
                if ema_network is not None:
                    with torch.no_grad():
                        _, t_group_logits, _ = ema_network(t_x, 0.0, node_x, edge_index)
                else:
                    t_group_logits = t_yp.detach()
                transfer_loss, batch_rcca_stats = response_conditional_coral_loss(
                    h_source=s_feat,
                    logits_source=s_yp,
                    y_source=s_y,
                    m_source=s_mask,
                    h_target=t_feat,
                    logits_target=t_group_logits,
                    top_pos_frac=kwargs.get("rcca_top_pos_frac", 0.1),
                    bottom_neg_frac=kwargs.get("rcca_bottom_neg_frac", 0.3),
                    min_group_size=kwargs.get("rcca_min_group_size", 8),
                    drug_names=drug,
                    return_stats=True,
                )
                ramp = _rcca_ramp_weight(
                    epoch,
                    kwargs.get("rcca_start_epoch", 30),
                    kwargs.get("rcca_ramp_epochs", 50),
                )
                transfer_weight = kwargs.get("lambda_rcca", 0.01) * ramp
                for row in batch_rcca_stats:
                    row = dict(row)
                    row["epoch"] = epoch + 1
                    row["fold"] = kwargs.get("fold", -1)
                    rcca_stats_rows.append(row)
            else:
                transfer_loss = Adversarial_loss(domain_s, domain_t, LossFunc_domain)
                transfer_weight = kwargs['alph']
            
            # Multi-label (drug) classification loss
            loss_mat = LossFunc_class(s_yp, s_y.double())
            loss_mat = torch.where(s_mask>0, loss_mat,
                                   torch.zeros(loss_mat.shape).to(kwargs['device']))
            classifier_loss = torch.sum(loss_mat) / torch.sum(s_mask)
            if kwargs.get("lambda_pairwise_auc", 0.0) > 0:
                classifier_loss = classifier_loss + kwargs["lambda_pairwise_auc"] * masked_pairwise_auc_loss(s_yp, s_y, s_mask)
            if (
                kwargs.get("pathway_residual_l1", 0.0) > 0
                and hasattr(da_network.classifier, "pathway_expert")
                and da_network.classifier.pathway_expert is not None
            ):
                classifier_loss = classifier_loss + kwargs["pathway_residual_l1"] * da_network.classifier.pathway_expert.l1_penalty()
            
            # Contrastive learning loss for tissue alignment
            s_type = batch[1][3].to(kwargs['device'])
            t_type = batch[0][3].to(kwargs['device'])
            contrastive_loss = contrastive_criterion(s_feat, t_feat, s_type, t_type, prototype)
            
            # Returns the total loss
            total_loss = transfer_weight*transfer_loss + kwargs['beta']*contrastive_loss + \
                         (1-kwargs['alph']-kwargs['alph'])*classifier_loss
            total_loss.backward()
            optimizer.step()
            if ema_network is not None:
                _update_ema_model(ema_network, da_network)
            return_loss_sum += total_loss.cpu().detach().item()
        
        if (best_loss_sum > return_loss_sum):
            best_loss_sum = return_loss_sum
            da_state = da_network.state_dict()
            torch.save(da_state, os.path.join(kwargs['model_save_folder'], 'AdversarialNetwork.pt'))
            if kwargs.get("fold") is not None:
                torch.save(
                    da_state,
                    os.path.join(kwargs['model_save_folder'], f"AdversarialNetwork_fold{kwargs['fold']}.pt"),
                )
            
        if (epoch+1) % 50 == 0:
            print('Domain adapation training epoch = {}'.format(epoch+1))
            print('Domain adapation loss : {:.4f}'.format(return_loss_sum/len_loader))
    
    da_network.load_state_dict(torch.load(os.path.join(kwargs['model_save_folder'], 'AdversarialNetwork.pt')))   
    if use_rcca:
        _save_rcca_group_stats(params_str, rcca_stats_rows)
    
    return da_network


def testing(model, t_dataloader, drug, device):
    model.train(False)  
    node_x = torch.from_numpy(config.drug_feat.astype('float32'))
    node_x = node_x.to(device)  
    edge_index = edge_extract(config.label_graph)
    edge_index = torch.from_numpy(edge_index.astype('int'))
    edge_index = edge_index.to(device)
    test_loss, results, y_true, y_pred, y_mask = multi_eval_epoch(model=model,
                                          loader=t_dataloader, 
                                          node_x=node_x,
                                          edge_index=edge_index,
                                          drug=drug,
                                          device=device) 

    return test_loss, results, y_true, y_pred, y_mask
