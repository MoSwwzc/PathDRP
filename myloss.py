# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from utility import uniform
import config
device = config.CUDA_ID

def Adversarial_loss(domain_s, domain_t, BCEloss):
    # Initialize the pseudo-labels of the domain confrontation
    domain_labels = torch.cat((domain_s, domain_t), dim=0) 
    bs_s = domain_s.size(0)
    bs_t = domain_t.size(0)
    target_labels = torch.from_numpy(np.array([[0]]*bs_s + [[1]]*bs_t).astype('float32')).to(device)
    domain_loss = BCEloss(domain_labels, target_labels) 
    
    return domain_loss


def masked_pairwise_auc_loss(logits, labels, mask):
    """Pairwise ranking loss over observed positive/negative source labels."""
    losses = []
    for drug_idx in range(logits.shape[1]):
        observed = mask[:, drug_idx] > 0
        if observed.sum() < 2:
            continue
        y = labels[observed, drug_idx]
        scores = logits[observed, drug_idx]
        pos = scores[y > 0.5]
        neg = scores[y <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        diff = pos.view(-1, 1) - neg.view(1, -1)
        losses.append(torch.nn.functional.softplus(-diff).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def coral_loss(source, target):
    """CORAL loss between source and target feature batches."""
    if source.size(0) < 2 or target.size(0) < 2:
        return source.sum() * 0.0 + target.sum() * 0.0

    def cov(x):
        x = x - x.mean(dim=0, keepdim=True)
        return x.t().matmul(x) / max(x.size(0) - 1, 1)

    cov_s = cov(source)
    cov_t = cov(target)
    dim = max(source.size(1), 1)
    return (cov_s - cov_t).pow(2).sum() / (4.0 * dim * dim)


def response_conditional_coral_loss(
    h_source,
    logits_source,
    y_source,
    m_source,
    h_target,
    logits_target,
    top_pos_frac=0.1,
    bottom_neg_frac=0.3,
    min_group_size=8,
    drug_names=None,
    return_stats=False,
):
    """
    Response-conditional CORAL using source labels and target predictions only.

    Target groups are pseudo-response groups from model predictions. The
    min_group_size acts as a lower bound on selected target group size so the
    default batch size still gives usable covariance estimates.
    """
    losses = []
    stats = []
    n_drugs = logits_source.shape[1]
    n_target = logits_target.shape[0]
    if drug_names is None:
        drug_names = [str(i) for i in range(n_drugs)]

    top_n = int(np.ceil(float(top_pos_frac) * n_target))
    low_n = int(np.ceil(float(bottom_neg_frac) * n_target))
    top_n = min(n_target, max(int(min_group_size), top_n))
    low_n = min(n_target, max(int(min_group_size), low_n))

    for drug_idx in range(n_drugs):
        observed = m_source[:, drug_idx] > 0
        source_high = observed & (y_source[:, drug_idx] > 0.5)
        source_low = observed & (y_source[:, drug_idx] <= 0.5)
        t_scores = logits_target[:, drug_idx]
        high_target_idx = torch.topk(t_scores, k=top_n, largest=True).indices if top_n > 0 else None
        low_target_idx = torch.topk(t_scores, k=low_n, largest=False).indices if low_n > 0 else None
        n_source_high = int(source_high.sum().detach().cpu().item())
        n_source_low = int(source_low.sum().detach().cpu().item())
        n_target_high = int(top_n)
        n_target_low = int(low_n)
        valid = (
            n_source_high >= min_group_size
            and n_source_low >= min_group_size
            and n_target_high >= min_group_size
            and n_target_low >= min_group_size
        )
        if valid:
            loss_high = coral_loss(h_source[source_high], h_target[high_target_idx])
            loss_low = coral_loss(h_source[source_low], h_target[low_target_idx])
            drug_loss = loss_high + loss_low
            losses.append(drug_loss)
            loss_value = float(drug_loss.detach().cpu().item())
        else:
            loss_value = 0.0
        stats.append({
            "drug": drug_names[drug_idx] if drug_idx < len(drug_names) else str(drug_idx),
            "n_source_high": n_source_high,
            "n_source_low": n_source_low,
            "n_target_high": n_target_high,
            "n_target_low": n_target_low,
            "rcca_loss_d": loss_value,
        })

    if losses:
        loss = torch.stack(losses).mean()
    else:
        loss = h_source.sum() * 0.0 + h_target.sum() * 0.0
    if return_stats:
        return loss, stats
    return loss


class InfoMax_loss(nn.Module):
    def __init__(self, hidden_dim, EPS = 1e-8):
        super(InfoMax_loss,self).__init__()
        self.EPS = EPS
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.reset_parameters()
        
    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        uniform(self.hidden_dim, self.weight)
    
    def discriminate(self, z, summary, sigmoid: bool = True):
        """computes the probability scores assigned to this patch(z)-summary pair.
        Args:
            z (torch.Tensor): The latent space os samples.
            summary (torch.Tensor): The summary vector.
            sigmoid (bool, optional): If set to :obj:`False`, does not apply
                the logistic sigmoid function to the output.
        """
        #summary = summary.t() if summary.dim() > 1 else summary
        z = torch.unsqueeze(z, dim = 1)
        summary = torch.unsqueeze(summary, dim = -1)
        #value = torch.matmul(z, torch.matmul(self.weight.to(device), summary))
        value = torch.matmul(z, summary)
        value = value.squeeze()
        mask = torch.where(value != 0.0)[0]

        return torch.sigmoid(value[mask]) if sigmoid else value[mask]
    
    def process(self, data_type, p_key, p_value):
        summary = []
        for i in data_type:
            idx = torch.where(p_key == i)
            if (len(idx[0]) != 0):
                summary.append(p_value[idx[0]])
            else:
                summary.append(torch.zeros(1, self.hidden_dim).to(device))
                
        return torch.cat(summary, dim = 0)
    
    def forward(self, s_feat, t_feat, s_type, t_type, prototype):
        """Computes the mutual information maximization objective"""
        batch_s = next(iter(prototype[0]))
        batch_t = next(iter(prototype[1]))
        # Extract the anchor (source) prototypes 
        pos_summary_t = self.process(t_type, batch_s[0].to(device), batch_s[1].to(device))
        neg_summary_t = self.process(t_type, batch_t[0].to(device), batch_t[1].to(device))
        # Extract the anchor (target) prototypes
        # pos_summary_s = self.process(s_type, batch_t[0].to(device), batch_t[1].to(device))
        # neg_summary_s = self.process(s_type, batch_s[0].to(device), batch_s[1].to(device))
        # Compute the contrastive loss of InfoMax
        pos_loss_t = -torch.log(self.discriminate(t_feat, pos_summary_t, sigmoid=True) + self.EPS).mean()
        neg_loss_t = -torch.log(1-self.discriminate(t_feat, neg_summary_t, sigmoid=True) + self.EPS).mean()

        # pos_loss_s = -torch.log(self.discriminate(s_feat, pos_summary_s, sigmoid=True) + self.EPS).mean()
        # neg_loss_s = -torch.log(1-self.discriminate(s_feat, neg_summary_s, sigmoid=True) + self.EPS).mean()

        return (pos_loss_t + neg_loss_t)/2 #+ (pos_loss_s + neg_loss_s)/2


class SoftInfoMax_loss(InfoMax_loss):
    def __init__(self, hidden_dim, phenotype_graph, EPS=1e-8):
        super(SoftInfoMax_loss, self).__init__(hidden_dim=hidden_dim, EPS=EPS)
        self.phenotype_graph = torch.as_tensor(phenotype_graph, dtype=torch.float32)

    def soft_process(self, data_type, p_key, p_value):
        graph = self.phenotype_graph.to(device)
        p_key = p_key.to(device).long()
        p_value = p_value.to(device)
        summary = []
        for item in data_type:
            type_id = int(item.detach().cpu().item())
            if type_id >= graph.shape[0]:
                summary.append(torch.zeros(1, self.hidden_dim).to(device))
                continue
            valid = p_key < graph.shape[1]
            if valid.sum() == 0:
                summary.append(torch.zeros(1, self.hidden_dim).to(device))
                continue
            keys = p_key[valid]
            values = p_value[valid]
            weights = graph[type_id, keys]
            denom = weights.sum()
            if denom <= self.EPS:
                hard = torch.where(keys == type_id)[0]
                if hard.numel() > 0:
                    weights = torch.zeros_like(weights)
                    weights[hard[0]] = 1.0
                    denom = 1.0
                else:
                    weights = torch.ones_like(weights)
                    denom = weights.sum()
            weights = weights / (denom + self.EPS)
            summary.append(torch.sum(weights.view(-1, 1) * values, dim=0, keepdim=True))
        return torch.cat(summary, dim=0)

    def forward(self, s_feat, t_feat, s_type, t_type, prototype):
        batch_s = next(iter(prototype[0]))
        batch_t = next(iter(prototype[1]))
        pos_summary_t = self.soft_process(t_type, batch_s[0], batch_s[1])
        neg_summary_t = self.process(t_type, batch_t[0].to(device), batch_t[1].to(device))
        pos_loss_t = -torch.log(self.discriminate(t_feat, pos_summary_t, sigmoid=True) + self.EPS).mean()
        neg_loss_t = -torch.log(1-self.discriminate(t_feat, neg_summary_t, sigmoid=True) + self.EPS).mean()
        return (pos_loss_t + neg_loss_t) / 2
