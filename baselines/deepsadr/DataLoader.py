import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS
from torch_geometric.data import Data, Batch
from ogb.utils import smiles2graph
from torch.utils.data import Dataset, DataLoader
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import precision_recall_curve, auc
from ogb.utils.features import (
    allowable_features,
    atom_to_feature_vector,
    bond_to_feature_vector,
    atom_feature_vector_to_dict,
    bond_feature_vector_to_dict,
)


def smiles_to_graph(mol, skip):
    # mol = Chem.MolFromSmiles(mol)
    if mol is None:  # 无效SMILES处理
        return None

    # 原子特征（这里使用6维简化特征）
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append(atom_to_feature_vector(atom))

    # 边索引（键）
    edges = [[], []]
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges[0].append(i)
        edges[1].append(j)  # 无向图需双向
        edges[0].append(j)
        edges[1].append(i)  # 无向图需双向

    # 节点特征
    x = atom_features

    # 可选：边特征（如键类型）
    edge_attr = []
    for bond in mol.GetBonds():
        # 边特征 (3维)
        bond_feat = bond_to_feature_vector(bond)
        edge_attr.append(bond_feat)
        edge_attr.append(bond_feat)  # 双向
    # edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    num_nodes = len(x)
    edge_index = np.array(edges)

    # 创建邻接矩阵
    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    adj_matrix[edge_index[0], edge_index[1]] = 1

    # 计算RWSE
    rwse = compute_rwse(adj_matrix, skip)

    return x, edges, edge_attr, rwse


def compute_rwse(adj_matrix: np.ndarray, L: int = 10) -> np.ndarray:
    """
    计算单个图的随机游走结构编码(RWSE)

    参数:
        adj_matrix (np.ndarray): 图的邻接矩阵 (N x N)
        L (int): 随机游走的最大步长

    返回:
        np.ndarray: RWSE位置编码矩阵 (N x L)
    """
    # 添加自环避免孤立节点问题
    np.fill_diagonal(adj_matrix, 1)

    # 计算度矩阵
    deg = np.sum(adj_matrix, axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0
    D_inv_sqrt = np.diag(deg_inv_sqrt)

    # 计算归一化邻接矩阵
    A_hat = D_inv_sqrt @ adj_matrix @ D_inv_sqrt

    # 计算随机游走概率矩阵
    RW = np.eye(adj_matrix.shape[0])  # 从单位矩阵开始
    rwse_list = [np.diag(RW).copy()]  # 存储每一步的对角线元素

    # 迭代计算L步
    for _ in range(L - 1):
        RW = RW @ A_hat
        rwse_list.append(np.diag(RW).copy())

    # 组合结果 (N x L)
    return np.stack(rwse_list, axis=1)
