import gzip
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs, Chem
from rdkit.Chem import MACCSkeys, AllChem
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import TensorDataset, DataLoader, Dataset
from operator import itemgetter
import config
from copy import deepcopy

pd.set_option('future.no_silent_downcasting', True)

DEFAULT_ITEROMICS_DIR = Path("/media/4T2/zc/data1111111/CCLE_DATASET_S13-S26")
DEFAULT_ITEROMICS_SAMPLE_INFO = Path(
    "/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/origindata/ccle_sample_info.csv"
)


def _read_optional_omics_table(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


def _clean_omics_values(values):
    values = np.asarray(values, dtype=np.float32)
    if np.isnan(values).all():
        return None
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class OmicsTensorDataset(Dataset):
    """TensorDataset-compatible wrapper with optional source omics modalities."""

    def __init__(self, rna, *targets, sample_ids=None, omics_lookup=None, modality_dims=None):
        self.rna = torch.as_tensor(rna, dtype=torch.float32)
        self.targets = [torch.as_tensor(item) for item in targets]
        self.sample_ids = [str(item) for item in sample_ids] if sample_ids is not None else [str(i) for i in range(len(self.rna))]
        self.omics_lookup = omics_lookup or {}
        self.modality_dims = modality_dims or {
            "rna": int(self.rna.shape[1]),
            "mut": 0,
            "cnv": 0,
        }

    def __len__(self):
        return self.rna.shape[0]

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        modalities = {"rna": self.rna[index], "mut": None, "cnv": None}
        sample_omics = self.omics_lookup.get(sample_id, {})
        for modality in ("mut", "cnv"):
            values = sample_omics.get(modality)
            if values is not None:
                modalities[modality] = torch.as_tensor(values, dtype=torch.float32)
        return (modalities, *[target[index] for target in self.targets])


def omics_tensor_collate_fn(batch):
    modalities = {}
    for modality in ("rna", "mut", "cnv"):
        tensors = [item[0][modality] for item in batch]
        present = torch.tensor([tensor is not None for tensor in tensors], dtype=torch.bool)
        if not bool(present.any()):
            modalities[modality] = {"data": None, "mask": present}
            continue
        dim = next(int(tensor.numel()) for tensor in tensors if tensor is not None)
        dtype = next(tensor.dtype for tensor in tensors if tensor is not None)
        data = torch.zeros((len(batch), dim), dtype=dtype)
        for idx, tensor in enumerate(tensors):
            if tensor is not None:
                data[idx] = tensor.reshape(-1)
        modalities[modality] = {"data": data, "mask": present}
    collated = [modalities]
    n_extra = len(batch[0]) - 1
    for extra_idx in range(n_extra):
        collated.append(torch.stack([item[extra_idx + 1] for item in batch], dim=0))
    return tuple(collated)


def build_iteromics_source_lookup(sample_ids, omics_dir=DEFAULT_ITEROMICS_DIR,
                                  sample_info_path=DEFAULT_ITEROMICS_SAMPLE_INFO):
    """Map DepMap source IDs to optional CCLE mutation/CNV vectors."""
    sample_ids = [str(item) for item in sample_ids]
    omics_dir = Path(omics_dir)
    sample_info_path = Path(sample_info_path)
    sample_info = pd.read_csv(sample_info_path)
    depmap_to_ccle = dict(zip(sample_info["DepMap_ID"].astype(str), sample_info["CCLE_Name"].astype(str)))
    tables = {
        "mut": _read_optional_omics_table(omics_dir / "Table_S17_CCLE_Mutation.csv"),
        "cnv": _read_optional_omics_table(omics_dir / "Table_S18_CCLE_Copy_number_variation.csv"),
    }
    lookup = {}
    paired_counts = {"mut": 0, "cnv": 0}
    for depmap_id in sample_ids:
        ccle_name = depmap_to_ccle.get(depmap_id)
        per_sample = {}
        if ccle_name is not None:
            for modality, table in tables.items():
                if ccle_name in table.index:
                    values = _clean_omics_values(table.loc[ccle_name].values)
                    if values is not None:
                        per_sample[modality] = values
                        paired_counts[modality] += 1
        lookup[depmap_id] = per_sample
    modality_dims = {
        "mut": int(tables["mut"].shape[1]),
        "cnv": int(tables["cnv"].shape[1]),
    }
    stats = {
        "n_source_samples": len(sample_ids),
        "n_mut_available": paired_counts["mut"],
        "n_cnv_available": paired_counts["cnv"],
    }
    return lookup, modality_dims, stats


def make_omics_dataset(features_df, *targets, source_omics_lookup=None,
                       source_modality_dims=None, target_rna_only=False):
    sample_ids = list(features_df.index.astype(str))
    rna = features_df.drop(columns="Tissue", errors="ignore").values.astype("float32")
    if target_rna_only:
        lookup = {}
        modality_dims = {"rna": int(rna.shape[1]), "mut": source_modality_dims.get("mut", 0), "cnv": source_modality_dims.get("cnv", 0)}
    else:
        lookup = source_omics_lookup or {}
        modality_dims = {"rna": int(rna.shape[1]), "mut": source_modality_dims.get("mut", 0), "cnv": source_modality_dims.get("cnv", 0)}
    return OmicsTensorDataset(
        rna,
        *targets,
        sample_ids=sample_ids,
        omics_lookup=lookup,
        modality_dims=modality_dims,
    )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)

def build_tissue_map(ccle_tissue_type, tcga_tissue_type):
    tissue_order = getattr(config, "tissue_order", None)
    all_tissues = list(dict.fromkeys(list(ccle_tissue_type) + list(tcga_tissue_type)))
    if tissue_order is None:
        # Do not use set iteration here. Its order depends on Python hash
        # randomization and changes the SPG/InfoMax tissue ids across runs.
        tissue_order = sorted(all_tissues)
    else:
        missing = [name for name in all_tissues if name not in tissue_order]
        if missing:
            raise ValueError(f"tissue_order is missing tissues: {missing}")
        tissue_order = [name for name in tissue_order if name in all_tissues]
    return dict(zip(tissue_order, list(range(len(tissue_order)))))

def str_collate(batch):
    return np.array(batch)

def get_unlabeled_dataloaders(gex_features_df, seed, test_ratio, batch_size,
                              use_iterative_omics_encoder=False,
                              iteromics_omics_dir=DEFAULT_ITEROMICS_DIR,
                              iteromics_sample_info_path=DEFAULT_ITEROMICS_SAMPLE_INFO):
    """CCLE as source domain, TCGA as target domain"""
    set_seed(seed)
    ccle_sample_info_df = pd.read_csv(config.ccle_sample_file, index_col=0)
    with gzip.open(config.tcga_sample_file) as f:
        tcga_sample_info_df = pd.read_csv(f, sep='\t', index_col=0)
    tcga_samples = tcga_sample_info_df.index.intersection(gex_features_df.index)
    ccle_samples = gex_features_df.index.difference(tcga_samples)
    tcga_sample_info_df = tcga_sample_info_df.loc[tcga_samples]
    ccle_sample_info_df = ccle_sample_info_df.loc[ccle_samples.intersection(ccle_sample_info_df.index)]
    tcga_df = gex_features_df.loc[tcga_samples]
    ccle_df = gex_features_df.loc[ccle_samples]
    
    #ensuring that samples can be 'train-test' separately according to the tissue type
    excluded_ccle_samples = []
    excluded_ccle_samples.extend(ccle_df.index.difference(ccle_sample_info_df.index))
    excluded_ccle_diseases = ccle_sample_info_df.OncotreePrimaryDisease.value_counts()[
        ccle_sample_info_df.OncotreePrimaryDisease.value_counts() < 2].index
    excluded_ccle_samples.extend(
        ccle_sample_info_df[ccle_sample_info_df.OncotreePrimaryDisease.isin(excluded_ccle_diseases)].index)

    to_split_ccle_df = ccle_df[~ccle_df.index.isin(excluded_ccle_samples)]
    train_ccle_df, test_ccle_df = train_test_split(to_split_ccle_df, test_size=test_ratio,
                                                   stratify=ccle_sample_info_df.loc[to_split_ccle_df.index].OncotreePrimaryDisease, random_state=seed)
    ccle_df = pd.concat([train_ccle_df, ccle_df.loc[excluded_ccle_samples]])
    
    train_tcga_df, test_tcga_df = train_test_split(tcga_df, test_size=test_ratio,
                                                   stratify=tcga_sample_info_df['_primary_disease'], random_state=seed)
    #Build a mapping dictionary for all tissue types
    ccle_tissue_type = list(ccle_df.Tissue.value_counts().index)
    tcga_tissue_type = list(tcga_df.Tissue.value_counts().index)
    config.tissue_map = build_tissue_map(ccle_tissue_type, tcga_tissue_type)

    #Construct the tensor dataset
    train_tcga_tissue = torch.from_numpy(np.array(itemgetter(*tcga_df.Tissue)(config.tissue_map)))
    train_ccle_tissue = torch.from_numpy(np.array(itemgetter(*ccle_df.Tissue)(config.tissue_map)))
    test_tcga_tissue = torch.from_numpy(np.array(itemgetter(*test_tcga_df.Tissue)(config.tissue_map)))
    test_ccle_tissue = torch.from_numpy(np.array(itemgetter(*test_ccle_df.Tissue)(config.tissue_map)))

    collate_fn = None
    if use_iterative_omics_encoder:
        source_lookup, source_dims, source_stats = build_iteromics_source_lookup(
            ccle_df.index,
            omics_dir=iteromics_omics_dir,
            sample_info_path=iteromics_sample_info_path,
        )
        print("Iterative omics source availability:", source_stats)
        train_ccle_dataset = make_omics_dataset(
            ccle_df, train_ccle_tissue,
            source_omics_lookup=source_lookup,
            source_modality_dims=source_dims,
        )
        test_ccle_lookup, _, _ = build_iteromics_source_lookup(
            test_ccle_df.index,
            omics_dir=iteromics_omics_dir,
            sample_info_path=iteromics_sample_info_path,
        )
        test_ccle_dateset = make_omics_dataset(
            test_ccle_df, test_ccle_tissue,
            source_omics_lookup=test_ccle_lookup,
            source_modality_dims=source_dims,
        )
        train_tcga_dataset = make_omics_dataset(
            tcga_df, train_tcga_tissue,
            source_modality_dims=source_dims,
            target_rna_only=True,
        )
        test_tcga_dateset = make_omics_dataset(
            test_tcga_df, test_tcga_tissue,
            source_modality_dims=source_dims,
            target_rna_only=True,
        )
        collate_fn = omics_tensor_collate_fn
    else:
        train_tcga_dataset = TensorDataset(torch.from_numpy(tcga_df.drop(columns='Tissue').values.astype('float32')),
                                           train_tcga_tissue)
        train_ccle_dataset = TensorDataset(torch.from_numpy(ccle_df.drop(columns='Tissue').values.astype('float32')),
                                           train_ccle_tissue)
        test_tcga_dateset = TensorDataset(torch.from_numpy(test_tcga_df.drop(columns='Tissue').values.astype('float32')),
                                          test_tcga_tissue)
        test_ccle_dateset = TensorDataset(torch.from_numpy(test_ccle_df.drop(columns='Tissue').values.astype('float32')),
                                          test_ccle_tissue)

    train_tcga_dataloader = DataLoader(train_tcga_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_tcga_dataloader = DataLoader(test_tcga_dateset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    train_ccle_dataloader = DataLoader(train_ccle_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_ccle_dataloader = DataLoader(test_ccle_dateset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return (train_ccle_dataloader, test_ccle_dataloader), (train_tcga_dataloader, test_tcga_dataloader)


def get_ccle_multi_labeled_dataloader(gex_features_df, batch_size, drug, seed, measurement,
                                      threshold_gdsc, threshold_label, n_splits=5,
                                      use_iterative_omics_encoder=False,
                                      iteromics_omics_dir=DEFAULT_ITEROMICS_DIR,
                                      iteromics_sample_info_path=DEFAULT_ITEROMICS_SAMPLE_INFO):
    drugs_to_keep = [item.lower() for item in drug]
    gex_features_df = gex_features_df.drop(columns='Tissue')
    # read file
    gdsc1_response = pd.read_csv(config.gdsc_target_file1)
    gdsc2_response = pd.read_csv(config.gdsc_target_file2)

    # filter data columns, only get three columns COSMIC_ID, DRUG_NAME and measurement(IC50,AUC,RMSE,Z_SCORE)
    gdsc1_sensitivity_df = gdsc1_response[['COSMIC_ID', 'DRUG_NAME', measurement]]
    gdsc2_sensitivity_df = gdsc2_response[['COSMIC_ID', 'DRUG_NAME', measurement]]
    gdsc1_sensitivity_df.loc[:, 'DRUG_NAME'] = gdsc1_sensitivity_df['DRUG_NAME'].str.lower()
    gdsc2_sensitivity_df.loc[:, 'DRUG_NAME'] = gdsc2_sensitivity_df['DRUG_NAME'].str.lower()

    # filter drugs
    gdsc1_sensitivity_df = gdsc1_sensitivity_df.loc[gdsc1_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]
    gdsc2_sensitivity_df = gdsc2_sensitivity_df.loc[gdsc2_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]

    gdsc1_target_df = gdsc1_sensitivity_df.groupby(['COSMIC_ID', 'DRUG_NAME']).mean()
    gdsc2_target_df = gdsc2_sensitivity_df.groupby(['COSMIC_ID', 'DRUG_NAME']).mean()

    # Delete the duplicates in gdsc1_target_df and gdsc2_target_df
    gdsc1_target_df = gdsc1_target_df.loc[gdsc1_target_df.index.difference(gdsc2_target_df.index)]
    gdsc_target_df = pd.concat([gdsc1_target_df, gdsc2_target_df])
    # Take the "COSMIC_ID" as the new row index and take the "DRUG_NAME" as the column index
    target_df = gdsc_target_df.reset_index().pivot_table(values=measurement, index='COSMIC_ID', columns='DRUG_NAME')

    # read ccle sample info, get the "COSMICID" column
    ccle_sample_info = pd.read_csv(config.ccle_sample_file, index_col=1)
    ccle_sample_info = ccle_sample_info.loc[ccle_sample_info.index.dropna()]
    ccle_sample_info.index = ccle_sample_info.index.astype('int')

    # read gdsc sample info, get the "COSMIC identifier" column
    gdsc_sample_info = pd.read_csv(config.gdsc_sample_file, header=0, index_col=1)
    gdsc_sample_info = gdsc_sample_info.loc[gdsc_sample_info.index.dropna()]
    gdsc_sample_info.index = gdsc_sample_info.index.astype('int')

    # inner join with index
    gdsc_sample_mapping = gdsc_sample_info.merge(ccle_sample_info, left_index=True, right_index=True, 
                                                 how='inner')[['ModelID']]
    # the index is the COSMIC_ID and the value is the DepMap_ID
    gdsc_sample_mapping_dict = gdsc_sample_mapping.to_dict()['ModelID']
    
    # change the data index, the final index is the DepMap_ID. Values with no mapping relationship are set to NaN.
    target_df.index = target_df.index.map(gdsc_sample_mapping_dict)
    target_df = target_df.loc[target_df.index.dropna()]
    ccle_target_df = target_df[drugs_to_keep]
    ccle_labeled_samples = gex_features_df.index.intersection(ccle_target_df.index)
    
    # Get the tissue type for each sample
    tmp = ccle_sample_info.set_index("ModelID")
    samples = tmp.loc[ccle_labeled_samples]
    tissues = np.array(itemgetter(*samples.Tissue)(config.tissue_map))
    
    # According to the set of threshold, label the data
    ccle_labels = ccle_target_df.loc[ccle_labeled_samples]
    masked_labels = (~np.array(ccle_labels.isnull())).astype(int)
    if threshold_gdsc is None:
        threshold_gdsc = list(ccle_labels.mean(axis=0))
    
    for i in range(len(ccle_labels)):
        for j in range(len(drugs_to_keep)):
            if np.isnan(ccle_labels.iloc[i, j]):
                ccle_labels.iloc[i, j] = 0
            else:                     
                # ccle_labels.iloc[i, j] = (ccle_labels.iloc[i, j] < threshold_gdsc[j]).astype(int) 
                ccle_labels.iloc[i, j] = (ccle_labels.iloc[i, j] < threshold_gdsc).astype(int)  
    ccle_labeled_feature_df = gex_features_df.loc[ccle_labeled_samples]  
    source_omics_lookup = None
    source_modality_dims = {"mut": 0, "cnv": 0}
    collate_fn = None
    if use_iterative_omics_encoder:
        source_omics_lookup, source_modality_dims, source_stats = build_iteromics_source_lookup(
            ccle_labeled_feature_df.index,
            omics_dir=iteromics_omics_dir,
            sample_info_path=iteromics_sample_info_path,
        )
        print("Iterative labeled source omics availability:", source_stats)
        collate_fn = omics_tensor_collate_fn
    
    '''Init label graph (sample occurence smiliarty)''' 
    label_graph = np.eye(len(drugs_to_keep), dtype=float)
    drug_id_map = dict()
    for idx, item in enumerate(drugs_to_keep):
        drug_id_map[item] = idx
    
    for idx, item in enumerate(drugs_to_keep):
        occurence_dict = dict()
        for i in range(len(ccle_labels)):
            if ccle_labels.iloc[i,idx] == 1:
                for j in range(len(ccle_labels.iloc[i])):
                    if j == idx:
                        continue
                    if ccle_labels.iloc[i,j] == 1:
                        if drugs_to_keep[j] in occurence_dict.keys():
                            occurence_dict[drugs_to_keep[j]] = occurence_dict[drugs_to_keep[j]] + 1
                        else:
                            occurence_dict[drugs_to_keep[j]] = 1
        occurence_rank = sorted(occurence_dict.items(), key=lambda x: x[1], reverse=True)
        for i in range(len(occurence_rank)):
            label_graph[idx][drug_id_map[occurence_rank[i][0]]] = occurence_rank[i][1]
            
    row, col = np.diag_indices_from(label_graph)
    label_graph[row, col] = np.array(ccle_labels.sum().values.tolist())
    for idx_col in range(label_graph.shape[1]):
        normalizer = np.sum(label_graph[:, idx_col])
        label_graph[:, idx_col] = label_graph[:, idx_col] * 1.0 / normalizer
    print("Normalizered Label Graph============================================================")
    config.label_graph = label_graph - np.diag(np.diag(label_graph))
    config.label_graph = (config.label_graph >= threshold_label).astype(int)
    print(config.label_graph) 

    # Node feature setting of label graph
    SMILES = pd.read_csv(config.gdsc_drugs, header=0, index_col=0)
    SMILES.index = SMILES.index.map(str.lower)
    mol_list = [Chem.MolFromSmiles(x) for x in list(SMILES.loc[drugs_to_keep]['Isosmiles'])]
    #fp_list = np.array([MACCSkeys.GenMACCSKeys(x) for x in mol_list])
    fp_list = np.array([Chem.RDKFingerprint(x, fpSize=64) for x in mol_list])
    config.drug_feat = fp_list

    # check the processed data
    assert all(ccle_labels.index == ccle_labeled_feature_df.index)

    kfold = KFold(n_splits=n_splits, random_state=seed, shuffle=True)
    source_indices = np.arange(len(ccle_labeled_feature_df))
    for train_index, test_index in kfold.split(ccle_labeled_feature_df.values, ccle_labels.values):
        train_labeled_ccle_df, test_labeled_ccle_df, = ccle_labeled_feature_df.values[train_index], \
                                                       ccle_labeled_feature_df.values[test_index]
        train_ccle_labels, test_ccle_labels = ccle_labels.values[train_index], ccle_labels.values[test_index]
        train_ccle_mask, test_ccle_mask = masked_labels[train_index], masked_labels[test_index]
        train_ccle_tissue, test_ccle_tissue = tissues[train_index], tissues[test_index]
        train_ccle_indices, test_ccle_indices = source_indices[train_index], source_indices[test_index]

        if use_iterative_omics_encoder:
            train_labeled_feature_df = ccle_labeled_feature_df.iloc[train_index]
            test_labeled_feature_df = ccle_labeled_feature_df.iloc[test_index]
            train_labeled_ccle_dateset = make_omics_dataset(
                train_labeled_feature_df,
                torch.from_numpy(train_ccle_labels.astype('float32')),
                torch.from_numpy(train_ccle_mask.astype('float32')),
                torch.from_numpy(train_ccle_tissue),
                torch.from_numpy(train_ccle_indices.astype('int64')),
                source_omics_lookup=source_omics_lookup,
                source_modality_dims=source_modality_dims,
            )
            test_labeled_ccle_df = make_omics_dataset(
                test_labeled_feature_df,
                torch.from_numpy(test_ccle_labels.astype('float32')),
                torch.from_numpy(test_ccle_mask.astype('float32')),
                torch.from_numpy(test_ccle_tissue),
                torch.from_numpy(test_ccle_indices.astype('int64')),
                source_omics_lookup=source_omics_lookup,
                source_modality_dims=source_modality_dims,
            )
        else:
            train_labeled_ccle_dateset = TensorDataset(
                torch.from_numpy(train_labeled_ccle_df.astype('float32')),
                torch.from_numpy(train_ccle_labels.astype('float32')),
                torch.from_numpy(train_ccle_mask.astype('float32')),
                torch.from_numpy(train_ccle_tissue),
                torch.from_numpy(train_ccle_indices.astype('int64')))
                
            test_labeled_ccle_df = TensorDataset(
                torch.from_numpy(test_labeled_ccle_df.astype('float32')),
                torch.from_numpy(test_ccle_labels.astype('float32')),
                torch.from_numpy(test_ccle_mask.astype('float32')),
                torch.from_numpy(test_ccle_tissue),
                torch.from_numpy(test_ccle_indices.astype('int64')))

        train_labeled_ccle_dataloader = DataLoader(train_labeled_ccle_dateset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_labeled_ccle_dataloader = DataLoader(test_labeled_ccle_df, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        yield train_labeled_ccle_dataloader, test_labeled_ccle_dataloader

def get_tcga_multi_labeled_dataloaders(gex_features_df, drug, batch_size,
                                       use_iterative_omics_encoder=False,
                                       source_modality_dims=None):
    # Filter by beginning string "TCGA"
    tcga_gex_feature_df = gex_features_df.loc[gex_features_df.index.str.startswith('TCGA')]
    tcga_gex_feature_df = tcga_gex_feature_df.drop(columns='Tissue')
    # Take the first 12 characters of the original string as the new data id.
    tcga_gex_feature_df.index = tcga_gex_feature_df.index.map(lambda x: x[:12])
    # Group by the new id and get the average of each column as the features.
    tcga_gex_feature_df = tcga_gex_feature_df.groupby(level=0).mean()
    # TCGA label preprocessing
    tcga_labeled_df = pd.read_csv(config.tcga_multi_label_file, header=0, index_col=0)
    intersection_index = tcga_gex_feature_df.index.intersection(tcga_labeled_df.index)
    sample_tissue = np.array(itemgetter(*tcga_labeled_df.Cancer)(config.tissue_map))
    
    tcga_labeled_df = tcga_labeled_df.drop(columns='Cancer').loc[intersection_index] 
    tcga_labeled_df = tcga_labeled_df[drug]
    tcga_labeled_gex_feature_df = tcga_gex_feature_df.loc[intersection_index]
    masked_labels = (~np.array(tcga_labeled_df.isnull())).astype(int)
    print("number of non-NA labels: {}".format(np.sum(masked_labels)))
    # Binarize labels  
    Binarize={'Complete Response':1.0, 'Partial Response':0.0, 'Clinical Progressive Disease':0.0,
              'Stable Disease':0.0, np.nan:-1.0}
    
    tcga_labeled_df = tcga_labeled_df.replace(Binarize, regex=False)
    # Dataloading
    if use_iterative_omics_encoder:
        tcga_features_with_tissue = tcga_labeled_gex_feature_df.copy()
        tcga_features_with_tissue["Tissue"] = tcga_labeled_df.index.map(lambda _: "Target")
        tcga_data = make_omics_dataset(
            tcga_features_with_tissue,
            torch.from_numpy(tcga_labeled_df.values.astype('float32')),
            torch.from_numpy(masked_labels.astype('float32')),
            torch.from_numpy(sample_tissue),
            source_modality_dims=source_modality_dims or {"mut": 0, "cnv": 0},
            target_rna_only=True,
        )
        tcga_dataloader = DataLoader(tcga_data, batch_size=batch_size, shuffle=False, collate_fn=omics_tensor_collate_fn)
    else:
        tcga_data = TensorDataset(torch.from_numpy(tcga_labeled_gex_feature_df.values.astype('float32')), 
                      torch.from_numpy(tcga_labeled_df.values.astype('float32')),
                      torch.from_numpy(masked_labels.astype('float32')),
                      torch.from_numpy(sample_tissue))
        tcga_dataloader = DataLoader(tcga_data, batch_size=batch_size, shuffle=False)
    
    return tcga_dataloader


def get_multi_labeled_dataloader(gex_features_df, drug, seed, batch_size, ccle_measurement,
                                 threshold_gdsc, threshold_label, n_splits=5,
                                 use_iterative_omics_encoder=False,
                                 iteromics_omics_dir=DEFAULT_ITEROMICS_DIR,
                                 iteromics_sample_info_path=DEFAULT_ITEROMICS_SAMPLE_INFO,
                                 source_modality_dims=None):
    tcga_labeled_dataloader = get_tcga_multi_labeled_dataloaders(gex_features_df=gex_features_df,                                                   
                                                                 drug=drug, batch_size=batch_size,
                                                                 use_iterative_omics_encoder=use_iterative_omics_encoder,
                                                                 source_modality_dims=source_modality_dims)
    
    ccle_labeled_dataloader = get_ccle_multi_labeled_dataloader(gex_features_df=gex_features_df,
                                                                batch_size=batch_size,
                                                                drug=drug, seed=seed,
                                                                measurement=ccle_measurement,
                                                                threshold_gdsc=threshold_gdsc,
                                                                threshold_label=threshold_label,
                                                                n_splits=n_splits,
                                                                use_iterative_omics_encoder=use_iterative_omics_encoder,
                                                                iteromics_omics_dir=iteromics_omics_dir,
                                                                iteromics_sample_info_path=iteromics_sample_info_path)
    
    for train_labeled_ccle_dataloader, test_labeled_ccle_dataloader in ccle_labeled_dataloader:
        yield train_labeled_ccle_dataloader, test_labeled_ccle_dataloader, tcga_labeled_dataloader
