import sys  
import pandas as pd
import torch
import json
import os
import argparse
import itertools
import dataload
import config
import pretraining, classifier, finetuning
from phenotype_graph import build_phenotype_graph
from mog_graph import build_source_mog_graph, load_source_labeled_samples
from spg_confidence import build_confidence_weighted_spg_graph
from privileged_distill import build_gdsc_privileged_bank
from pathway_mechanism import build_pathway_mechanism_bank, append_pathway_residual_contribution
from copy import deepcopy
from utility import set_seed_all
import time
import numpy as np
import warnings
from torch_geometric.nn.inits import reset, uniform

def wrap_params(training_params, type='unlabeled'):
    aux_dict = {k: v for k, v in training_params.items() if k not in ['unlabeled', 'labeled']}
    aux_dict.update(**training_params[type])
    return aux_dict

def make_dir(new_folder_name):
    if not os.path.exists(new_folder_name):
        os.makedirs(new_folder_name)

def dict_to_str(d):
    return "_".join(["_".join([k, str(v)]) for k, v in d.items()])

def parse_int_list(value):
    return [int(item.strip()) for item in value.split(',') if item.strip()]

def parse_name_list(value):
    return [item.strip() for item in value.split(',') if item.strip()]

def load_tissue_order(path):
    df = pd.read_csv(path, index_col=0)
    return list(df.index)

def append_csv(path, df):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

def main(args, drug, params_dict):
    start_time = time.time()
    device = config.CUDA_ID
    set_seed_all(args.seed, deterministic=args.deterministic)
    if args.tissue_order_csv:
        config.tissue_order = load_tissue_order(args.tissue_order_csv)
    # Load mix gene expressions for both ~9000 tcga and ~1000 cell line
    gex_features_df = pd.read_csv(config.gex_feature_file, index_col=0)
    # Load traning params
    with open(os.path.join('train_params.json'), 'r') as f:
        training_params = json.load(f)
    training_params['unlabeled'].update(params_dict)
    training_params['labeled'].update(params_dict)
    if args.classifier_epochs is not None:
        training_params['labeled']['train_num_epochs'] = args.classifier_epochs
    param_str = dict_to_str(params_dict)
    if args.experiment_suffix:
        param_str = f"{param_str}_{args.experiment_suffix}"
    model_save_folder = os.path.join('model_save')
    make_dir("results")
    for diagnostic_suffix in [
        "rcca_group_stats",
        "spg_confidence_weights",
        "mog_graph_stats",
        "mog_graph_edges",
        "privileged_teacher_stats",
        "distill_reliability_weights",
        "pathway_signature",
        "pathway_top_pathways",
        "pathway_residual_contribution",
    ]:
        diagnostic_path = os.path.join("results", f"{param_str}_{diagnostic_suffix}.csv")
        if os.path.exists(diagnostic_path):
            os.remove(diagnostic_path)
    use_soft_la = args.use_soft_la or args.use_confidence_weighted_spg

    training_params.update({'device': device, 
                            'input_dim': gex_features_df.shape[1]-1, 
                            'model_save_folder': os.path.join(model_save_folder, param_str),
                            'retrain_flag': args.retrain_flag, 
                            'norm_flag': args.norm_flag,
                            'alph': args.alph,
                            'beta': args.beta,
                            'lambda_pairwise_auc': args.lambda_pairwise_auc,
                            'use_residual_experts': args.use_residual_experts,
                            'residual_expert_drugs': parse_name_list(args.residual_expert_drugs),
                            'residual_expert_hidden_dim': args.residual_expert_hidden_dim,
                            'use_soft_la': use_soft_la,
                            'use_mog_graph': args.use_mog_graph,
                            'lambda_mog_graph': args.lambda_mog_graph,
                            'use_rcca': args.use_rcca,
                            'lambda_rcca': args.lambda_rcca,
                            'rcca_top_pos_frac': args.rcca_top_pos_frac,
                            'rcca_bottom_neg_frac': args.rcca_bottom_neg_frac,
                            'rcca_min_group_size': args.rcca_min_group_size,
                            'rcca_start_epoch': args.rcca_start_epoch,
                            'rcca_ramp_epochs': args.rcca_ramp_epochs,
                            'rcca_use_ema_teacher': args.rcca_use_ema_teacher,
                            'use_iterative_omics_encoder': args.use_iterative_omics_encoder,
                            'iteromics_latent_tokens': args.iteromics_latent_tokens,
                            'iteromics_num_heads': args.iteromics_num_heads,
                            'iteromics_dropout': args.iteromics_dropout,
                            'use_privileged_distillation': args.use_privileged_distillation,
                            'lambda_privileged_distill': args.lambda_privileged_distill,
                            'privileged_distill_loss': args.privileged_distill_loss,
                            'privileged_distill_temperature': args.privileged_distill_temperature,
                            'privileged_projector_hidden_dim': args.privileged_projector_hidden_dim,
                            'privileged_teacher_epochs': args.privileged_teacher_epochs,
                            'privileged_teacher_lr': args.privileged_teacher_lr,
                            'privileged_teacher_weight_decay': args.privileged_teacher_weight_decay,
                            'privileged_teacher_pairwise_lambda': args.privileged_teacher_pairwise_lambda,
                            'privileged_teacher_latent_tokens': args.privileged_teacher_latent_tokens,
                            'privileged_teacher_num_heads': args.privileged_teacher_num_heads,
                            'use_reliability_weighted_distill': args.use_reliability_weighted_distill,
                            'distill_reliability_source': args.distill_reliability_source,
                            'distill_reliability_metric': args.distill_reliability_metric,
                            'lambda_privileged_distill_base': args.lambda_privileged_distill_base,
                            'distill_min_reliability': args.distill_min_reliability,
                            'distill_save_drug_weights': args.distill_save_drug_weights,
                            'distill_reliability_warmup_epochs': args.distill_reliability_warmup_epochs,
                            'use_pathway_mechanism_residual': args.use_pathway_mechanism_residual,
                            'beta_pathway_residual': args.beta_pathway_residual,
                            'pathway_residual_mode': args.pathway_residual_mode,
                            'pathway_residual_l1': args.pathway_residual_l1,
                            'pathway_residual_hidden_dim': args.pathway_residual_hidden_dim})
    
    make_dir(training_params['model_save_folder'])
    
    # Data construction for the pre-training
    s_dataloaders, t_dataloaders = dataload.get_unlabeled_dataloaders(gex_features_df=gex_features_df,                                            
                                                                    seed=args.seed,
                                                                    test_ratio=0.25,
                                                                    batch_size=training_params['unlabeled']['batch_size'],
                                                                    use_iterative_omics_encoder=args.use_iterative_omics_encoder,
                                                                    iteromics_omics_dir=args.iteromics_omics_dir,
                                                                    iteromics_sample_info_path=args.iteromics_sample_info_path)
    if args.use_iterative_omics_encoder:
        training_params["omics_input_dims"] = s_dataloaders[0].dataset.modality_dims
        print("IterativeOmicsEncoder input dims:", training_params["omics_input_dims"])
    if args.use_privileged_distillation:
        privileged_bank, privileged_stats = build_gdsc_privileged_bank(
            gex_features_df=gex_features_df,
            drug=drug,
            measurement=args.measurement,
            omics_dir=args.privileged_omics_dir,
        )
        training_params["privileged_teacher_bank"] = privileged_bank
        privileged_stats.insert(0, "param_str", param_str)
        privileged_stats.to_csv(os.path.join("results", f"{param_str}_privileged_bank_stats.csv"), index=False)
        print("Privileged GDSC teacher bank:", privileged_stats.iloc[0].to_dict())
    if args.use_pathway_mechanism_residual:
        pathway_bank = build_pathway_mechanism_bank(
            gex_features_df=gex_features_df,
            drug=drug,
            measurement=args.measurement,
            threshold_gdsc=args.thres_g,
            gmt_path=args.pathway_residual_gmt_path,
            top_k=args.pathway_top_k,
            signature_method=args.pathway_signature_method,
            min_overlap=args.pathway_min_gene_overlap,
        )
        training_params["pathway_mechanism_bank"] = pathway_bank
        signature_df = pathway_bank["signature_df"].copy()
        top_pathways_df = pathway_bank["top_pathways_df"].copy()
        signature_df.insert(0, "param_str", param_str)
        top_pathways_df.insert(0, "param_str", param_str)
        signature_df.to_csv(os.path.join("results", f"{param_str}_pathway_signature.csv"), index=False)
        top_pathways_df.to_csv(os.path.join("results", f"{param_str}_pathway_top_pathways.csv"), index=False)
        print(
            "Pathway mechanism bank enabled:",
            {
                "n_source_samples": pathway_bank["n_source_samples"],
                "n_pathways": pathway_bank["n_pathways"],
                "top_k": args.pathway_top_k,
                "method": args.pathway_signature_method,
            },
        )
    if args.use_mog_graph:
        source_sample_ids = load_source_labeled_samples(
            gex_features_df=gex_features_df,
            drug=drug,
            measurement=args.measurement,
        )
        mog_edge_index, mog_edge_weight, mog_stats_df, mog_edges_df = build_source_mog_graph(
            source_sample_ids=source_sample_ids,
            modalities=args.mog_graph_modalities,
            k=args.mog_graph_k,
            omics_dir=args.mog_omics_dir,
            sample_info_path=args.mog_sample_info_path,
        )
        training_params["mog_edge_index"] = mog_edge_index
        training_params["mog_edge_weight"] = mog_edge_weight
        mog_stats_df.insert(0, "param_str", param_str)
        mog_stats_df.insert(1, "lambda_mog_graph", args.lambda_mog_graph)
        mog_stats_df.to_csv(os.path.join("results", f"{param_str}_mog_graph_stats.csv"), index=False)
        mog_edges_df.to_csv(os.path.join("results", f"{param_str}_mog_graph_edges.csv"), index=False)
        print("MOG graph enabled:", mog_stats_df.iloc[0].to_dict())

    phenotype_graph = None
    phenotype_graph_df = None
    phenotype_graph_agreement = None
    if use_soft_la:
        phenotype_graph, phenotype_graph_df = build_phenotype_graph(
            gex_features_df=gex_features_df,
            tissue_map=config.tissue_map,
            graph_source=args.phenotype_graph_source,
            gmt_path=args.phenotype_gmt_path,
            pathway_domain=args.phenotype_pathway_domain,
            pathway_weight=args.phenotype_pathway_weight,
            semantic_weight=args.phenotype_semantic_weight,
            top_k=args.phenotype_top_k,
            threshold=args.phenotype_threshold,
            min_overlap=args.phenotype_min_gene_overlap,
        )
        if args.use_confidence_weighted_spg and args.spg_confidence_mode == "graph_confidence":
            pathway_graph, _ = build_phenotype_graph(
                gex_features_df=gex_features_df,
                tissue_map=config.tissue_map,
                graph_source="pathway",
                gmt_path=args.phenotype_gmt_path,
                pathway_domain=args.phenotype_pathway_domain,
                top_k=args.phenotype_top_k,
                threshold=args.phenotype_threshold,
                min_overlap=args.phenotype_min_gene_overlap,
            )
            semantic_graph, _ = build_phenotype_graph(
                gex_features_df=gex_features_df,
                tissue_map=config.tissue_map,
                graph_source="semantic",
                gmt_path=args.phenotype_gmt_path,
                pathway_domain=args.phenotype_pathway_domain,
                top_k=args.phenotype_top_k,
                threshold=args.phenotype_threshold,
                min_overlap=args.phenotype_min_gene_overlap,
            )
            phenotype_graph_agreement = np.clip(1.0 - np.abs(pathway_graph - semantic_graph), 0.0, 1.0)
        if args.phenotype_soft_mix < 1.0 and not args.use_confidence_weighted_spg:
            eye = np.eye(phenotype_graph.shape[0], dtype=np.float32)
            phenotype_graph = (1.0 - args.phenotype_soft_mix) * eye + args.phenotype_soft_mix * phenotype_graph
            phenotype_graph_df = pd.DataFrame(
                phenotype_graph,
                index=phenotype_graph_df.index,
                columns=phenotype_graph_df.columns,
            )
        training_params["phenotype_graph"] = phenotype_graph
        training_params["phenotype_base_graph"] = phenotype_graph
        training_params["phenotype_graph_agreement"] = phenotype_graph_agreement
        training_params["phenotype_tissue_names"] = list(phenotype_graph_df.index)
        phenotype_graph_df.to_csv(os.path.join("results", f"{param_str}_phenotype_graph.csv"))
        print("Soft phenotype graph enabled:", args.phenotype_graph_source)
        print("Phenotype graph shape:", phenotype_graph_df.shape)
        print("Phenotype graph row-sum range: {:.4f}-{:.4f}".format(
            phenotype_graph_df.sum(axis=1).min(),
            phenotype_graph_df.sum(axis=1).max()))

    # Start pretraining, obtain shared encoder
    encoder = pretraining.training(s_dataloaders=s_dataloaders,
                                   t_dataloaders=t_dataloaders,
                                   **wrap_params(training_params, type='unlabeled'))
    
    type_prototypes = pretraining.get_prototype(s_dataloaders=s_dataloaders,
                                   t_dataloaders=t_dataloaders,
                                   encoder=encoder,
                                   device=training_params['device'])
    
    # Data construction for the fine-tuning
    labeled_dataloader = dataload.get_multi_labeled_dataloader(gex_features_df=gex_features_df,
                                                            seed=args.seed,
                                                            batch_size=training_params['labeled']['batch_size'],
                                                            drug=drug,
                                                            ccle_measurement=args.measurement,
                                                            threshold_gdsc=args.thres_g,
                                                            threshold_label=args.thres_s,
                                                            n_splits=args.n,
                                                            use_iterative_omics_encoder=args.use_iterative_omics_encoder,
                                                            iteromics_omics_dir=args.iteromics_omics_dir,
                                                            iteromics_sample_info_path=args.iteromics_sample_info_path,
                                                            source_modality_dims=training_params.get("omics_input_dims")) 
    # start finetuning, obtain UDA predictor
    fold = 0
    all_results = []
    for train_labeled_ccle, test_labeled_ccle, labeled_tcga in labeled_dataloader:
        print('\n################ Dataset Fold: {} ################'.format(fold))
        ft_encoder = deepcopy(encoder)
        print('================Drugs:================\n', drug)
        # Initial training of the multi-label (drug) predictor
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictor = classifier.multi_training(encoder=ft_encoder,
                                                train_dataloader=train_labeled_ccle,
                                                val_dataloader=test_labeled_ccle,
                                                drug=drug,
                                                fold=fold,
                                                params_str=param_str,
                                                **wrap_params(training_params, type='labeled'))
            # Store the best GDSC drug response predictor
            predictor.load_state_dict(torch.load(os.path.join(model_save_folder, param_str, 'predictor.pt')))
            if args.use_pathway_mechanism_residual:
                append_pathway_residual_contribution(
                    predictor,
                    test_labeled_ccle,
                    drug=drug,
                    device=training_params["device"],
                    params_str=param_str,
                    fold=fold,
                    domain="source_val",
                )
            fold_training_params = training_params
            if args.use_confidence_weighted_spg:
                fold_graph, spg_weights_df = build_confidence_weighted_spg_graph(
                    base_graph=training_params["phenotype_base_graph"],
                    tissue_names=training_params["phenotype_tissue_names"],
                    drug_names=drug,
                    train_dataloader=train_labeled_ccle,
                    mode=args.spg_confidence_mode,
                    gamma=args.phenotype_soft_mix,
                    min_category_size=args.spg_min_category_size,
                    label_threshold=args.spg_label_threshold,
                    gamma_min=args.spg_gamma_min,
                    gamma_max=args.spg_gamma_max,
                    graph_agreement=training_params.get("phenotype_graph_agreement"),
                    source_val_auc_by_drug=getattr(predictor, "source_val_auc_by_drug", None),
                    fold=fold,
                )
                fold_training_params = deepcopy(training_params)
                fold_training_params["phenotype_graph"] = fold_graph
                append_csv(os.path.join("results", f"{param_str}_spg_confidence_weights.csv"), spg_weights_df)
                pd.DataFrame(
                    fold_graph,
                    index=training_params["phenotype_tissue_names"],
                    columns=training_params["phenotype_tissue_names"],
                ).to_csv(os.path.join("results", f"{param_str}_fold{fold}_phenotype_graph.csv"))
            
            # Domain adversarial training for the TCGA dataset
            network = finetuning.training(encoder=ft_encoder,
                                            classifier=predictor,
                                            s_dataloader=train_labeled_ccle,
                                            t_dataloader=labeled_tcga,
                                            drug=drug,
                                            prototype=type_prototypes, 
                                            params_str=param_str,
                                            fold=fold,
                                            **wrap_params(fold_training_params, type='labeled'))
            
            # Transfer drug response prediction for TCGA dataset   
            print("\n================Transfer testing for TCGA data================")   
            test_loss, results, y_true, y_pred, y_mask = finetuning.testing(model=network,
                                            t_dataloader=labeled_tcga,
                                            drug=drug,
                                            device=training_params['device'])
            print('testing loss : {:.4f}'.format(test_loss))
            print('test-avg (TCGA) metrics (auc,aupr,f1,acc): {}'.format(np.around(results.mean(axis=1), 4)))   
            if args.use_pathway_mechanism_residual:
                append_pathway_residual_contribution(
                    network,
                    labeled_tcga,
                    drug=drug,
                    device=training_params["device"],
                    params_str=param_str,
                    fold=fold,
                    domain="target",
                )
            # sample_save_folder = os.path.join('results', 'fold-'+str(fold), 'samples', param_str)
            # make_dir(sample_save_folder) 
            # np.save(os.path.join(sample_save_folder, 'y_true.npy'), y_true)
            # np.save(os.path.join(sample_save_folder, 'y_pred.npy'), y_pred)
            # np.save(os.path.join(sample_save_folder, 'y_mask.npy'), y_mask) 
        """
        from utility import classification_metric, edge_extract
        device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
        node_x = torch.from_numpy(config.drug_feat.astype('float32'))
        node_x = node_x.to(device)
        edge_index = edge_extract(config.label_graph)
        edge_index = torch.from_numpy(edge_index.astype('int'))
        edge_index = edge_index.to(device)
        s_all, t_all = [], []
        s_types, t_types = [], []
        for i, batch in enumerate(train_labeled_ccle):
            s_ty = batch[3].to(device)
            s_x = batch[0].to(device)
            _, _, s_feat = network(s_x, 0, node_x, edge_index)
            s_all.append(s_feat)
            s_types.append(s_ty)
        for i, batch in enumerate(test_labeled_ccle):
            s_ty = batch[3].to(device)
            s_x = batch[0].to(device)
            _, _, s_feat = network(s_x, 0, node_x, edge_index)
            s_all.append(s_feat)
            s_types.append(s_ty)
        for i, batch in enumerate(labeled_tcga):
            t_ty = batch[3].to(device)
            t_x = batch[0].to(device)
            _, _, t_feat = network(t_x, 0, node_x, edge_index)
            t_all.append(t_feat)
            t_types.append(t_ty)
        s_all=torch.cat(s_all, dim=0); s_types=torch.cat(s_types, dim=0) 
        t_all=torch.cat(t_all, dim=0); t_types=torch.cat(t_types, dim=0)
        np.save('s_all.npy',s_all.cpu().detach().numpy())
        np.save('t_all.npy',t_all.cpu().detach().numpy())
        np.save('s_types.npy',s_types.cpu().detach().numpy())
        np.save('t_types.npy',t_types.cpu().detach().numpy())
        """

        results = pd.DataFrame(results)
        results.columns = drug; results.index = ['auc','aupr','f1','acc']
        task_save_folder = os.path.join('results', 'fold-'+str(fold))
        make_dir(task_save_folder)
        file_name = os.path.join(task_save_folder, param_str)
        with open(f'{file_name}.csv', 'w') as f:
            results.to_csv(f)      
        fold = fold+1
        all_results.append(results)
        
    # Calculate the average result of 5-CV    
    avg_result = np.mean(np.array(all_results), 0)  
    avg_result = pd.DataFrame(avg_result)
    avg_result.columns = drug; avg_result.index = ['auc','aupr','f1','acc']
    file_name = os.path.join('results', param_str)
    with open(f'{file_name}.csv', 'w') as f:
        avg_result.to_csv(f)      
    
    # Computer the model running time   
    elapsed = time.time() - start_time
    print('9-drug elapsed time: ', round(elapsed, 4)/5)    

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Pretraining and Fine_tuning')
    parser.add_argument('--metric', dest='metric', nargs='?', default='auroc', choices=['auroc', 'auprc'])
    parser.add_argument('--measurement', dest='measurement', nargs='?', default='Z_SCORE', choices=['Z_SCORE', 'LN_IC50', 'AUC'])
    parser.add_argument('--thres_gdsc', dest='thres_g', nargs='?', type=float, default=0.0)
    parser.add_argument('--thres_label', dest='thres_s', nargs='?', type=float, default=0.1)
    parser.add_argument('--n', dest='n', nargs='?', type=int, default=5)
    parser.add_argument('--alph', dest='alph', nargs='?', type=float, default=0.2, help='Coefficient of transfer loss')
    parser.add_argument('--beta', dest='beta', nargs='?', type=float, default=0.3, help='Coefficient of contrastive loss')
    parser.add_argument('--lambda_pairwise_auc', type=float, default=0.0,
                        help='Weight for source-domain pairwise AUC ranking loss')
    parser.add_argument('--use_residual_experts', action='store_true',
                        help='Add per-drug residual experts to the GraphMLP decoder')
    parser.add_argument('--residual_expert_drugs', type=str, default='Doxorubicin,Docetaxel',
                        help='Comma-separated drug names that receive residual experts')
    parser.add_argument('--residual_expert_hidden_dim', type=int, default=32)
    parser.add_argument('--experiment_suffix', type=str, default='',
                        help='Suffix appended to result/model folders for ablations')
    parser.add_argument('--pretrain_epochs', type=str, default='100,200,300',
                        help='Comma-separated pretrain epoch values for the parameter grid')
    parser.add_argument('--uda_epochs', type=str, default='300,400,500',
                        help='Comma-separated UDA epoch values for the parameter grid')
    parser.add_argument('--classifier_epochs', type=int, default=None,
                        help='Override labeled source classifier epochs for quick ablations')
    parser.add_argument('--cuda_id', type=str, default=None,
                        help='Override config.CUDA_ID, e.g. cuda:0 or cuda:1')
    parser.add_argument('--seed', type=int, default=2024,
                        help='Random seed used for model initialization and data splits')
    parser.add_argument('--deterministic', action='store_true',
                        help='Use deterministic torch/cuDNN settings where available')
    parser.add_argument('--tissue_order_csv', type=str, default='',
                        help='CSV whose row index fixes tissue id order, e.g. a saved phenotype graph')
    parser.add_argument('--use_soft_la', action='store_true',
                        help='Use semantic/pathway graph soft local alignment instead of hard phenotype LA')
    parser.add_argument('--phenotype_graph_source', type=str, default='fusion',
                        choices=['pathway', 'semantic', 'fusion', 'identity'])
    parser.add_argument('--phenotype_gmt_path', type=str,
                        default='/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/gene_sets/h.all.v2026.1.Hs.symbols.gmt')
    parser.add_argument('--phenotype_pathway_domain', type=str, default='target',
                        choices=['source', 'target', 'all'])
    parser.add_argument('--phenotype_pathway_weight', type=float, default=0.5)
    parser.add_argument('--phenotype_semantic_weight', type=float, default=0.5)
    parser.add_argument('--phenotype_top_k', type=int, default=5)
    parser.add_argument('--phenotype_threshold', type=float, default=0.0)
    parser.add_argument('--phenotype_min_gene_overlap', type=int, default=3)
    parser.add_argument('--phenotype_soft_mix', type=float, default=1.0,
                        help='Residual mixing weight: W_final=(1-mix)*I+mix*W_graph')
    parser.add_argument('--use_mog_graph', action='store_true',
                        help='Use source-only CCLE multi-omics KNN graph regularization')
    parser.add_argument('--lambda_mog_graph', type=float, default=0.001)
    parser.add_argument('--mog_graph_k', type=int, default=10)
    parser.add_argument('--mog_graph_modalities', type=str, default='expression,cnv,mutation,methylation')
    parser.add_argument('--mog_omics_dir', type=str,
                        default='/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/omicsdata/CCLE_DATASET_S13-S26')
    parser.add_argument('--mog_sample_info_path', type=str,
                        default='/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/origindata/ccle_sample_info.csv')
    parser.add_argument('--use_rcca', action='store_true',
                        help='Use response-conditional CORAL instead of global GRL')
    parser.add_argument('--lambda_rcca', type=float, default=0.01)
    parser.add_argument('--rcca_top_pos_frac', type=float, default=0.1)
    parser.add_argument('--rcca_bottom_neg_frac', type=float, default=0.3)
    parser.add_argument('--rcca_min_group_size', type=int, default=8)
    parser.add_argument('--rcca_start_epoch', type=int, default=30)
    parser.add_argument('--rcca_ramp_epochs', type=int, default=50)
    parser.add_argument('--rcca_use_ema_teacher', action='store_true')
    parser.add_argument('--use_confidence_weighted_spg', action='store_true',
                        help='Use data-driven gamma for residual SPG local alignment')
    parser.add_argument('--spg_confidence_mode', type=str, default='category_size',
                        choices=['none', 'category_size', 'graph_confidence', 'source_label_density', 'source_val_stability'])
    parser.add_argument('--spg_min_category_size', type=int, default=20)
    parser.add_argument('--spg_label_threshold', type=int, default=100)
    parser.add_argument('--spg_gamma_min', type=float, default=0.0)
    parser.add_argument('--spg_gamma_max', type=float, default=0.1)
    parser.add_argument('--use_iterative_omics_encoder', action='store_true',
                        help='Use HEALNet-inspired iterative encoder with source RNA/MUT/CNV and target RNA only')
    parser.add_argument('--iteromics_omics_dir', type=str,
                        default='/media/4T2/zc/data1111111/CCLE_DATASET_S13-S26')
    parser.add_argument('--iteromics_sample_info_path', type=str,
                        default='/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/origindata/ccle_sample_info.csv')
    parser.add_argument('--iteromics_latent_tokens', type=int, default=8)
    parser.add_argument('--iteromics_num_heads', type=int, default=4)
    parser.add_argument('--iteromics_dropout', type=float, default=0.2)
    parser.add_argument('--use_privileged_distillation', action='store_true',
                        help='Train a frozen GDSC four-omics teacher per fold and distill its latent features into the RNA-only student')
    parser.add_argument('--lambda_privileged_distill', type=float, default=0.01)
    parser.add_argument('--privileged_distill_loss', type=str, default='mse',
                        choices=['mse', 'cosine', 'logit_mse', 'logit_bce',
                                 'projected_mse', 'projected_cosine', 'contrastive'])
    parser.add_argument('--privileged_distill_temperature', type=float, default=2.0)
    parser.add_argument('--privileged_projector_hidden_dim', type=int, default=64)
    parser.add_argument('--privileged_teacher_epochs', type=int, default=300)
    parser.add_argument('--privileged_teacher_lr', type=float, default=1e-4)
    parser.add_argument('--privileged_teacher_weight_decay', type=float, default=0.0)
    parser.add_argument('--privileged_teacher_pairwise_lambda', type=float, default=0.03)
    parser.add_argument('--privileged_teacher_latent_tokens', type=int, default=8)
    parser.add_argument('--privileged_teacher_num_heads', type=int, default=4)
    parser.add_argument('--privileged_omics_dir', type=str,
                        default='/media/4T2/zc/data1111111/GDSC_DATASET_S1-S12')
    parser.add_argument('--use_reliability_weighted_distill', action='store_true',
                        help='Weight privileged distillation per drug using source-validation reliability only')
    parser.add_argument('--distill_reliability_source', type=str, default='source_val',
                        choices=['source_val'])
    parser.add_argument('--distill_reliability_metric', type=str, default='combined',
                        choices=['teacher_advantage', 'teacher_auc', 'agreement', 'combined'])
    parser.add_argument('--lambda_privileged_distill_base', type=float, default=0.001)
    parser.add_argument('--distill_min_reliability', type=float, default=0.0)
    parser.add_argument('--distill_save_drug_weights', action='store_true')
    parser.add_argument('--distill_reliability_warmup_epochs', type=int, default=50)
    parser.add_argument('--use_pathway_mechanism_residual', action='store_true',
                        help='Add a drug-specific pathway mechanism residual expert to final logits')
    parser.add_argument('--beta_pathway_residual', type=float, default=0.05)
    parser.add_argument('--pathway_residual_mode', type=str, default='linear',
                        choices=['linear', 'mlp', 'cosine_signature'])
    parser.add_argument('--pathway_residual_l1', type=float, default=0.001)
    parser.add_argument('--pathway_residual_hidden_dim', type=int, default=16)
    parser.add_argument('--pathway_top_k', type=int, default=10)
    parser.add_argument('--pathway_signature_method', type=str, default='mean_diff',
                        choices=['mean_diff', 'auroc', 'point_biserial'])
    parser.add_argument('--pathway_min_gene_overlap', type=int, default=3)
    parser.add_argument('--pathway_residual_gmt_path', type=str,
                        default='/media/4T2/zc/DiSyn/multi_omics_transfer_v2/data/gene_sets/h.all.v2026.1.Hs.symbols.gmt')

    train_group = parser.add_mutually_exclusive_group(required=False)
    train_group.add_argument('--train', dest='retrain_flag', action='store_true')
    train_group.add_argument('--no-train', dest='retrain_flag', action='store_false')
    parser.set_defaults(retrain_flag=True)
    
    norm_group = parser.add_mutually_exclusive_group(required=False)
    norm_group.add_argument('--norm', dest='norm_flag', action='store_true')
    norm_group.add_argument('--no-norm', dest='norm_flag', action='store_false')
    parser.set_defaults(norm_flag=True)

    args = parser.parse_args()
    if args.cuda_id is not None:
        config.CUDA_ID = args.cuda_id
        import utility
        import myloss
        utility.device = args.cuda_id
        myloss.device = args.cuda_id
    params_grid = {
        "pretrain_num_epochs": parse_int_list(args.pretrain_epochs),
        "uda_num_epochs": parse_int_list(args.uda_epochs)
    }

    keys, values = zip(*params_grid.items())
    params_list = [dict(zip(keys, v)) for v in itertools.product(*values)]

    for param in params_list:      
        main(args=args, params_dict=param,
             drug=["5-Fluorouracil", "Cisplatin", "Cyclophosphamide", "Docetaxel", 
                   "Doxorubicin", "Etoposide", "Gemcitabine", "Paclitaxel", "Temozolomide"])
