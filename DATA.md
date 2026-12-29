# Data preparation and access

## Required TCGA and source inputs

The starting point is the processed TransDRP benchmark. See the [upstream repository](https://github.com/liuxuan666/TransDRP) and [data archive linked by its authors](https://drive.google.com/file/d/1azKGGPOCJNDP4vQbV1v8p_XqCrd7ekP1/view?usp=sharing). Obtain [Hallmark gene sets from MSigDB](https://www.gsea-msigdb.org/gsea/msigdb/human/collections.jsp#H) using the applicable registration and terms. The exact filename and required file hashes are recorded in [data/inputs.json](data/inputs.json). No input is fetched automatically.

| File under PATHDRP_DATA | Origin and role |
|---|---|
| preprocessed/1000gene_features.csv | Inherited benchmark panel, 1,517 cell lines plus 9,808 tumor aliquots. The legacy filename contains 1000, the matrix contains 1,306 genes and Tissue. |
| TCGA_labels.csv | Benchmark outcomes and primary cancer group. Only Patient is selected when building the exclusion list. Full outcomes are required for scoring. |
| raw_dat/CCLE/sample_info.csv | DepMap identifiers and OncotreePrimaryDisease used to split cell lines |
| raw_dat/GDSC/gdsc_cell_line_annotation.csv | COSMIC mapping validation |
| raw_dat/GDSC/GDSC1_fitted_dose_response_25Feb20.csv | GDSC1 Z_SCORE and LN_IC50 |
| raw_dat/GDSC/GDSC2_fitted_dose_response_25Feb20.csv | GDSC2 measurements take precedence on overlapping line-drug keys after averaging within release |
| raw_dat/GDSC/drug_smiles.csv | Source drug structures for the nine RDK fingerprints |
| raw_dat/TCGA/TCGA_phenotype_denseDataOnlyDownload.tsv.gz | Tumor phenotype metadata for stratification |
| h.all.v2026.1.Hs.symbols.gmt | MSigDB Hallmark human gene symbols. PATHDRP_GMT can point outside this directory. |

Source portals include [DepMap](https://depmap.org/portal/download/), [GDSC](https://www.cancerrxgene.org/downloads/bulk_download), [UCSC Xena](https://xenabrowser.net/datapages/) and [GDC](https://portal.gdc.cancer.gov/). Updated portal exports may differ from the historical benchmark. Data access is subject to upstream terms. The ordered [gene list](data/genes.txt) is inherited. The historical selection of those genes from original sequencing files is outside this reconstruction.

## Rebuild the benchmark inputs

```bash
python prepare.py --data-dir "$PATHDRP_DATA" --gmt "$PATHDRP_GMT" --out-dir work/blind
python tune.py --data-dir work/blind --out-dir work/s7 --archived-pretrain
python verify.py --search work/s7/blind_exec_log.csv
```

The first step checks the hashes of the nine inputs, creates a separate working set and writes the sorted 1,186 unique Patient identifiers to a local exclusion file. It does not copy TCGA_labels.csv. A data custodian can prepare this folder and withhold outcomes from the training environment. A Python audit hook rejects an attempted open of TCGA_labels.csv during training. This is a Python-level programming safeguard. Operating-system isolation requires a separate environment.

The combined input matrix contains evaluation rows. The loader uses the exclusion manifest to remove all 1,197 evaluation aliquots before fitting target scalers or adaptation. There are 8,611 remaining profiles. Scale by adaptation-only means and population standard deviations before averaging held-out aliquots within patient. Stage-one source scaling uses 1,143 training cell lines. The 715 labeled lines are split into 572 training and 143 validation lines per source fold. Retain sets with at least three overlapping genes. There are 49 retained sets.

At scoring, rows of each numeric scores.npy correspond to the ascending Patient strings in the verified local file, columns to [data/drugs.json](data/drugs.json). Values are logits. A zero threshold corresponds to a probability of 0.5. Missing drug outcomes are excluded. There are 1,807 observations, 1,050 CR and 1,201 CR+PR positives. Do not commit working directories, patient IDs, clinical records, expression matrices or licensed GMT files.

## Additional experiments

[PDTC input hashes](data/pdtc_inputs.json) describe the separate MVAEDA-format collection. Provide its pretrain_ccle.csv, ccle_sample_info.csv, pdtc_uq1000_feature.csv, pdtc_gdsc_drug_mapping.csv, DrugResponsesAUCModels.txt and 50 PDTC/*data/cclelabel.csv files. The neural training code uses cell-line labels. External responses are opened separately in pdtc_score.py. The [CODE-AE capsule](https://codeocean.com/capsule/1993810/tree/v1) documents upstream data. Exact MVAEDA-format derivatives may require access from the original providers.

DeepSADR uses its own source response and structure files and a separate 1,426-gene matrix. The comparison retains that archived protocol. See [REPRODUCE.md](REPRODUCE.md).
