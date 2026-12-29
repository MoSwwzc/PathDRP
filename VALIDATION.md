# Release validation

## Inputs and independence

Table S7 identifies the selected configuration by its pathway loss weight of 2.0. The distributed checkpoints use the model name PathDRP. We verified exact equality of every parameter tensor with the original training outputs. Prediction matrices were exported as numeric arrays without identifiers or outcomes. The input manifest and ordered gene list were checked against the local processed benchmark. This validation used the local files. It did not independently recover a byte-identical benchmark by downloading the linked archives.

## Runs checked during release preparation

| Check | Observation |
|---|---|
| Selection on RTX 4090, published stage-one encoder | 50 fits, 10/10 candidate order and eligibility statuses recovered, 8 eligible. The GDSC sums matched. The largest absolute difference in the unlabeled pathway Ridge diagnostic was below 0.00003. |
| Rebuilt 100-epoch pretraining on RTX 4090 | All five selected encoders agreed tensor by tensor. Selected epochs were 83, 87, 95, 95 and 90 for runs 4101–4105. |
| 400/300 epochs on RTX 5090 D with those encoders | All 25 final EMA networks, training-time pathway decoders, drug features and adjacency matrices agreed tensor by tensor with the archived models. |
| Fresh Python 3.12 CPU environment | 25 frozen models reloaded. Maximum logit difference from archived GPU output was 1.431 × 10⁻⁶ or less. Rebuilt and archived weights gave identical CPU predictions. |
| TCGA scoring | 1,186 patients and 1,807 observed outcomes. Agreement within 10⁻¹² for 90 per-drug metric values, with matched lookup and conditional permutation checks. |
| Paired comparisons using archived local baseline predictions | Six contrasts against TransDRP and 48 across all eight baselines matched including corrected intervals within 10⁻¹⁰. |
| Representation probes | Mean patient profile correlation 0.791733 and RMSE 0.609728. TransDRP gave 0.485269 and 0.942954. The mean difference for linked tissue pairs with the fixed source anchor was 0.053799. |
| Baseline checks | Reduced CPU runs covered TransDRP, five matched adapters, MACB-DRP, fusion, LogReg-1306, PDTC and a two-fold single-drug DeepSADR example. On a full CUDA block at seed 4101 fold 0 the five matched adapters reproduced four prediction matrices exactly. scDEAL differed by up to 0.000512 in absolute probability. |
| Table VI and Table S4 | Recomputed 882 pathway association estimates with 100,000 permutations. All AUROCs, p values and Benjamini-Hochberg q values matched within 10⁻¹⁰. |
| PDTC scoring from archived predictions | 50 drugs, 926 observations and 4,982 valid bootstrap draws. Inductive mean AUROC 0.585937. |

The full GPU stages were tested in separate invocations with PyTorch 2.8.0 and CUDA 12.8. The fresh CPU environment was used for inference, scoring, diagnostic checks and short training. Full comparator, ablation and PDTC training grids were not repeated for this release.

## Hardware sensitivity

A separate cold run with an RTX 5090 D for both pretraining and selection gave four eligible candidates and selected PW 1.0 with temperature 0.25. The published PW 2.0 setting had a same-tissue cosine of 0.60295 in that run, below the 0.63 threshold. The matching search used an RTX 4090. This demonstrates sensitivity to the numerical environment. The published checkpoints and reference logs are supplied to distinguish replay from re-estimation. A mismatch during the full search stops the pipeline before final fitting. Changing eligibility thresholds after inspecting results would invalidate that comparison.
