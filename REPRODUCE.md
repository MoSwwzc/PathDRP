# Reproducibility guide

Run commands from the repository root. Follow [DATA.md](DATA.md) first. The full PathDRP entry is [run_all.sh](run_all.sh). Additional comparators and resampling analyses have separate entry points. Store working files outside the published tree. All examples assume Bash.

## Selection, predictions and endpoint checks

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAW="$PATHDRP_DATA"
export W="$PWD/outputs/analysis"
mkdir -p "$W"
python prepare.py --data-dir "$RAW" --gmt "$PATHDRP_GMT" --out-dir "$W/blind"
export PATHDRP_DATA="$W/blind"
export PATHDRP_GMT="$PATHDRP_DATA/h.all.v2026.1.Hs.symbols.gmt"
export PATHDRP_LABELS="$RAW/TCGA_labels.csv"
python infer.py --data-dir "$PATHDRP_DATA" --out-dir "$W/frozen" --cpu
python score.py --labels "$PATHDRP_LABELS" --predictions "$W/frozen/inferred.npz" --out-dir "$W/frozen" --verify
```

Training scripts in this section use the new folder that omits the outcomes file. For `run_all.sh`, pass the original directory explicitly with `--data-dir "$RAW"`. To rerun Table S7 independently on the search GPU, make only the training directory available and run the following commands.

```bash
CUDA_VISIBLE_DEVICES=0 python tune.py --data-dir "$PATHDRP_DATA" --out-dir "$W/search" --archived-pretrain
python verify.py --search "$W/search/blind_exec_log.csv"
```

The ten candidates use training seed 4101 and five source folds. Eligibility requires effective rank ≥ 4, pathway Ridge R² ≥ 0.70, same-tissue cosine ≥ 0.63 and pair correlation ≥ 0.60 on non-evaluation diagnostics. Eligible candidates are ordered by the sum of the two GDSC validation AUROCs. Both qualification status and scores are retained for excluded candidates. See [the candidate list](tune.py), [the archived ranking](reference/data/selection.csv) and [the repeated search](reference/data/search_replay.csv).

## Factorial controls, graph controls and fusion

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --data-dir "$PATHDRP_DATA" --winner-spec "$W/search/winner_spec.json" --archived-pretrain --controls --out-dir "$W/arms"
python infer.py --data-dir "$PATHDRP_DATA" --models "$W/arms" --out-dir "$W/arms_eval" --cpu
python score.py --labels "$PATHDRP_LABELS" --predictions "$W/arms_eval/inferred.npz" --out-dir "$W/arms_eval" --verify
python fusion.py --out-dir "$W/fusion"
```

[controls.py](controls.py) contains the reported settings. The eight factorial models are PathDRP, the three single removals, the three single-component configurations and the hard alignment baseline. The latter retains the shared alignment machinery. Disabling PCRA means disabling the spherical relationship transfer. The identity control keeps the spherical geometry and sets the empirical Bayes mixing parameter to zero. Graph alternatives include random, pathway-only and semantic-only weights. Additional controls cover binary ranking and random gene sets. The fusion runner includes intermediate and late fusion (weights 0.05 and 2.0) and LogReg-1306. Use the full model as the early pathway preservation arm.

## Baselines and paired analysis

```bash
python -m pip install -r requirements-baselines.txt
python transdrp.py --data-dir "$PATHDRP_DATA" --out-dir "$W/transdrp"
export PATHDRP_OUT="$W"
python baselines/run_external_baselines.py --data-dir "$PATHDRP_DATA"
python baselines/macb/run_macb_isolated.py --data-dir "$PATHDRP_DATA" --out-dir "$W/macb"
export DEEPSADR_DATA="$RAW/preprocessed"
export DEEPSADR_INPUT="$PWD/inputs/DeepSADR/data"
python baselines/deepsadr/run_transdrp_fair.py --device cpu --out-dir "$W/deep"
```

The matched runner executes CODE-AE, WISER, DruID-UDA, GANDALF-UDA and scDEAL. Use CUDA for the original optimizer and sampler and `--seeds 4101 --folds 0` to run a single block. The CPU path is a portability check with a different training loop. The block seed is ten times the run seed plus the source fold. MACB-DRP and DeepSADR use five fits each. TransDRP uses its own 100/600/300 schedule.

The [DeepSADR](https://github.com/ZYPssss/DeepSADR) script requires wiser_1426gene_features.csv under DEEPSADR_DATA and Cell/DC_response.csv, Cell/drugs_Smiles.csv and Patient/drugs_Smiles.csv under DEEPSADR_INPUT. Its historical run reused a source pretraining checkpoint. This script can train that stage locally. Only use trusted, locally generated files with its optional legacy checkpoint loader. The archived matrix includes evaluation expression in its scaling. Table S1 distinguishes this protocol from the strictly isolated PathDRP evaluation. Its independent evaluator reads TCGA outcomes for test scoring and uses source validation for model selection. Its directory can contain identified test rows. The PathDRP label guard does not cover this third-party evaluator.

```bash
python paired.py --labels "$PATHDRP_LABELS" --transdrp "$W/transdrp" --out-dir "$W/paired" \
  --matched "$W/matched" --macb "$W/macb/macb_isolated_5fold.npz" \
  --deep "$W/deep/deepsadr_transdrp_fair_predictions.csv"
```

Omit the final three input options to compute only PathDRP vs TransDRP. By default the PathDRP logits come from this release. Use `--predictions` with an inferred.npz file to substitute a new run. The 5,000 bootstrap draws jointly resample patients across drugs and seeds across all their source folds. Five-fold methods have no independent seed replication. The six comparisons against TransDRP and 48 across eight methods are separate multiplicity families. Add `--verify` for strict comparison with the archived estimates and confidence limits. Fresh training can change these numbers. The package contains full predictions for PathDRP only.

## Representation and external analyses

```bash
python associations.py --data-dir "$PATHDRP_DATA" --labels "$PATHDRP_LABELS" --out-dir "$W/pathways" --verify
python mechanisms.py --data-dir "$PATHDRP_DATA" --transdrp "$W/transdrp" --identity "$W/arms" --out-dir "$W/mechanisms"
export PATHDRP_MVA="$PWD/inputs/MVAEDA/data"
python pdtc_train.py --out-dir "$W/pdtc"
python pdtc_score.py --mva "$PATHDRP_MVA" --predictions "$W/pdtc" --out-dir "$W/pdtc_eval"
```

The two additional model folders are optional for mechanisms.py. It computes native 64-dimensional diagnostics, fits linear probes in cell lines and transfers them to held-out patient profiles. Fig. 4 and Fig. 5 use profile correlation and RMSE. The pathway targets are derived from the input expression, so successful transfer alone cannot establish drug-specific efficacy. Fig. 6 compares 582 directed heterologous tissue pairs with frozen source prototypes and with both domains re-encoded. PDTC uses 50 independent drug tasks, with separate frozen and unlabeled adaptation arms. Run pdtc_score.py with `--verify` to compare against the original aggregate estimates.

## What the checks cover

| Paper material | Entry point or reference |
|---|---|
| Cohort, Table I | prepare.py and score.py |
| Table II, Fig. 3, Fig. S1 and Table S3 | score.py, paired.py and verify.py |
| Factorial ablations, fusion and graph comparisons | train.py --controls, fusion.py and [reference data](reference/data/) |
| Figs. 4–6 and Table V | mechanisms.py, [task results](reference/data/task_table.csv) |
| Table S7 | tune.py and verify.py --search |
| Cancer lookup and conditional permutation | score.py, 10,000 draws within cancer and drug-observation pattern |
| Table VI and Table S4 | associations.py, 100,000 permutations per endpoint and drug with cancer fixed |
| Fig. 7 and Table S15 | pdtc_train.py and pdtc_score.py |

[Table exports](reference/tables/) preserve all 62 table sections including additional sensitivity analyses. The default verification checks their shape and checksums. It numerically reconstructs selected primary and supplementary entries. Individual supplementary analyses have different input requirements. The main command does not regenerate every supplementary interval or typeset figure.
