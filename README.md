# PathDRP

**Pathway-Guided Representation Learning for Cross-Domain Anti-Cancer Drug Response Prediction from Cell Lines to Patients**

PathDRP combines pathway-guided cancer relationship alignment (PCRA), auxiliary reconstruction of 49 Hallmark scores (PW-Preserve) and continuous within-drug ranking (ContRank). The drug response predictor operates on the shared representation and the drug graph. The 49-dimensional decoder is used during training only.

## Start here

The [frozen checkpoints](artifacts/frozen/) and score arrays are included in the checkout. There is no separate model download. Each of the 25 folders contains one checkpoint, a NumPy logit matrix and SHA-256 checksums. The [provenance table](artifacts/provenance.csv) records SHA-256 checksums for the source files, the distributed checkpoints and the exported predictions. The released arrays omit case identifiers and outcomes. They are paired with locally reconstructed rows as described in [DATA.md](DATA.md).

Use Python 3.12 from the repository root. A CPU machine suffices to verify the release, replay predictions and rerun the 64-dimensional diagnostics. Full training uses CUDA in the reported runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
./run_all.sh --mode verify
```

The exact CPU environment including optional comparator dependencies can be installed with `python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu.lock` in a new Python 3.12 environment.

For GPU training, use the CUDA 12.8 PyTorch wheel in a separate environment before installing requirements.txt.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
python -m pip install -r requirements.txt
```

Place the licensed inputs listed in [DATA.md](DATA.md) under a local directory. Set the following environment variables, adjusting their values for your installation. Output folders must be new or empty.

```bash
export PATHDRP_DATA="$PWD/inputs"
export PATHDRP_GMT="$PWD/inputs/h.all.v2026.1.Hs.symbols.gmt"
./run_all.sh --mode frozen --cpu --out-dir outputs/frozen
```

This checks the benchmark files, constructs a label-free training directory, reloads all 25 models, checks logits against the released arrays, evaluates both endpoints in a separate process, performs 10,000 conditional permutations and computes the CCLE-to-TCGA pathway probe and native-space metrics. The [results guide](REPRODUCE.md) maps the commands to the paper. The [verification record](VALIDATION.md) describes hardware dependence and the checks actually performed.

## One command for selection and fitting

```bash
./run_all.sh --mode full --out-dir outputs/selected
```

The default full mode starts from the published 100-epoch shared-private encoders. It runs **all ten** Table S7 candidates over five source folds, reads the winning configuration, trains 25 models for the two remaining stages (400 and 300 epochs), freezes them, scores held-out patients and checks the paper tables. A conditional check stops before training if the search fails to match the published ranking or winning configuration. New scores are written before the final comparison. No fallback winner is selected.

To rebuild all stages, including the first 100 epochs, use the fresh mode. The following example assumes that CUDA device 0 is an RTX 4090 and device 1 is an RTX 5090 D. Check device order with PyTorch and adjust the two flags to match the host. The entry also accepts GPU UUIDs.

```bash
./run_all.sh --mode fresh --search-device 0 --fit-device 1 --out-dir outputs/rebuilt
```

| Mode | Purpose |
|---|---|
| verify | Offline checksums, dimensions, selection ranks, primary table aggregates and CSV consistency |
| scores | Score the distributed logits using the local outcome file |
| frozen | Reload the 25 archived models and verify both predictions and representations |
| smoke | Two candidates, two folds and a short three-component fit. Only checks the execution path |
| full | Full selection and 25 fits with the released stage-one encoders |
| fresh | Rebuild the encoders first, then run full selection and fitting |

## Reported configuration and interpretation

[protocol.json](protocol.json) specifies seeds 4101–4105, split seed 2024, five **source cell-line folds**, learning rate 0.0001, PW weight 2.0, ranking weight 0.5, κ 10, τ 0.15 and EMA decay 0.99. The ranking margin is 0.25. The frozen PathDRP checkpoints use the PW 2.0 configuration in Table S7.

| Endpoint | Macro AUROC | Trapezoidal AUPR | Within-cancer AUROC |
|---|---:|---:|---:|
| CR vs PR/SD/PD | 0.6725 | 0.7125 | 0.6537 |
| CR+PR vs SD/PD | 0.6602 | 0.7667 | 0.6243 |

Each run is scored before averaging. The same 1,186 evaluation patients appear in all runs. The nine drugs receive equal weight. These estimates describe response stratification under recorded treatments. Outcomes are insufficient to infer which alternative treatment would work best for a patient.

The selection objective uses **labeled GDSC validation**. Eligibility uses **unlabeled non-evaluation TCGA** diagnostics. The final executable search excludes evaluation outcomes. Earlier method development involved TCGA results, so this evaluation does not constitute a prospectively untouched test.
