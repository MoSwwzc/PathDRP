#!/usr/bin/env python3
"""Self-contained runner and smoke verifier for the 5 matched-protocol external UDA baselines.

Runs CODE-AE, WISER, DruID-UDA, GANDALF-UDA, and scDEAL strictly under patient-isolated
adaptation (8,611 non-evaluation TCGA aliquots) and source-fold standardization.
With `--smoke --cpu`, verifies all 5 models end-to-end (1 fold, 1 drug, 2 epochs) in seconds.
"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATCHED = REPO / "matched.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", type=str, default="codeae,wiser,adapters,scdeal")
    ap.add_argument("--seeds", default="4101,4102,4103,4104,4105")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--data-dir", type=str, default=None)
    args = ap.parse_args()

    env = os.environ.copy()
    if args.data_dir:
        env["PATHDRP_DATA"] = str(Path(args.data_dir).resolve())
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    seeds = [int(v) for v in args.seeds.split(",")]
    if args.smoke:
        folds = folds[:1]
        seeds = seeds[:1]

    import itertools

    for seed, fold in itertools.product(seeds, folds):
        for tag in methods:
            cmd = [sys.executable, "-u", str(MATCHED), str(fold), tag, str(seed)]
            if args.smoke:
                cmd.append("--smoke")
            print(
                f"[EXTERNAL_BASELINE] Running seed={seed} fold={fold} tag={tag} smoke={args.smoke}",
                flush=True,
            )
            subprocess.run(cmd, env=env, check=True)
    print(
        f"EXTERNAL_BASELINES_PASS methods={methods} folds={folds} smoke={args.smoke}",
        flush=True,
    )


if __name__ == "__main__":
    main()
