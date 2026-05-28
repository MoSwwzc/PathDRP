#!/usr/bin/env python3
"""Run main.py with TCGA Partial Response evaluated as sensitive.

The original data file is left untouched. This wrapper writes a temporary
TCGA label file where "Partial Response" is replaced by "Complete Response",
then points config.tcga_multi_label_file at that file before executing main.py.
"""

from __future__ import annotations

import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config


def main() -> None:
    original = Path(config.tcga_multi_label_file)
    pr1_path = ROOT / "TCGA_labels_PR1_sensitive.csv"
    labels = pd.read_csv(original)
    labels = labels.replace({"Partial Response": "Complete Response"})
    labels.to_csv(pr1_path, index=False)
    config.tcga_multi_label_file = str(pr1_path)
    run_dir = ROOT / "pr1_full_runs"
    run_dir.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "train_params.json", run_dir / "train_params.json")
    (run_dir / "results").mkdir(exist_ok=True)
    (run_dir / "model_save").mkdir(exist_ok=True)
    import os
    os.chdir(run_dir)
    sys.argv = [str(ROOT / "main.py"), *sys.argv[1:]]
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
