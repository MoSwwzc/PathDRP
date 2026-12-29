"""Self-contained loader for the five matched-protocol external UDA baselines.

Supports:
  - codeae   : CODE-AE (shared-private DSN autoencoder + adversarial alignment)
  - wiser    : WISER (weak-supervision / source-to-target MLP transfer)
  - adapters : DruID-UDA and GANDALF-UDA adapters on the unified 1,306-gene space
  - scdeal   : scDEAL DAE encoder + MMD domain adapter
"""

from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

other = Path(__file__).resolve().parent
scripts = {
    "codeae": "codeae/codeae_pure_transfer_transdrp.py",
    "wiser": "wiser/wiser_pure_transfer_transdrp.py",
    "adapters": "adapters/run_zero_shot_uda_adapters.py",
    "scdeal": "scdeal/scdeal_strict_fair_transdrp.py",
}


def load(name: str):
    if name not in scripts:
        raise KeyError(
            f"Unknown external baseline {name!r}; expected one of {sorted(scripts)}"
        )
    path = other / scripts[name]
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    mod_name = f"pathdrp_ext_baseline_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
