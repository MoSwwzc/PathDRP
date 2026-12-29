"""Optional clean rebuild of the shared-private encoder before the search."""

import argparse
from pathlib import Path
import torch
import engine as core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--seed", nargs="+", type=int, choices=core.SEEDS, default=core.SEEDS
    )
    a = ap.parse_args()
    ctx = core.load_blind_data(a.data_dir)
    for seed in a.seed:
        key = f"pre_{seed}_ep100.pt"
        if (a.out_dir / key).exists():
            raise FileExistsError(key)
        core.get_or_train_stage1_encoder(ctx, seed, a.out_dir, epochs=100)
        load = lambda f: torch.load(f, map_location="cpu", weights_only=True)
        new = load(a.out_dir / key)
        ref = load(Path(__file__).resolve().parent / "artifacts/pretrain" / key)
        equal = all(
            torch.equal(v, new["encoder"][k]) for k, v in ref["encoder"].items()
        )
        print(
            ctx["device"],
            seed,
            "best epoch",
            new["epoch"],
            "published epoch",
            ref["epoch"],
            "tensor equality",
            equal,
            flush=True,
        )


if __name__ == "__main__":
    main()
