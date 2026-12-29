"""Train only the selected model by default. The controls are opt-in."""

import argparse, json, time
from pathlib import Path
import torch
import engine as core
from controls import CONTROLS

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--winner-spec", type=Path)
    ap.add_argument("--pretrain-dir", type=Path)
    ap.add_argument("--archived-pretrain", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=25)
    a = ap.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    cfg = protocol["defaults"]
    if a.winner_spec:
        spec = json.loads(a.winner_spec.read_text())
        if spec["smoke"] != a.smoke:
            raise ValueError("Incompatible search budget")
        cfg = spec["cfg"]
        from tune import CANDIDATES

        if cfg not in CANDIDATES or spec["source_candidate"] != cfg["name"]:
            raise ValueError("Unknown selection")
        if not a.smoke and any(
            cfg.get(k, "cont" if k == "rank_mode" else None) != v
            for k, v in protocol["defaults"].items()
        ):
            raise ValueError(
                "Search selected a different configuration. Outputs retained. Do not attribute this fit to the published method."
            )
    arms = {"PathDRP": cfg}
    if a.controls:
        arms.update(CONTROLS)
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    ctx = core.load_blind_data(a.data_dir, device=dev)
    epochs = [2, 2, 3] if a.smoke else protocol["epochs"]
    assert (
        protocol["runs"] == core.SEEDS
        and protocol["folds"] == core.FOLDS
        and protocol["fold_seed"] == core.SPLIT_SEED
    )
    if not 0 <= a.start < a.end <= 25:
        raise ValueError("Block range")
    blocks = [(s, f) for s in core.SEEDS for f in range(core.FOLDS)][a.start : a.end]
    if a.smoke:
        blocks = blocks[:1]
    if a.archived_pretrain and a.smoke:
        raise ValueError("Use the full budget with published encoders")
    cache = (
        ROOT / "artifacts/pretrain" if a.archived_pretrain else a.out_dir / "pretrain"
    )
    if a.pretrain_dir:
        cache = a.pretrain_dir
    prev = None
    for seed, f in blocks:
        folder = a.out_dir / f"s{seed}_f{f}"
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "lock.json").exists():
            raise FileExistsError(f"Use a fresh output directory: {folder}")
        if seed != prev:
            if (a.archived_pretrain or a.pretrain_dir) and not (
                cache / f"pre_{seed}_ep100.pt"
            ).is_file():
                raise ValueError("Incomplete encoder archive")
            enc = core.get_or_train_stage1_encoder(ctx, seed, cache, epochs=epochs[0])
            prev = seed
        fold = core.make_fold_ctx(ctx, f)
        meta = {}
        lock = {}
        for name, arm in arms.items():
            res = core.train_single_arm(
                fold, enc, seed, f, arm, s2_epochs=epochs[1], s3_epochs=epochs[2]
            )
            file = folder / (name + ".pt")
            torch.save(
                dict(
                    ema_net=res["net"].state_dict(),
                    pw_dec=res["pw_dec"].state_dict() if res["pw_dec"] else None,
                    nodes=res["nodes"].cpu(),
                    adj=res["adj"].cpu(),
                    arm=name,
                    seed=seed,
                    fold=f,
                    epochs=epochs,
                ),
                file,
            )
            lock[file.name] = core.sha256_file(file)
            meta[name] = {
                "config": arm,
                "source": {
                    k: (float(v) if v == v else None) for k, v in res["metrics"].items()
                },
            }
            print(folder.name, name, res["metrics"]["gdsc_ov"], flush=True)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        lock["meta.json"] = core.sha256_file(folder / "meta.json")
        (folder / "lock.json").write_text(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
