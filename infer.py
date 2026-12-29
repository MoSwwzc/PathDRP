"""Run locked weights without patient response labels. Output logits in sorted patient order."""

from pathlib import Path
import argparse, json
import numpy as np, torch
import engine as core

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=ROOT / "artifacts/frozen")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    ctx = core.load_blind_data(a.data_dir, device=dev)
    blocks = [a.models / f"s{s}_f{f}" for s in core.SEEDS for f in range(core.FOLDS)]
    if a.smoke:
        blocks = blocks[:1]
    locks = []
    for folder in blocks:
        lock = json.loads((folder / "lock.json").read_text())
        for name, digest in lock.items():
            if Path(name).name != name or core.sha256_file(folder / name) != digest:
                raise ValueError(f"Checksum failure in {folder.name}")
        names = sorted(k[:-3] for k in lock if k.endswith(".pt"))
        if "PathDRP" not in names or (locks and names != locks[0]):
            raise ValueError("Incomplete block")
        locks.append(names)
    xe = core.load_eval_expression_only(
        a.data_dir, ctx["eval_ids"], dev, ctx["mu_ad"], ctx["sd_ad"]
    )
    y = {name: [] for name in locks[0]}
    err = []
    net = (
        core.AdversarialNetwork(
            core.FeatMLP(1306, 64, [512, 256, 64], 0.2),
            core.DenseGAT(128, 1, [64, 32, 16], 9, 0.2),
            fix_source=False,
        )
        .to(dev)
        .eval()
    )
    with torch.inference_mode():
        for folder in blocks:
            for name in y:
                obj = torch.load(
                    folder / (name + ".pt"), weights_only=True, map_location=dev
                )
                if folder.name != f"s{obj['seed']}_f{obj['fold']}" or (
                    not a.smoke and list(obj["epochs"]) != [100, 400, 300]
                ):
                    raise ValueError("Wrong seed, fold or training budget")
                net.load_state_dict(obj["ema_net"])
                yy = net(xe, 0, obj["nodes"], obj["adj"])[1].cpu().numpy()
                if yy.shape != (1186, 9) or not np.isfinite(yy).all():
                    raise ValueError("Invalid output")
                y[name].append(yy)
                if name == "PathDRP" and not a.smoke:
                    ref = np.load(
                        ROOT / "artifacts/frozen" / folder.name / "scores.npy",
                        allow_pickle=False,
                    )
                    err.append(float(np.max(np.abs(yy - ref))))
                    if (folder / "scores.npy").exists():
                        np.testing.assert_allclose(yy, ref, rtol=1e-4, atol=1e-4)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out_dir / "inferred.npz", **{k: np.stack(v) for k, v in y.items()}
    )
    print(
        "Checked blocks",
        len(blocks),
        "reference comparisons",
        len(err),
        "max logit error",
        max(err, default=None),
    )


if __name__ == "__main__":
    main()
