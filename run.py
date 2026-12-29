"""PathDRP release entry. The default is selection, fit, freeze, score and audit."""

import argparse, os, sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=["full", "fresh", "smoke", "frozen", "scores", "verify"],
        default="full",
    )
    ap.add_argument(
        "--data-dir", type=Path, default=Path(os.getenv("PATHDRP_DATA", "data"))
    )
    ap.add_argument("--gmt", type=Path, default=os.getenv("PATHDRP_GMT"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument(
        "--search-device", help="CUDA_VISIBLE_DEVICES for pretraining and selection"
    )
    ap.add_argument(
        "--fit-device",
        help="CUDA_VISIBLE_DEVICES for source supervision and joint adaptation",
    )
    a = ap.parse_args()

    def run(script, *args, device=None):
        env = os.environ.copy()
        if device is not None:
            env["CUDA_VISIBLE_DEVICES"] = device
        if a.cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, "-u", str(ROOT / script), *map(str, args)]
        print("Running", script, flush=True)
        subprocess.run(cmd, env=env, check=True)

    run("verify.py")
    if a.mode == "verify":
        return
    data = a.data_dir.resolve()
    out = a.out_dir.resolve()
    train = out / "training_inputs"
    outcome = data / "TCGA_labels.csv"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            "Use a new directory. Published and previous results will not be replaced."
        )
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "scores":
        run("score.py", "--labels", outcome, "--out-dir", out, "--verify")
        return
    run(
        "prepare.py",
        "--data-dir",
        data,
        "--gmt",
        a.gmt or data / "h.all.v2026.1.Hs.symbols.gmt",
        "--out-dir",
        train,
    )
    opts = ["--smoke"] if a.mode == "smoke" else []
    base = ["--data-dir", train]
    if a.mode == "frozen":
        folder = ROOT / "artifacts/frozen"
    else:
        folder = out / "models"
        selection = out / "selection"
        cache = ["--archived-pretrain"] if a.mode == "full" else []
        if a.mode == "fresh":
            run(
                "pretrain.py",
                *base,
                "--out-dir",
                out / "pretrain",
                device=a.search_device,
            )
            cache = ["--pretrain-dir", out / "pretrain"]
        run(
            "tune.py",
            *base,
            "--out-dir",
            selection,
            *cache,
            *opts,
            device=a.search_device,
        )
        if a.mode != "smoke":
            run("verify.py", "--search", selection / "blind_exec_log.csv")
        winner = (
            []
            if a.mode == "smoke"
            else ["--winner-spec", selection / "winner_spec.json"]
        )
        if a.mode == "smoke":
            print(
                "Reduced search is a diagnostic. Exercising all three released components with a reduced budget."
            )
        run(
            "train.py",
            *base,
            *winner,
            "--out-dir",
            folder,
            *cache,
            *opts,
            *(["--controls"] if a.controls else []),
            device=a.fit_device,
        )
    run("infer.py", *base, "--models", folder, "--out-dir", out, *opts, "--cpu")
    run(
        "score.py",
        "--labels",
        outcome,
        "--predictions",
        out / "inferred.npz",
        "--out-dir",
        out,
        *(["--draws", "20"] if a.mode == "smoke" else ["--verify"]),
    )
    if a.mode != "smoke":
        run(
            "mechanisms.py",
            *base,
            "--models",
            folder,
            "--out-dir",
            out / "geometry",
            "--verify",
            *(["--pretrain", out / "pretrain"] if a.mode == "fresh" else []),
        )
        run("verify.py")


if __name__ == "__main__":
    main()
