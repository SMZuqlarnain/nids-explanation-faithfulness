"""Run Paper 2 explanations across datasets and score the resulting run."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS = ("CICIDS2017", "CSE-CIC-IDS2018", "UNSW-NB15", "ToN-IoT")
MODELS = ("mlp", "rf", "xgb")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--background", type=int, default=64)
    p.add_argument("--holdout", type=int, default=256)
    p.add_argument("--permutations", type=int, default=2)
    p.add_argument("--lime-samples", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attack", default="pgd_eps0p02")
    p.add_argument("--neighbors", type=int, default=1)
    p.add_argument("--validate-faithfulness", action="store_true")
    p.add_argument("--donors", type=int, default=32)
    args = p.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        p.error("Run name must be a simple directory name")
    out = ROOT / "paper2" / "results" / args.run_name
    if out.exists() and any(out.iterdir()):
        p.error(f"{out} already contains results; choose a new run name")
    if not (ROOT / "paper2" / "results" / "preliminary_components.csv").exists():
        subprocess.run([sys.executable, str(SCRIPT_DIR / "paper2_prepare.py")], cwd=ROOT, check=True)
    options = ["--run-name", args.run_name]
    for key in ("per_class", "pairs", "background", "holdout", "permutations",
                "lime_samples", "repeats", "seed", "attack", "neighbors"):
        options.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    for dataset in args.datasets:
        for model in args.models:
            print(f"Running {dataset} / {model}", flush=True)
            subprocess.run([sys.executable, str(SCRIPT_DIR / "paper2_explain.py"),
                            "--dataset", dataset, "--model", model, *options],
                           cwd=ROOT, check=True)
            if args.validate_faithfulness:
                subprocess.run([sys.executable, str(SCRIPT_DIR / "paper2_faithfulness.py"),
                                "--run-name", args.run_name, "--dataset", dataset,
                                "--model", model, "--donors", str(args.donors),
                                "--seed", str(args.seed)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(SCRIPT_DIR / "paper2_score.py"),
                    "--run-name", args.run_name, "--seed", str(args.seed)],
                   cwd=ROOT, check=True)
    if args.validate_faithfulness:
        subprocess.run([sys.executable, str(SCRIPT_DIR / "paper2_evidence.py"),
                        "--run-name", args.run_name, "--seed", str(args.seed)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
