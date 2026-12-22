"""Repeat the Paper 1 training recipe in isolated Paper 2 directories."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "paper2" / "results" / "study_training"
DATASETS = ("CICIDS2017", "CSE-CIC-IDS2018", "UNSW-NB15", "ToN-IoT")


def worker(seed, dataset):
    import numpy as np
    import torch
    path = ROOT / "paper1" / "scripts" / "04_model_training.py"
    spec = importlib.util.spec_from_file_location("paper1_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SEED = seed
    module.MODEL_DIR = str(TRAINING / f"seed_{seed}" / "models")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)
    result = module.train_dataset(dataset, subsample=False)
    if set(result["models"]) != {"mlp", "rf", "xgb"}:
        raise RuntimeError("A model failed to train")
    target = Path(module.MODEL_DIR) / dataset
    for name in ("mlp.pt", "rf.joblib", "xgb.json", "clean_metrics.json"):
        if not (target / name).is_file():
            raise RuntimeError(f"Missing {name}")
    (target / "complete.json").write_text(json.dumps(dict(seed=seed, dataset=dataset,
        models=list(result["models"]), recipe="paper1/scripts/04_model_training.py"), indent=2),
        encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        if len(args.seeds) != 1 or len(args.datasets) != 1:
            p.error("Worker requires one seed and dataset")
        worker(args.seeds[0], args.datasets[0])
        return
    for seed in args.seeds:
        for dataset in args.datasets:
            folder = TRAINING / f"seed_{seed}"
            target = folder / "models" / dataset
            if (target / "complete.json").exists():
                print(f"Skipping complete {seed} / {dataset}", flush=True)
                continue
            if target.exists():
                raise RuntimeError(f"Incomplete output at {target}. Inspect and preserve it before retrying.")
            folder.mkdir(parents=True, exist_ok=True)
            print(f"Training {seed} / {dataset}", flush=True)
            env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
            with (folder / f"{dataset}.log").open("x", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-u", __file__, "--worker", "--seeds", str(seed),
                                "--datasets", dataset], stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=True)
            print(f"Completed {seed} / {dataset}", flush=True)


if __name__ == "__main__":
    main()
