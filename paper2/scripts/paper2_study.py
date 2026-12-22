"""Resumable multi-seed explanation study. Outputs are isolated from Paper 1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from paper2_train_seeds import ROOT, TRAINING, DATASETS

SCRIPTS = Path(__file__).resolve().parent
MODELS = ("mlp", "rf", "xgb")


def identical_splits(dataset):
    """Require byte-identical features, labels and group IDs before reuse."""
    base = ROOT / "paper1" / "results" / "processed" / dataset
    for name in ("X_test.parquet", "y_test.parquet", "group_id_test.parquet"):
        hashes = []
        for split in ("test_random", "test_leakage_controlled"):
            h = hashlib.sha256()
            with (base / split / name).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            hashes.append(h.digest())
        if hashes[0] != hashes[1]:
            return False
    return True


def reuse_clean_explanations(source, destination, settings):
    import pandas as pd
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    expected = dict(per_class=settings.per_class, background=settings.background,
                    holdout=settings.holdout, permutations=settings.permutations,
                    lime_samples=settings.lime_samples, repeats=settings.repeats)
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Cannot reuse explanations with different settings")
    destination.mkdir(parents=True, exist_ok=False)
    for filename in ("explanation_metrics.csv", "attributions.csv"):
        first = True
        for chunk in pd.read_csv(source / filename, chunksize=100000):
            chunk = chunk[chunk.condition == "clean"]
            chunk.to_csv(destination / filename, index=False, mode="w" if first else "a", header=first)
            first = False
    meta.update(split="test_leakage_controlled", pairs=0, reused_from=str(source),
                observations=int(pd.read_csv(destination / "explanation_metrics.csv")
                                 .sample_id.nunique()))
    (destination / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def reuse_clean_controls(folder):
    import pandas as pd
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    source = Path(meta["reused_from"])
    for filename, metadata in (
            ("faithfulness.csv", "faithfulness_metadata.json"),
            ("conditional_replacement.csv", "conditional_metadata.json"),
            ("conditional_grouped_replacement.csv", "conditional_grouped_metadata.json")):
        if (folder / filename).exists():
            continue
        data = pd.read_csv(source / filename)
        data[data.condition == "clean"].to_csv(folder / filename, index=False)
        settings = json.loads((source / metadata).read_text(encoding="utf-8"))
        settings["reused_from"] = str(source)
        (folder / metadata).write_text(json.dumps(settings, indent=2), encoding="utf-8")


def invoke(script, *args):
    subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *args], cwd=ROOT, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))


def job(args):
    seed, split, dataset, model, phase, settings = args
    model_root = None if seed == 42 else TRAINING / f"seed_{seed}" / "models"
    if model_root and not (model_root / dataset / "complete.json").exists():
        raise RuntimeError(f"Training incomplete for {seed}/{dataset}")
    run = f"study_v1_seed_{seed}_{'random' if split == 'test_random' else 'controlled'}"
    folder = ROOT / "paper2" / "results" / run / dataset / model
    common = ["--run-name", run, "--dataset", dataset, "--model", model]
    if phase == "explain":
        # A separately launched seed run may still be filling this directory.
        marker = TRAINING / f"seed_{seed}" / "explain_in_progress"
        deadline = time.monotonic() + 24 * 3600
        while marker.exists() and not settings.ignore_running_marker and not (folder / "metadata.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Inspect the separately launched study at {marker}")
            time.sleep(60)
        if (folder / "metadata.json").exists():
            return
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f"Incomplete output at {folder}")
        if split == "test_leakage_controlled" and identical_splits(dataset):
            source = ROOT / "paper2" / "results" / f"study_v1_seed_{seed}_random" / dataset / model
            reuse_clean_explanations(source, folder, settings)
            print(f"Reused identical clean split for {run} / {dataset} / {model}", flush=True)
            return
        cmd = [*common, "--split", split, "--per-class", str(settings.per_class),
               "--pairs", str(settings.pairs if split == "test_random" else 0),
               "--background", str(settings.background), "--holdout", str(settings.holdout),
               "--permutations", str(settings.permutations), "--lime-samples",
               str(settings.lime_samples), "--repeats", str(settings.repeats),
               "--seed", "42", "--neighbors", "0"]
        if model_root:
            cmd += ["--model-root", str(model_root)]
        print(f"Explain {run} / {dataset} / {model}", flush=True)
        invoke("paper2_explain.py", *cmd)
    elif phase == "repair":
        if not (folder / "metadata.json").exists():
            raise RuntimeError(f"Missing explanation at {folder}")
        invoke("paper2_repair_shap.py", "--run-name", run, "--dataset", dataset, "--model", model)
    elif phase == "controls":
        if not (folder / "metadata.json").exists():
            raise RuntimeError(f"Missing explanation at {folder}")
        marker = TRAINING / f"seed_{seed}" / "controls_in_progress"
        required = ("faithfulness.csv", "conditional_replacement.csv",
                    "conditional_grouped_replacement.csv")
        current = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if current.get("shap_mask_invariance") == "exact" and all((folder / name).exists() for name in required):
            return
        deadline = time.monotonic() + 24 * 3600
        while marker.exists() and not settings.ignore_running_marker:
            current = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if current.get("shap_mask_invariance") == "exact" and all((folder / name).exists() for name in required):
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"Inspect the separately launched controls at {marker}")
            time.sleep(60)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("shap_mask_invariance") != "exact":
            invoke("paper2_repair_shap.py", "--run-name", run, "--dataset", dataset, "--model", model)
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if "reused_from" in meta:
            reuse_clean_controls(folder)
            return
        for script, output, extra in (
                ("paper2_faithfulness.py", "faithfulness.csv", []),
                ("paper2_conditional.py", "conditional_replacement.csv", []),
                ("paper2_conditional.py", "conditional_grouped_replacement.csv", ["--group-categorical"])):
            if not (folder / output).exists():
                print(f"Controls {run} / {dataset} / {model} / {output}", flush=True)
                invoke(script, *common, *extra)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--phase", choices=("explain", "repair", "controls", "evidence"), default="explain")
    p.add_argument("--splits", nargs="+", choices=("random", "controlled"),
                   default=["random", "controlled"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ignore-running-marker", action="store_true")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--background", type=int, default=32)
    p.add_argument("--holdout", type=int, default=256)
    p.add_argument("--permutations", type=int, default=2)
    p.add_argument("--lime-samples", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Worker count must be positive")
    for seed in args.seeds:
        for split in ("test_random", "test_leakage_controlled"):
            label = "random" if split == "test_random" else "controlled"
            if label not in args.splits:
                continue
            run = f"study_v1_seed_{seed}_{label}"
            if args.phase == "evidence":
                base = ROOT / "paper2" / "results" / run
                if not (base / "evidence" / "settings.json").exists():
                    invoke("paper2_evidence.py", "--run-name", run)
                continue
            jobs = [(seed, split, ds, model, args.phase, args)
                    for ds in args.datasets for model in args.models]
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                list(executor.map(job, jobs))


if __name__ == "__main__":
    main()
