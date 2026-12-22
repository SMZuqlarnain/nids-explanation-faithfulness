"""Collect study evidence across training seeds with completeness checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from paper2_train_seeds import ROOT, TRAINING, DATASETS

RESULTS = ROOT / "paper2" / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--output-name", default="study_v1_summary")
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", ".."):
        p.error("Use a simple output name")
    out = RESULTS / args.output_name
    if out.exists():
        p.error("Output exists; choose a new name")
    tables = {name: [] for name in ("faithfulness_contrasts", "conditional_contrasts", "paired_drift")}
    missing, performance = [], []
    for seed in args.seeds:
        model_root = (ROOT / "paper1" / "results" / "trained_models" if seed == 42
                      else TRAINING / f"seed_{seed}" / "models")
        for dataset in DATASETS:
            metrics = model_root / dataset / "clean_metrics.json"
            if metrics.exists():
                report = json.loads(metrics.read_text(encoding="utf-8"))["models"]
                for model, data in report.items():
                    for split in ("test_random", "test_leakage_controlled"):
                        scores = data["evaluations"][split]["at_calibrated"]
                        performance.append(dict(seed=seed, dataset=dataset, model=model, split=split,
                            threshold=data["calibrated_threshold"], f1=scores["f1"],
                            precision=scores["precision"], recall=scores["recall"]))
            else:
                missing.append(str(metrics))
        for split in ("random", "controlled"):
            run = RESULTS / f"study_v1_seed_{seed}_{split}"
            for dataset in DATASETS:
                for model in ("mlp", "rf", "xgb"):
                    folder = run / dataset / model
                    for name in ("metadata.json", "faithfulness.csv",
                                 "conditional_replacement.csv", "conditional_grouped_replacement.csv"):
                        if not (folder / name).exists():
                            missing.append(str(folder / name))
            for name in tables:
                file = run / "evidence" / f"{name}.csv"
                if not file.exists():
                    missing.append(str(file))
                    continue
                try:
                    df = pd.read_csv(file)
                except pd.errors.EmptyDataError:
                    continue
                if not df.empty:
                    df["seed"], df["split"] = seed, split
                    tables[name].append(df)
    if missing and not args.allow_incomplete:
        raise RuntimeError(f"{len(missing)} outputs missing; first is {missing[0]}")
    out.mkdir()
    for name, parts in tables.items():
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(out / f"{name}_by_seed.csv", index=False)
        keys = [c for c in ("dataset", "model", "split", "condition", "method", "k", "unit",
                            "mode", "contrast", "status", "metric") if c in df]
        summary = df.groupby(keys, dropna=False)["mean"].agg(
            seed_count="count", mean_across_seeds="mean", sd_across_seeds="std",
            min_seed="min", max_seed="max").reset_index()
        summary.to_csv(out / f"{name}_seed_summary.csv", index=False)
    pd.DataFrame(performance).to_csv(out / "performance_by_seed.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(dict(seeds=args.seeds, complete=not missing,
        missing=missing, note="Across-seed SD is descriptive; the same flows recur across seeds."),
        indent=2), encoding="utf-8")
    print(f"Wrote summary to {out}, missing outputs {len(missing)}")
    if not missing and args.seeds == [42, 43, 44] and not (RESULTS / "study_v1_quality").exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "paper2_quality.py")],
                       cwd=ROOT, check=True)
    if not missing and args.seeds == [42, 43, 44] and not (RESULTS / "study_v1_interaction").exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "paper2_interaction.py")],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
