"""Describe split composition and frozen-threshold error by attack category."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from paper2_explain import ROOT, RESULTS, DATASETS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-name", default="composition")
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", ".."):
        p.error("Use a simple output name")
    out = ROOT / "paper2" / "results" / args.output_name
    if out.exists():
        p.error("Output exists; choose a new name")
    composition, errors, divergence = [], [], []
    for dataset in DATASETS:
        processed = RESULTS / "processed" / dataset
        models = RESULTS / "trained_models" / dataset
        report = json.loads((models / "clean_metrics.json").read_text(encoding="utf-8"))["models"]
        distributions = {}
        for split in ("train", "val", "test_random", "test_leakage_controlled"):
            if split in ("train", "val"):
                cat = pd.read_parquet(processed / f"attack_category_{split}.parquet").iloc[:, 0]
                y = pd.read_parquet(processed / f"y_{split}.parquet")["label"]
            else:
                cat = pd.read_parquet(processed / split / "attack_category_test.parquet").iloc[:, 0]
                y = pd.read_parquet(processed / split / "y_test.parquet")["label"]
            if len(cat) != len(y):
                raise ValueError(f"Category alignment error {dataset}/{split}")
            cat = cat.fillna("<missing>").astype(str).str.strip()
            frame = pd.DataFrame({"category": cat.to_numpy(), "label": y.to_numpy()})
            counts = frame.groupby(["category", "label"]).size()
            distributions[split] = counts / len(frame)
            for (category, label), n in counts.items():
                composition.append(dict(dataset=dataset, split=split, category=category,
                                        label=label, n=n, fraction=n / len(frame)))
            if split in ("train", "val"):
                continue
            for model in ("mlp", "rf", "xgb"):
                prob = pd.read_parquet(models / f"probabilities_{model}_{split}.parquet").iloc[:, 0].to_numpy()
                if len(prob) != len(frame):
                    raise ValueError("Probability alignment error")
                frame["pred"] = prob >= report[model]["calibrated_threshold"]
                for (category, label), group in frame.groupby(["category", "label"]):
                    errors.append(dict(dataset=dataset, split=split, model=model,
                        category=category, label=label, n=len(group),
                        predicted_attack_rate=float(group.pred.mean())))
        base = distributions["train"]
        for split in ("test_random", "test_leakage_controlled"):
            other = distributions[split]
            a, b = base.align(other, fill_value=0)
            divergence.append(dict(dataset=dataset, split=split,
                category_label_js_distance=float(jensenshannon(a, b, base=2)),
                unseen_category_mass=float(b[a == 0].sum())))
    out.mkdir()
    pd.DataFrame(composition).to_csv(out / "composition.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "category_error.csv", index=False)
    pd.DataFrame(divergence).to_csv(out / "divergence.csv", index=False)
    print(f"Wrote composition audit to {out}")


if __name__ == "__main__":
    main()
