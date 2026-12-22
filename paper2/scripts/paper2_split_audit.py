"""Audit exact-duplicate overlap and frozen clean performance across splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

from paper2_explain import ROOT, RESULTS, DATASETS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-name", default="split_audit")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", ".."):
        p.error("Use a simple output name")
    out = ROOT / "paper2" / "results" / args.output_name
    if out.exists():
        p.error("Output already exists; choose a new name")
    rows = []
    for dataset in args.datasets:
        processed = RESULTS / "processed" / dataset
        models = RESULTS / "trained_models" / dataset
        train = pd.Index(pd.read_parquet(processed / "group_id_train.parquet")["group_id"].unique())
        val = pd.Index(pd.read_parquet(processed / "group_id_val.parquet")["group_id"].unique())
        report = json.loads((models / "clean_metrics.json").read_text(encoding="utf-8"))["models"]
        for split in ("test_random", "test_leakage_controlled"):
            groups = pd.Index(pd.read_parquet(processed / split / "group_id_test.parquet")["group_id"])
            y = pd.read_parquet(processed / split / "y_test.parquet")["label"].to_numpy()
            if len(groups) != len(y):
                raise ValueError(f"Group alignment mismatch for {dataset}/{split}")
            for model in ("mlp", "rf", "xgb"):
                prob = pd.read_parquet(models / f"probabilities_{model}_{split}.parquet").to_numpy().reshape(-1)
                if len(prob) != len(y) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
                    raise ValueError(f"Invalid probabilities for {dataset}/{split}/{model}")
                threshold = float(report[model]["calibrated_threshold"])
                pred = prob >= threshold
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                rows.append(dict(dataset=dataset, split=split, model=model, n=len(y),
                    unique_groups=groups.nunique(), train_overlap_rows=int(groups.isin(train).sum()),
                    validation_overlap_rows=int(groups.isin(val).sum()), threshold=threshold,
                    f1=f1_score(y, pred, zero_division=0),
                    precision=precision_score(y, pred, zero_division=0),
                    recall=recall_score(y, pred, zero_division=0),
                    fpr=fp / (fp + tn) if fp + tn else np.nan))
    out.mkdir()
    pd.DataFrame(rows).to_csv(out / "split_audit.csv", index=False)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
