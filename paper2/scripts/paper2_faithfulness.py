"""Evaluate attribution rankings using matched empirical feature replacement.

This is an offline model diagnostic. Replaced vectors may violate dependencies.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paper2_explain import ROOT, RESULTS, read_rows, load_predictor


def evaluate_ranking(x, attribution, donors, predict, ks, rng, random_repeats=10):
    """Compare ranked, reversed and random feature sets using the same donors."""
    d = len(x)
    order = np.argsort(-np.abs(attribution), kind="stable")
    original = float(predict(x[None, :])[0])
    batches, keys = [], []
    for k in ks:
        if k > d:
            continue
        selections = [("top", order[:k]), ("bottom", order[-k:])]
        selections.extend(("random", rng.choice(d, k, replace=False))
                          for _ in range(random_repeats))
        for control, indices in selections:
            masked = np.repeat(x[None, :], len(donors), axis=0)
            masked[:, indices] = donors[:, indices]
            batches.append(masked)
            keys.append((k, control))
    if not batches:
        return []
    predictions = np.asarray(predict(np.concatenate(batches)), dtype=float)
    changes = {}
    for (k, control), changed in zip(keys, predictions.reshape(len(keys), len(donors))):
        changes.setdefault((k, control), []).append((np.mean(original - changed),
                                                     np.mean(np.abs(original - changed))))
    rows = []
    for (k, control), values in changes.items():
        signed, absolute = np.mean(values, axis=0)
        rows.append(dict(k=k, selection=control, probability=original,
                         mean_signed_drop=float(signed),
                         mean_absolute_change=float(absolute)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", choices=("mlp", "rf", "xgb"), required=True)
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--donors", type=int, default=32)
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if (Path(args.run_name).name != args.run_name or Path(args.dataset).name != args.dataset
            or min(args.k) < 1 or args.donors < 1 or args.random_repeats < 1):
        parser.error("Use simple names and positive sizes")
    run = ROOT / "paper2" / "results" / args.run_name / args.dataset / args.model
    output = run / "faithfulness.csv"
    if output.exists():
        parser.error("Faithfulness output already exists; preserve the previous evaluation")
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    processed = RESULTS / "processed" / args.dataset
    names = json.loads((processed / "feature_names.json").read_text(encoding="utf-8"))
    train = processed / "X_train.parquet"
    rng = np.random.default_rng(args.seed)
    n = pq.ParquetFile(train).metadata.num_rows
    donors = read_rows(train, rng.choice(n, min(n, args.donors), replace=False))
    predict = load_predictor(args.dataset, args.model, len(names), meta.get("model_root"))
    attrs = pd.read_csv(run / "attributions.csv")
    pair_path = RESULTS / "attacks" / args.dataset / meta["attack"] / "adversarial_examples_sample.parquet"
    pairs = None
    if (attrs.condition == meta["attack"]).any():
        pairs = pd.read_parquet(pair_path).set_index("sample_index")
        if not pairs.index.is_unique:
            raise ValueError("Duplicate paired sample indices")
    indices = sorted({int(s.split(":")[1]) for s in attrs.sample_id})
    clean = read_rows(processed / meta.get("split", "test_random") / "X_test.parquet", indices)
    clean_by_id = dict(zip(indices, clean))
    rows = []
    for (sample_id, condition, method, repeat), group in attrs.groupby(
            ["sample_id", "condition", "method", "repeat"], sort=True):
        group = group.sort_values("feature_index")
        if list(group.feature_index) != list(range(len(names))) or list(group.feature) != names:
            raise ValueError("Attribution feature order differs from frozen data")
        index = int(sample_id.split(":")[1])
        if condition in ("clean", "paired_clean"):
            x = clean_by_id[index]
        elif condition == meta["attack"]:
            x = pairs.loc[index, [f"adv_{i}" for i in range(len(names))]].to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unknown condition {condition}")
        # Identical random feature controls across methods and repeats for each flow.
        control_rng = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
        for row in evaluate_ranking(x, group.attribution.to_numpy(), donors, predict,
                                    sorted(set(args.k)), control_rng, args.random_repeats):
            rows.append(dict(sample_id=sample_id, condition=condition, method=method,
                             repeat=repeat, **row))
    pd.DataFrame(rows).to_csv(output, index=False)
    (run / "faithfulness_metadata.json").write_text(json.dumps(
        dict(seed=args.seed, donors=len(donors), random_repeats=args.random_repeats, k=sorted(set(args.k)),
             method="training donor replacement; absolute attribution ranking",
             limitation="Marginal replacement can violate feature dependencies."), indent=2),
        encoding="utf-8")
    print(f"Wrote {len(rows)} controlled comparisons to {output}")


if __name__ == "__main__":
    main()
