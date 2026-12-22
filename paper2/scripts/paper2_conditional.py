"""Compare marginal and approximate conditional feature replacement.

Donors are observed training rows. Nearest donors are selected using retained
features only. This preserves dependencies approximately and cannot establish
traffic-level validity.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paper2_explain import ROOT, RESULTS, read_rows, load_predictor


def categorical_blocks(names, pool):
    """Infer only one-hot groups whose training-pool rows sum to one."""
    candidates = defaultdict(list)
    for j, name in enumerate(names):
        if "__" in name:
            candidates[name.split("__", 1)[0]].append(j)
    blocks, used = [], set()
    for indices in candidates.values():
        values = pool[:, indices]
        binary = np.all(np.isclose(values, 0) | np.isclose(values, 1))
        if len(indices) > 1 and binary and np.allclose(values.sum(axis=1), 1):
            blocks.append(np.array(indices))
            used.update(indices)
    blocks.extend(np.array([j]) for j in range(len(names)) if j not in used)
    return blocks


def onehot_violations(rows, blocks):
    violations = np.zeros(len(rows), dtype=bool)
    for block in blocks:
        vals = rows[:, block]
        violations |= (~np.isclose(vals.sum(axis=1), 1) |
                       ~np.all(np.isclose(vals, 0) | np.isclose(vals, 1), axis=1))
    return violations


def range_constraints(names, scaler):
    """Map known min/mean/max columns back to their original units."""
    triples = (
        ("Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max"),
        ("Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max"),
        ("Min Packet Length", "Packet Length Mean", "Max Packet Length"),
        ("Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Max"),
        ("Bwd Pkt Len Min", "Bwd Pkt Len Mean", "Bwd Pkt Len Max"),
        ("Pkt Len Min", "Pkt Len Mean", "Pkt Len Max"),
        ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"),
        ("Active Min", "Active Mean", "Active Max"),
        ("Idle Min", "Idle Mean", "Idle Max"),
    )
    source = list(scaler.feature_names_in_)
    constraints = []
    for triple in triples:
        if all(n in names and n in source for n in triple):
            constraints.append([(names.index(n), float(scaler.scale_[source.index(n)]),
                                 float(scaler.min_[source.index(n)])) for n in triple])
    return constraints


def range_violation_rate(rows, constraints):
    if not constraints:
        return np.nan
    violated = np.zeros(len(rows), dtype=bool)
    for triple in constraints:
        raw = np.column_stack([(rows[:, j] - offset) / scale for j, scale, offset in triple])
        tolerance = 1e-4 * np.maximum(1, np.max(np.abs(raw), axis=1))
        violated |= (raw[:, 0] > raw[:, 1] + tolerance) | (raw[:, 1] > raw[:, 2] + tolerance)
    return float(violated.mean())


def replacement_sets(x, attribution, pool, scale, k, donors, random_sets, rng, blocks=None):
    d = len(x)
    blocks = [np.array([j]) for j in range(d)] if blocks is None else blocks
    if not 0 < k < len(blocks):
        raise ValueError("k must leave at least one retained feature group")
    scores = [np.abs(attribution[b]).sum() for b in blocks]
    order = np.argsort(-np.asarray(scores), kind="stable")
    top = order[:k]
    # Match the number and sizes of replaced groups for each control.
    sizes = [len(blocks[i]) for i in top]
    def matched(random):
        picked = []
        for size in sorted(set(sizes)):
            candidates = [i for i in order if len(blocks[i]) == size]
            count = sizes.count(size)
            picked.extend(rng.choice(candidates, count, replace=False) if random
                          else candidates[-count:])
        return np.concatenate([blocks[i] for i in picked])
    selections = [("top", np.concatenate([blocks[i] for i in top])), ("bottom", matched(False))]
    selections += [("random", matched(True)) for _ in range(random_sets)]
    # Squared distances are computed once and restricted to retained coordinates.
    squared = np.square((pool.astype(np.float64) - x) / scale)
    total = squared.sum(axis=1)
    marginal = rng.choice(len(pool), donors, replace=False)
    for selection, indices in selections:
        distance = np.maximum(total - squared[:, indices].sum(axis=1), 0) / (d - len(indices))
        nearest = np.argsort(distance, kind="stable")[:donors]
        for mode, ids in (("marginal", marginal), ("conditional", nearest)):
            replaced = np.repeat(x[None, :], donors, axis=0)
            replaced[:, indices] = pool[np.ix_(ids, indices)]
            yield selection, mode, replaced, float(np.sqrt(distance[ids]).mean()), len(indices)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", choices=("mlp", "rf", "xgb"), required=True)
    p.add_argument("--pool", type=int, default=2048)
    p.add_argument("--donors", type=int, default=8)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--random-sets", type=int, default=5)
    p.add_argument("--group-categorical", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    if (Path(args.run_name).name != args.run_name or Path(args.dataset).name != args.dataset
            or min(args.pool, args.donors, args.k, args.random_sets) < 1):
        p.error("Use simple names and positive sizes")
    folder = ROOT / "paper2" / "results" / args.run_name / args.dataset / args.model
    suffix = "_grouped" if args.group_categorical else ""
    out = folder / f"conditional{suffix}_replacement.csv"
    if out.exists():
        p.error("Output exists; preserve the previous evaluation")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    processed = RESULTS / "processed" / args.dataset
    names = json.loads((processed / "feature_names.json").read_text(encoding="utf-8"))
    train = processed / "X_train.parquet"
    n = pq.ParquetFile(train).metadata.num_rows
    rng = np.random.default_rng(args.seed)
    pool = read_rows(train, rng.choice(n, min(n, args.pool), replace=False))
    if len(pool) < args.donors:
        raise ValueError("Donor count exceeds available pool")
    q10, q90 = np.quantile(pool, [.1, .9], axis=0)
    scale = q90 - q10
    scale = np.where(scale > 1e-8, scale, np.std(pool, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.)
    blocks = categorical_blocks(names, pool) if args.group_categorical else None
    onehot = [b for b in categorical_blocks(names, pool) if len(b) > 1]
    import joblib
    constraints = range_constraints(names, joblib.load(processed / "scaler.joblib"))
    attrs = pd.read_csv(folder / "attributions.csv")
    indices = sorted({int(s.split(":")[1]) for s in attrs.sample_id})
    clean = read_rows(processed / meta.get("split", "test_random") / "X_test.parquet", indices)
    clean_by_id = dict(zip(indices, clean))
    pairs = None
    if (attrs.condition == meta["attack"]).any():
        pairs = pd.read_parquet(RESULTS / "attacks" / args.dataset / meta["attack"] /
                                "adversarial_examples_sample.parquet").set_index("sample_index")
        if not pairs.index.is_unique:
            raise ValueError("Duplicate paired sample indices")
    predict = load_predictor(args.dataset, args.model, len(names), meta.get("model_root"))
    rows = []
    # Average attribution vectors over explainer repeats before ranking.
    for (sample, condition, method), group in attrs.groupby(["sample_id", "condition", "method"]):
        vector = group.groupby("feature_index").attribution.mean().sort_index().to_numpy()
        if len(vector) != len(names):
            raise ValueError("Incomplete attribution vector")
        index = int(sample.split(":")[1])
        if condition in ("clean", "paired_clean"):
            x = clean_by_id[index]
        elif condition == meta["attack"]:
            x = pairs.loc[index, [f"adv_{i}" for i in range(len(names))]].to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unknown condition {condition}")
        control_rng = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
        batches = list(replacement_sets(x, vector, pool, scale, args.k, args.donors,
                                        args.random_sets, control_rng, blocks))
        original = float(predict(x[None, :])[0])
        probabilities = np.asarray(predict(np.concatenate([b[2] for b in batches])), dtype=float)
        offset = 0
        for selection, mode, replaced, distance, n_replaced in batches:
            pred = probabilities[offset:offset + args.donors]
            offset += args.donors
            violations = onehot_violations(replaced, onehot)
            rows.append(dict(sample_id=sample, condition=condition, method=method, k=args.k,
                             selection=selection, mode=mode, retained_distance=distance,
                             replaced_features=n_replaced, onehot_violation_rate=float(violations.mean()),
                             original_onehot_violation=float(onehot_violations(x[None, :], onehot)[0]),
                             range_violation_rate=range_violation_rate(replaced, constraints),
                             original_range_violation=range_violation_rate(x[None, :], constraints),
                             absolute_change=float(np.mean(np.abs(original - pred)))))
    pd.DataFrame(rows).to_csv(out, index=False)
    (folder / f"conditional{suffix}_metadata.json").write_text(json.dumps(dict(vars(args),
        pool_n=len(pool), scale="training 10–90 percentile span with standard deviation fallback",
        range_constraints=len(constraints), inferred_onehot_groups=len(onehot),
        limitation="Nearest-neighbor conditioning is approximate; protocol validity is unverified."),
        indent=2), encoding="utf-8")
    print(f"Wrote conditional controls to {out}")


if __name__ == "__main__":
    main()
