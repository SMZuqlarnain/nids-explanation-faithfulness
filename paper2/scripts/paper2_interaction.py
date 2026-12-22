"""Estimate the split-by-replacement interaction on clean flows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper2_train_seeds import ROOT, DATASETS

RESULTS = ROOT / "paper2" / "results"
PROCESSED = ROOT / "paper1" / "results" / "processed"


def interaction(random, controlled, rng, bootstrap):
    """Bootstrap shared duplicate groups jointly across the two populations."""
    a = random.groupby("group").delta.agg(["sum", "count"])
    b = controlled.groupby("group").delta.agg(["sum", "count"])
    groups = a.index.union(b.index)
    a, b = a.reindex(groups, fill_value=0), b.reindex(groups, fill_value=0)
    if len(groups) < 2:
        return dict(effect=np.nan, low=np.nan, high=np.nan, n_groups=len(groups))
    effect = b["sum"].sum() / b["count"].sum() - a["sum"].sum() / a["count"].sum()
    draws = []
    ac, bc = a["count"].to_numpy(), b["count"].to_numpy()
    av, bv = a["sum"].to_numpy(), b["sum"].to_numpy()
    for _ in range(bootstrap):
        ids = rng.integers(0, len(groups), len(groups))
        na, nb = ac[ids].sum(), bc[ids].sum()
        if na and nb:
            draws.append(bv[ids].sum() / nb - av[ids].sum() / na)
    lo, hi = np.quantile(draws, [.025, .975]) if draws else (np.nan, np.nan)
    return dict(effect=float(effect), low=float(lo), high=float(hi), n_groups=len(groups))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--output-name", default="study_v1_interaction")
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", "..") or args.bootstrap < 1:
        p.error("Use a simple output name and positive bootstrap count")
    out = RESULTS / args.output_name
    if out.exists():
        p.error("Output exists")
    rng = np.random.default_rng(123)
    rows = []
    for seed in args.seeds:
        for dataset in DATASETS:
            for model in ("mlp", "rf", "xgb"):
                for unit, filename in (("feature", "conditional_replacement.csv"),
                                       ("group", "conditional_grouped_replacement.csv")):
                    splits = {}
                    for split, directory in (("random", "test_random"),
                                             ("controlled", "test_leakage_controlled")):
                        file = RESULTS / f"study_v1_seed_{seed}_{split}" / dataset / model / filename
                        df = pd.read_csv(file)
                        df = df[df.condition == "clean"]
                        values = df.groupby(["sample_id", "method", "mode", "selection"]).absolute_change.mean()
                        wide = values.unstack(["mode", "selection"])
                        delta = ((wide[("conditional", "top")] - wide[("conditional", "random")])
                                 - (wide[("marginal", "top")] - wide[("marginal", "random")]))
                        frame = delta.rename("delta").reset_index()
                        indices = frame.sample_id.str.split(":").str[1].astype(int).to_numpy()
                        groups = pd.read_parquet(PROCESSED / dataset / directory /
                                                 "group_id_test.parquet")["group_id"].to_numpy()
                        labels = pd.read_parquet(PROCESSED / dataset / directory /
                                                 "y_test.parquet")["label"].to_numpy()
                        frame["group"], frame["label"] = groups[indices], labels[indices]
                        splits[split] = frame
                    for method in ("shap", "lime"):
                        for label in ("all", 0, 1):
                            a = splits["random"].query("method == @method")
                            b = splits["controlled"].query("method == @method")
                            if label != "all":
                                a, b = a[a.label == label], b[b.label == label]
                            if a.empty or b.empty:
                                continue
                            rows.append(dict(seed=seed, dataset=dataset, model=model, unit=unit,
                                method=method, label=label, n_random=len(a), n_controlled=len(b),
                                identical_sample_groups=bool(set(a.group) == set(b.group)),
                                random_contrast=float(a.delta.mean()),
                                controlled_contrast=float(b.delta.mean()),
                                **interaction(a, b, rng, args.bootstrap)))
    out.mkdir()
    pd.DataFrame(rows).to_csv(out / "split_interaction.csv", index=False)
    print(f"Wrote split interactions to {out}")


if __name__ == "__main__":
    main()
