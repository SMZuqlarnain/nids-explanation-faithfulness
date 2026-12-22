"""Standardize random-split category rates to controlled-split composition."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper2_train_seeds import ROOT

RESULTS = ROOT / "paper2" / "results"


def f1_from_rates(label, mass, rates):
    if not np.any((label == 1) & (mass > 0)):
        return np.nan
    tp = np.sum(mass * rates * (label == 1))
    fp = np.sum(mass * rates * (label == 0))
    fn = np.sum(mass * (1 - rates) * (label == 1))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-name", default="shift_decomposition")
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", ".."):
        p.error("Use a simple output name")
    out = RESULTS / args.output_name
    if out.exists():
        p.error("Output exists; choose a new name")
    data = pd.read_csv(RESULTS / "composition" / "category_error.csv")
    rows = []
    for (dataset, model), group in data.groupby(["dataset", "model"]):
        keys = ["category", "label"]
        random = group[group.split == "test_random"].set_index(keys)
        controlled = group[group.split == "test_leakage_controlled"].set_index(keys)
        shared = controlled.index.intersection(random.index)
        target = controlled.loc[shared]
        labels = target.index.get_level_values("label").to_numpy()
        mass = target.n.to_numpy(dtype=float)
        observed = target.predicted_attack_rate.to_numpy()
        reference = random.loc[shared].predicted_attack_rate.to_numpy()
        rows.append(dict(dataset=dataset, model=model,
            controlled_mass_on_shared_categories=float(mass.sum() / controlled.n.sum()),
            controlled_attack_mass_on_shared_categories=float(
                mass[labels == 1].sum() / controlled[controlled.index.get_level_values("label") == 1].n.sum()),
            controlled_f1_shared=f1_from_rates(labels, mass, observed),
            random_rates_at_controlled_mix_f1=f1_from_rates(labels, mass, reference),
            controlled_minus_standardized=f1_from_rates(labels, mass, observed) -
                                         f1_from_rates(labels, mass, reference)))
    out.mkdir()
    pd.DataFrame(rows).to_csv(out / "standardized_f1.csv", index=False)
    print(f"Wrote category-standardized comparison to {out}")


if __name__ == "__main__":
    main()
