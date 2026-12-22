"""Audit study explanation quality and missingness from metric tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper2_train_seeds import ROOT, DATASETS

RESULTS = ROOT / "paper2" / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--output-name", default="study_v1_quality")
    args = p.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in (".", ".."):
        p.error("Use a simple output name")
    out = RESULTS / args.output_name
    if out.exists():
        p.error("Output exists")
    rows = []
    for seed in args.seeds:
        for split in ("random", "controlled"):
            for dataset in DATASETS:
                for model in ("mlp", "rf", "xgb"):
                    folder = RESULTS / f"study_v1_seed_{seed}_{split}" / dataset / model
                    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                    df = pd.read_csv(folder / "explanation_metrics.csv")
                    fits = df[df.probability.notna()]
                    if meta.get("shap_mask_invariance") != "exact":
                        raise ValueError(f"Legacy SHAP masking at {folder}")
                    if fits.shap_additivity_error.max() > 1e-5:
                        raise ValueError(f"SHAP additivity failed at {folder}")
                    for condition, group in fits.groupby("condition"):
                        rows.append(dict(seed=seed, split=split, dataset=dataset, model=model,
                            condition=condition, flows=group.sample_id.nunique(), fits=len(group),
                            undefined_lime_r2=int(group.lime_holdout_r2.isna().sum()),
                            negative_lime_r2=int((group.lime_holdout_r2 < 0).sum()),
                            median_effective_n=float(group.lime_effective_n.median()),
                            max_shap_additivity_error=float(group.shap_additivity_error.max()),
                            restoration_error=meta["restored_probability_max_error"],
                            reused=bool(meta.get("reused_from"))))
    out.mkdir()
    pd.DataFrame(rows).to_csv(out / "explanation_quality.csv", index=False)
    print(f"Wrote quality audit to {out}")


if __name__ == "__main__":
    main()
