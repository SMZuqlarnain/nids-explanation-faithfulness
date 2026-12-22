"""Summarize controlled faithfulness and matched explanation drift by flow."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper2_explain import ROOT, RESULTS


def interval(values, rng, bootstrap, groups=None):
    """Resample duplicate groups, retaining flow weighting within each draw."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    groups = np.arange(len(values)) if groups is None else np.asarray(groups)
    values, groups = values[valid], groups[valid]
    if not len(values):
        return dict(n=0, n_clusters=0, mean=np.nan, low=np.nan, high=np.nan)
    stats = pd.DataFrame({"value": values, "group": groups}).groupby("group").value.agg(["sum", "count"])
    if len(stats) < 2:
        return dict(n=len(values), n_clusters=len(stats), mean=float(values.mean()),
                    low=np.nan, high=np.nan)
    sums, counts = stats["sum"].to_numpy(), stats["count"].to_numpy()
    means = []
    for _ in range(bootstrap):
        draw = rng.integers(0, len(stats), len(stats))
        means.append(sums[draw].sum() / counts[draw].sum())
    return dict(n=len(values), n_clusters=len(stats), mean=float(values.mean()),
                low=float(np.quantile(means, .025)), high=float(np.quantile(means, .975)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output-name", default="evidence")
    args = p.parse_args()
    if (Path(args.run_name).name != args.run_name or Path(args.output_name).name != args.output_name
            or args.output_name in (".", "..") or args.bootstrap < 1):
        p.error("Use a simple run name and positive bootstrap count")
    run = ROOT / "paper2" / "results" / args.run_name
    out = run / args.output_name
    if out.exists():
        p.error("Evidence output exists; preserve the previous summary")
    rng = np.random.default_rng(args.seed)
    faith_rows, drift_rows, conditional_rows, diagnostics = [], [], [], []
    for path in sorted(run.glob("*/*/faithfulness.csv")):
        dataset, model = path.parent.parent.name, path.parent.name
        meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
        split = meta.get("split", "test_random")
        group_ids = pd.read_parquet(RESULTS / "processed" / dataset / split /
                                    "group_id_test.parquet")["group_id"].to_numpy()
        def clusters(ids):
            return group_ids[[int(s.split(":")[1]) for s in ids]]
        df = pd.read_csv(path)
        # Average repeated explainers within each flow before resampling.
        flow = df.groupby(["sample_id", "condition", "method", "k", "selection"])[
            "mean_absolute_change"].mean().unstack("selection")
        for (condition, method, k), group in flow.groupby(level=["condition", "method", "k"]):
            for control in ("random", "bottom"):
                delta = group["top"] - group[control]
                faith_rows.append(dict(dataset=dataset, model=model, condition=condition,
                                       method=method, k=k, contrast=f"top_minus_{control}",
                                       **interval(delta, rng, args.bootstrap,
                                                  clusters(group.index.get_level_values("sample_id")))))
        for unit, conditional_path in (("feature", path.parent / "conditional_replacement.csv"),
                                       ("group", path.parent / "conditional_grouped_replacement.csv")):
            if not conditional_path.exists():
                continue
            conditional = pd.read_csv(conditional_path)
            diagnostic_cols = [c for c in ("retained_distance", "replaced_features",
                "onehot_violation_rate", "original_onehot_violation", "range_violation_rate",
                "original_range_violation") if c in conditional]
            diagnostic_flow = conditional.groupby(
                ["sample_id", "condition", "method", "k", "mode", "selection"])[diagnostic_cols].mean()
            for keys, values in diagnostic_flow.groupby(
                    level=["condition", "method", "k", "mode", "selection"]):
                diagnostics.append(dict(dataset=dataset, model=model, unit=unit,
                    **dict(zip(("condition", "method", "k", "mode", "selection"), keys)),
                    n=len(values), **values.mean().to_dict()))
            cf = conditional.groupby(["sample_id", "condition", "method", "k", "mode",
                                      "selection"])[["absolute_change", "retained_distance"]].mean()
            for (condition, method, k, mode), group in cf.groupby(
                    level=["condition", "method", "k", "mode"]):
                wide = group["absolute_change"].unstack("selection")
                for control in ("random", "bottom"):
                    conditional_rows.append(dict(dataset=dataset, model=model, condition=condition, unit=unit,
                        method=method, k=k, mode=mode, contrast=f"top_minus_{control}",
                        **interval(wide["top"] - wide[control], rng, args.bootstrap,
                                   clusters(wide.index.get_level_values("sample_id")))))
            paired = cf["absolute_change"].unstack(["mode", "selection"])
            for (condition, method, k), group in paired.groupby(level=["condition", "method", "k"]):
                for control in ("random", "bottom"):
                    delta = ((group[("conditional", "top")] - group[("conditional", control)])
                             - (group[("marginal", "top")] - group[("marginal", control)]))
                    conditional_rows.append(dict(dataset=dataset, model=model, condition=condition,
                        unit=unit, method=method, k=k, mode="conditional_minus_marginal",
                        contrast=f"top_minus_{control}",
                        **interval(delta, rng, args.bootstrap,
                                   clusters(group.index.get_level_values("sample_id")))))
        drift_path = path.parent / "paired_explanation_changes.csv"
        if not drift_path.exists():
            continue
        model_root = Path(meta["model_root"]) if meta.get("model_root") else RESULTS / "trained_models"
        threshold = json.loads((model_root / dataset / "clean_metrics.json")
                               .read_text(encoding="utf-8"))["models"][model]["calibrated_threshold"]
        metrics = pd.read_csv(path.parent / "explanation_metrics.csv")
        probs = metrics[metrics.probability.notna()].groupby(
            ["sample_id", "condition"]).probability.mean().unstack("condition")
        probs = probs.dropna(subset=["paired_clean", meta["attack"]])
        # Positive-label attack cohort. Status is model-specific at its frozen threshold.
        status = pd.Series(np.where(probs.paired_clean < threshold, "clean_missed",
                           np.where(probs[meta["attack"]] < threshold, "evasion", "still_detected")),
                           index=probs.index, name="status")
        drift = pd.read_csv(drift_path).groupby(["sample_id", "method"])[
            ["top_k_jaccard", "attribution_l1_change", "probability_change"]].mean().reset_index()
        drift = drift.join(status, on="sample_id")
        for (method, status_name), group in drift.groupby(["method", "status"]):
            for metric in ("top_k_jaccard", "attribution_l1_change", "probability_change"):
                drift_rows.append(dict(dataset=dataset, model=model, method=method,
                                       status=status_name, metric=metric,
                                       **interval(group[metric], rng, args.bootstrap,
                                                  clusters(group.sample_id))))
    if not faith_rows:
        raise ValueError("Run paper2_faithfulness.py for each model before summarizing")
    out.mkdir()
    pd.DataFrame(faith_rows).to_csv(out / "faithfulness_contrasts.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(out / "paired_drift.csv", index=False)
    pd.DataFrame(conditional_rows).to_csv(out / "conditional_contrasts.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "conditional_diagnostics.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(seed=args.seed, bootstrap=args.bootstrap,
        interval="95% percentile bootstrap over exact-duplicate groups; conditional on frozen models and sample",
        warning="Feature replacement is a diagnostic and may violate feature dependencies."),
        indent=2), encoding="utf-8")
    print(f"Wrote flow-level evidence summaries to {out}")


if __name__ == "__main__":
    main()
