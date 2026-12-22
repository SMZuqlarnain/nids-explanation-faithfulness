"""Create manuscript tables and a figure from a complete study summary."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from paper2_train_seeds import ROOT

RESULTS = ROOT / "paper2" / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="study_v1_summary")
    args = p.parse_args()
    if Path(args.summary).name != args.summary:
        p.error("Use a simple summary name")
    folder = RESULTS / args.summary
    import json
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["complete"]:
        raise RuntimeError("Refusing to present an incomplete study as final")
    out = folder / "manuscript_tables"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(folder / "conditional_contrasts_seed_summary.csv")
    primary = df[(df.condition == "clean") & (df.contrast == "top_minus_random")
                 & (df["mode"] == "conditional_minus_marginal")].copy()
    primary.to_csv(out / "primary_contrasts.csv", index=False)
    interaction = pd.read_csv(RESULTS / "study_v1_interaction" / "split_interaction.csv")
    interaction.to_csv(out / "split_interaction_by_seed.csv", index=False)
    interaction.groupby(["dataset", "model", "unit", "method", "label"])["effect"].agg(
        seed_count="count", mean="mean", sd="std", minimum="min", maximum="max").reset_index().to_csv(
            out / "split_interaction_seed_summary.csv", index=False)
    datasets = list(primary.dataset.unique())
    fig, axes = plt.subplots(2, len(datasets), figsize=(4 * len(datasets), 7),
                             squeeze=False, constrained_layout=True)
    for i, split in enumerate(("random", "controlled")):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            sub = primary[(primary.split == split) & (primary.dataset == dataset)].sort_values(
                ["model", "method", "unit"])
            labels = [f"{r.model} · {r.method} · {r.unit}" for r in sub.itertuples()]
            y = list(range(len(sub)))
            ax.hlines(y, sub.min_seed, sub.max_seed, color="#6485a5", linewidth=2)
            ax.scatter(sub.mean_across_seeds, y, color="#234d72", s=20)
            ax.axvline(0, color="gray", linewidth=.8)
            ax.set_yticks(y, labels, fontsize=7)
            ax.set_title(f"{dataset}\n{split}")
            ax.set_xlabel("Conditional − marginal contrast")
    fig.suptitle("Clean-flow contrast change · points are seed means, lines are seed ranges")
    fig.savefig(out / "primary_contrasts.png", dpi=180)
    plt.close(fig)
    lines = ["# Study result tables", "", "Across-seed ranges are descriptive.",
             "Flow-level bootstrap intervals are in the per-seed evidence tables.", "",
             "| Dataset | Split | Model | Method | Unit | Mean change | Seed range |",
             "|---|---|---|---|---|---:|---:|"]
    for r in primary.itertuples():
        lines.append(f"| {r.dataset} | {r.split} | {r.model} | {r.method} | {r.unit} | "
                     f"{r.mean_across_seeds:.3f} | {r.min_seed:.3f}–{r.max_seed:.3f} |")
    (out / "primary_contrasts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote manuscript tables to {out}")


if __name__ == "__main__":
    main()
