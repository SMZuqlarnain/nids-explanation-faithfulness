"""Create descriptive figures from a scored Paper 2 run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ROOT = ROOT / "paper2" / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    args = p.parse_args()
    if Path(args.run_name).name != args.run_name:
        p.error("Use a simple run name")
    run = ROOT / args.run_name
    components = pd.read_csv(run / "scores" / "components.csv")
    sensitivity = pd.read_csv(run / "scores" / "weight_sensitivity.csv")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    datasets = list(components.dataset.unique())
    fig, axes = plt.subplots(len(datasets), 1, figsize=(8, 3 * len(datasets)),
                             squeeze=False, constrained_layout=True)
    for ax, dataset in zip(axes[:, 0], datasets):
        subset = components[components.dataset == dataset].copy()
        labels = [f"{r.model.upper()}\n{'white-box' if r.threat_model == 'white_box_mlp' else 'transfer'}"
                  for r in subset.itertuples()]
        for i, (col, color) in enumerate(zip(("A", "E", "R"), ("#3478ad", "#e49b37", "#39946e"))):
            ax.bar([j + (i - 1) * .24 for j in range(len(subset))], subset[col],
                   width=.23, label=col, color=color)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 1.05)
        ax.set_title(dataset)
        ax.set_ylabel("Score")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="outside upper center")
    fig.suptitle(f"Provisional components · {args.run_name}")
    fig.savefig(out / "components.png", dpi=160)
    plt.close(fig)

    # Compare only RF and XGB, which share the MLP-transfer threat model.
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4),
                             squeeze=False, constrained_layout=True)
    plotted = False
    for ax, dataset in zip(axes[0], datasets):
        s = sensitivity[(sensitivity.dataset == dataset)
                        & sensitivity.scenario.str.startswith("grid_")]
        pivot = s.pivot(index=["scenario", "wA", "wE"], columns="model", values="T").reset_index()
        ax.set_title(dataset)
        ax.set_xlabel("Performance weight")
        ax.set_ylabel("Explainability weight")
        ax.set_xlim(-.04, 1.04)
        ax.set_ylim(-.04, 1.04)
        if {"rf", "xgb"}.issubset(pivot.columns):
            plotted = True
            points = ax.scatter(pivot.wA, pivot.wE, c=pivot.rf - pivot.xgb,
                                cmap="coolwarm", vmin=-1, vmax=1, s=48)
        else:
            ax.text(.5, .5, "RF/XGB unavailable", ha="center")
    if plotted:
        fig.colorbar(points, ax=list(axes[0]), label="T(RF) − T(XGB)", shrink=.8)
    fig.suptitle("Weight sensitivity · remaining weight assigned to robustness")
    fig.savefig(out / "tree_weight_sensitivity.png", dpi=160)
    plt.close(fig)
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    main()
