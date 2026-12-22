"""Report durable study checkpoints without loading models."""
from pathlib import Path

from paper2_train_seeds import ROOT, TRAINING, DATASETS

RESULTS = ROOT / "paper2" / "results"


def main():
    for seed in (42, 43, 44):
        if seed != 42:
            n = sum((TRAINING / f"seed_{seed}" / "models" / ds / "complete.json").exists()
                    for ds in DATASETS)
            print(f"Training seed {seed}: {n}/4 datasets")
        for split in ("random", "controlled"):
            run = RESULTS / f"study_v1_seed_{seed}_{split}"
            folders = [run / ds / model for ds in DATASETS for model in ("mlp", "rf", "xgb")]
            print(f"Seed {seed} {split}: " + ", ".join(
                f"{label} {sum((f / name).exists() for f in folders)}/12"
                for label, name in (("explanations", "metadata.json"), ("marginal", "faithfulness.csv"),
                                    ("conditional", "conditional_replacement.csv"),
                                    ("grouped", "conditional_grouped_replacement.csv"))))
            print(f"  Evidence: {(run / 'evidence' / 'settings.json').exists()}")


if __name__ == "__main__":
    main()
