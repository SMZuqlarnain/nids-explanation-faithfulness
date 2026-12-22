"""Derive preliminary A/R components from frozen Paper 1 artifacts.

No models are retrained and no attacks are rerun. E and T are deliberately
uncomputed until explanation experiments have been validated.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
ATTACKS = ROOT / "paper1" / "results" / "attacks"
OUT = ROOT / "paper2" / "results"
DATASETS = ("CICIDS2017", "CSE-CIC-IDS2018", "UNSW-NB15", "ToN-IoT")
MODELS = ("mlp", "rf", "xgb")
EPS = (0.005, 0.01, 0.02, 0.05, 0.1)


def main():
    baseline = pd.read_csv(ATTACKS / "master_clean_baseline.csv")
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            clean = baseline[(baseline.dataset == dataset) & (baseline.model == model)]
            if len(clean) != 1:
                raise ValueError(f"Expected one baseline for {dataset}/{model}")
            retention = {}
            for attack in ("fgsm", "pgd"):
                values = []
                for eps in EPS:
                    suffix = str(eps).replace(".", "p")
                    path = ATTACKS / dataset / f"{attack}_eps{suffix}" / "metrics.json"
                    metrics = json.loads(path.read_text(encoding="utf-8"))
                    asr = float(metrics["models"][model]["attack_success_rate"])
                    if not 0 <= asr <= 1:
                        raise ValueError(f"Invalid ASR in {path}")
                    values.append(1 - asr)
                # Trapezoidal integration over linear epsilon, normalized
                # by the span of the observed grid.
                area = sum((EPS[i + 1] - EPS[i]) * (values[i] + values[i + 1]) / 2
                           for i in range(len(EPS) - 1))
                retention[attack] = area / (EPS[-1] - EPS[0])
            for attack in ("deepfool", "cw_l2"):
                path = ATTACKS / dataset / attack / "metrics.json"
                metrics = json.loads(path.read_text(encoding="utf-8"))
                asr = float(metrics["per_model"][model]["attack_success_rate"])
                if not 0 <= asr <= 1:
                    raise ValueError(f"Invalid ASR in {path}")
                retention[attack] = 1 - asr
            rows.append({
                "dataset": dataset,
                "model": model,
                "A_clean_f1": float(clean.iloc[0].clean_f1),
                "R_fgsm_retention": retention["fgsm"],
                "R_pgd_retention": retention["pgd"],
                "R_fixed_budget_mean": (retention["fgsm"] + retention["pgd"]) / 2,
                "R_deepfool_retention": retention["deepfool"],
                "R_cw_retention": retention["cw_l2"],
                "R_four_attack_mean": sum(retention.values()) / 4,
                "threat_model": "white_box_mlp" if model == "mlp" else "mlp_transfer",
                "E": np.nan,
                "T": np.nan,
            })
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "preliminary_components.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {len(rows)} rows to {path}")
    print("E and T remain missing pending explanation experiments.")


if __name__ == "__main__":
    main()
