"""Compute provisional Paper 2 component scores and weight sensitivity.

Uses clean explanation observations only. Outputs are descriptive and retain
the threat-model label from Paper 1. Missing explanations are never imputed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ROOT = ROOT / "paper2" / "results"
SCENARIOS = {
    "equal": (1/3, 1/3, 1/3),
    "performance": (0.5, 0.2, 0.3),
    "explainability": (0.3, 0.5, 0.2),
    "security": (0.3, 0.2, 0.5),
}


def explanation_components(path):
    df = pd.read_csv(path)
    clean = df[df.condition == "clean"]
    fidelity = clean.groupby("sample_id").lime_holdout_r2.mean()
    stability = clean.pivot_table(index="sample_id", columns="stability_method",
                                  values="top_k_jaccard", aggfunc="mean")
    if not {"shap", "lime"}.issubset(stability.columns):
        raise ValueError(f"Two explanation repeats required in {path}")
    per_sample = pd.concat([fidelity.rename("fidelity_r2"), stability[["shap", "lime"]]], axis=1)
    if per_sample.empty or per_sample.isna().any().any():
        raise ValueError(f"Undefined fidelity or stability in {path}; inspect metrics")
    per_sample["E"] = (0.5 * per_sample.fidelity_r2.clip(0, 1)
                       + 0.25 * per_sample.shap + 0.25 * per_sample.lime)
    return per_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="pilot")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--robustness", choices=("four_attack", "fixed_budget"), default="four_attack")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.bootstrap < 1:
        parser.error("Use a simple run name and positive bootstrap count")
    run = ROOT / args.run_name
    base = pd.read_csv(ROOT / "preliminary_components.csv")
    rng = np.random.default_rng(args.seed)
    rows, sensitivity = [], []
    weights = dict(SCENARIOS)
    for a in range(11):
        for e in range(11 - a):
            weights[f"grid_{a}_{e}"] = (a / 10, e / 10, (10 - a - e) / 10)
    for path in sorted(run.glob("*/*/explanation_metrics.csv")):
        dataset, model = path.parent.parent.name, path.parent.name
        meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("split", "test_random") != "test_random":
            raise ValueError("Paper 1 component scores use test_random; score this split separately")
        match = base[(base.dataset == dataset) & (base.model == model)]
        if len(match) != 1:
            raise ValueError(f"Missing baseline: {dataset}/{model}")
        b = match.iloc[0]
        per = explanation_components(path)
        vals = per.E.to_numpy()
        boot = rng.choice(vals, size=(args.bootstrap, len(vals)), replace=True).mean(axis=1)
        e = float(vals.mean())
        r_col = "R_four_attack_mean" if args.robustness == "four_attack" else "R_fixed_budget_mean"
        a, r = float(b.A_clean_f1), float(b[r_col])
        rows.append(dict(dataset=dataset, model=model, n_clean=len(vals), A=a, E=e, R=r,
                         lime_r2=float(per.fidelity_r2.mean()),
                         shap_stability=float(per.shap.mean()), lime_stability=float(per.lime.mean()),
                         E_low=float(np.quantile(boot, .025)), E_high=float(np.quantile(boot, .975)),
                         T_equal=(a + e + r) / 3, threat_model=b.threat_model,
                         robustness_definition=args.robustness))
        for name, (wa, we, wr) in weights.items():
            t = wa * a + we * e + wr * r
            low, high = np.quantile(wa * a + we * boot + wr * r, [.025, .975])
            sensitivity.append(dict(dataset=dataset, model=model, scenario=name,
                                    wA=wa, wE=we, wR=wr, T=t, T_low=low, T_high=high,
                                    threat_model=b.threat_model, robustness_definition=args.robustness))
    if not rows:
        raise ValueError(f"No explanation metrics in {run}")
    out = run / ("scores" if args.robustness == "four_attack" else "scores_fixed_budget")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "components.csv", index=False)
    sens = pd.DataFrame(sensitivity)
    sens["rank_within_threat_model"] = sens.groupby(
        ["dataset", "scenario", "threat_model"])["T"].rank(ascending=False, method="min")
    sens.to_csv(out / "weight_sensitivity.csv", index=False)
    print(f"Wrote {len(rows)} component rows and {len(sens)} weight scenarios to {out}")
    print("Intervals resample clean explanation flows only; A and R are held fixed.")
    print("Ranks are within each threat-model group; MLP and tree scores use different threat models.")


if __name__ == "__main__":
    main()
