"""Paper 2 SHAP/LIME pilot. Reads frozen artifacts, writes only to results/paper2.

The pilot explains attack-class probabilities. LIME uses its standard tabular
discretization. Independent empirical neighbors provide a held-out fidelity
check; they may be weakly local in high dimensions, so effective sample size
is recorded. Feature dependencies are not enforced by either explainer.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS = ROOT / "paper1" / "results"
DATASETS = ("CICIDS2017", "CSE-CIC-IDS2018", "UNSW-NB15", "ToN-IoT")


def read_rows(path, indices):
    """Read only the row groups containing requested rows, preserving order."""
    file = pq.ParquetFile(path)
    indices = np.asarray(indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= file.metadata.num_rows):
        raise IndexError(path)
    out = [None] * len(indices)
    start = 0
    for group in range(file.num_row_groups):
        stop = start + file.metadata.row_group(group).num_rows
        positions = np.flatnonzero((indices >= start) & (indices < stop))
        if len(positions):
            frame = file.read_row_group(group).to_pandas()
            for pos in positions:
                out[pos] = frame.iloc[int(indices[pos] - start)].to_numpy()
        start = stop
    return np.asarray(out, dtype=np.float32)


def load_predictor(dataset, model_name, n_features, model_root=None):
    folder = (Path(model_root) if model_root else RESULTS / "trained_models") / dataset
    if model_name == "rf":
        import joblib
        model = joblib.load(folder / "rf.joblib")
        model.n_jobs = 1
        return lambda x: model.predict_proba(x)[:, 1]
    if model_name == "xgb":
        import xgboost
        model = xgboost.XGBClassifier()
        model.load_model(folder / "xgb.json")
        model.set_params(n_jobs=1)
        return lambda x: model.predict_proba(x)[:, 1]
    import torch
    from torch import nn
    torch.set_num_threads(1)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            previous = n_features
            for width in (256, 128, 64):
                layers.extend((nn.Linear(previous, width), nn.ReLU(), nn.Dropout(0.3)))
                previous = width
            layers.append(nn.Linear(previous, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    model = MLP()
    state = torch.load(folder / "mlp.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()

    def predict(x):
        x = np.array(x, dtype=np.float32, copy=True)
        with torch.inference_mode():
            return np.concatenate([
                torch.sigmoid(model(torch.from_numpy(x[i:i + 2048]))).numpy()
                for i in range(0, len(x), 2048)
            ])
    return predict


def top_overlap(a, b, k):
    k = min(k, len(a))
    # Exclude zero attributions so padding cannot inflate overlap.
    aa = {i for i in np.argsort(-np.abs(a), kind="stable")[:k] if abs(a[i]) > 1e-12}
    bb = {i for i in np.argsort(-np.abs(b), kind="stable")[:k] if abs(b[i]) > 1e-12}
    return len(aa & bb) / len(aa | bb) if aa | bb else 0.0


def exact_masker(background):
    """Avoid treating numerically close values across tree thresholds as equal."""
    import shap

    class ExactIndependent(shap.maskers.Independent):
        def invariants(self, x):
            return np.equal(np.asarray(x), self.data)

    return ExactIndependent(background, max_samples=len(background))


def lime_holdout(explainer, explanation, x, holdout, predict):
    """Evaluate LIME's linear fit on independent empirical neighbors.

    With continuous discretization, each interpretable coordinate indicates
    whether a row occupies the same bin as the explained observation.
    """
    d = explainer.discretizer
    bins_x = d.discretize(x.copy())
    bins_h = d.discretize(holdout.copy())
    interpretable = (bins_h == bins_x).astype(float)
    distances = np.sqrt(((interpretable - 1) ** 2).sum(axis=1))
    weights = explainer.base.kernel_fn(distances)
    coeff = np.zeros(len(x))
    for feature, weight in explanation.as_map()[1]:
        coeff[feature] = weight
    fitted = explanation.intercept[1] + interpretable @ coeff
    true = predict(holdout)
    weight_sum = weights.sum()
    effective_n = weight_sum ** 2 / np.square(weights).sum()
    mae = np.average(np.abs(fitted - true), weights=weights)
    variance = np.average((true - np.average(true, weights=weights)) ** 2, weights=weights)
    r2 = r2_score(true, fitted, sample_weight=weights) if variance > 1e-12 else np.nan
    return coeff, float(mae), float(r2), float(effective_n)


def run(args):
    import shap
    import lime
    from lime.lime_tabular import LimeTabularExplainer
    from importlib.metadata import version

    dataset = args.dataset
    processed = RESULTS / "processed" / dataset
    names = json.loads((processed / "feature_names.json").read_text(encoding="utf-8"))
    d = len(names)
    masks = json.loads((RESULTS / "feature_taxonomy" /
                        "attackable_feature_mask_v3.json").read_text(encoding="utf-8"))
    attackable = np.array([name in set(masks[dataset]) for name in names], dtype=bool)
    rng = np.random.default_rng(args.seed)
    train_file = processed / "X_train.parquet"
    n_train = pq.ParquetFile(train_file).metadata.num_rows
    train_ids = rng.choice(n_train, min(n_train, args.background + args.holdout), replace=False)
    train = read_rows(train_file, train_ids)
    background = train[:args.background]
    holdout = train[args.background:]
    if len(holdout) < 2:
        raise ValueError("Insufficient training rows for holdout")
    split = args.split
    y = pd.read_parquet(processed / split / "y_test.parquet")["label"].to_numpy()
    selected = []
    categories = pd.read_parquet(processed / split / "attack_category_test.parquet").iloc[:, 0].astype(str).str.strip().to_numpy() if args.category else None
    for label in (0, 1):
        candidates = np.flatnonzero(y == label)
        if categories is not None:
            candidates = candidates[categories[candidates] == args.category]
        selected.extend(rng.choice(candidates, min(args.per_class, len(candidates)), replace=False))
    clean = read_rows(processed / split / "X_test.parquet", selected)
    observations = [(f"test:{i}", "clean", int(y[i]), x) for i, x in zip(selected, clean)]

    if args.pairs:
        pair_file = RESULTS / "attacks" / dataset / args.attack / "adversarial_examples_sample.parquet"
        pairs = pd.read_parquet(pair_file)
        ids = pairs.sample(n=min(args.pairs, len(pairs)), random_state=args.seed)
        indices = ids["sample_index"].to_numpy(dtype=np.int64)
        original = read_rows(processed / split / "X_test.parquet", indices)
        c = ids[[f"clean_{i}" for i in range(d)]].to_numpy(dtype=np.float32)
        a = ids[[f"adv_{i}" for i in range(d)]].to_numpy(dtype=np.float32)
        if not np.allclose(c, original, rtol=1e-5, atol=1e-6):
            raise ValueError("Saved clean pairs do not match the test split")
        if not np.all(y[indices] == 1):
            raise ValueError("Attack cohort contains non-attack labels")
        for i, xc, xa in zip(indices, c, a):
            observations.extend(((f"test:{i}", "paired_clean", 1, xc),
                                 (f"test:{i}", args.attack, 1, xa)))

    predict = load_predictor(dataset, args.model, d, args.model_root)
    # Confirm restored model outputs against the frozen clean probabilities.
    test_ids = [int(item[0].split(":")[1]) for item in observations if item[1] != args.attack]
    test_x = read_rows(processed / split / "X_test.parquet", test_ids)
    model_root = Path(args.model_root) if args.model_root else RESULTS / "trained_models"
    probs_file = (model_root / dataset /
                  f"probabilities_{args.model}_{split}.parquet")
    saved = read_rows(probs_file, test_ids).reshape(-1)
    difference = float(np.max(np.abs(predict(test_x) - saved)))
    if difference > 5e-4:
        raise ValueError(f"Restored model differs from saved probabilities: {difference}")
    def predict_proba(x):
        p = np.clip(np.asarray(predict(x), dtype=float), 0, 1)
        return np.column_stack((1 - p, p))

    metrics, attrs, pair_metrics, neighbor_metrics = [], [], [], []
    paired_explanations = {}
    start = time.time()
    for sample_id, condition, label, x in observations:
        explanations = {"shap": [], "lime": []}
        prob = float(predict(x[None, :])[0])
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            # Permutation SHAP estimates interventional Shapley values.
            explainer = shap.PermutationExplainer(
                lambda z: predict(z),
                exact_masker(background),
                seed=seed,
            )
            result = explainer(x[None, :], max_evals=args.permutations * (2 * d + 1),
                               silent=True)
            sv = np.asarray(result.values[0], dtype=float)
            add_error = abs(float(result.base_values[0]) + sv.sum() - prob)
            if add_error > 1e-5:
                raise ValueError(f"SHAP additivity error {add_error} for {sample_id}/{condition}")
            explanations["shap"].append(sv)
            lime_exp = LimeTabularExplainer(
                background.astype(float), feature_names=names,
                class_names=["benign", "attack"], mode="classification",
                discretize_continuous=True, random_state=seed,
            ).explain_instance(x.astype(float), predict_proba, labels=(1,),
                               num_features=d, num_samples=args.lime_samples)
            # Recreate the identical discretizer and kernel from the same background.
            lime_base = LimeTabularExplainer(
                background.astype(float), feature_names=names,
                class_names=["benign", "attack"], mode="classification",
                discretize_continuous=True, random_state=seed,
            )
            lv, mae, r2, eff_n = lime_holdout(lime_base, lime_exp, x, holdout, predict)
            explanations["lime"].append(lv)
            metrics.append(dict(sample_id=sample_id, condition=condition, label=label,
                                repeat=repeat, probability=prob, shap_additivity_error=add_error,
                                lime_holdout_mae=mae, lime_holdout_r2=r2,
                                lime_effective_n=eff_n, lime_training_r2=float(lime_exp.score)))
        if condition == "clean":
            for neighbor in range(args.neighbors):
                # Small feature-space changes provide a separate input-sensitivity
                # diagnostic. Leave values already outside [0, 1] unchanged.
                xp = x.copy()
                movable = attackable & (x >= 0) & (x <= 1)
                xp[movable] = np.clip(x[movable] + rng.uniform(
                    -args.neighbor_epsilon, args.neighbor_epsilon, movable.sum()), 0, 1)
                sx = shap.PermutationExplainer(
                    lambda z: predict(z),
                    exact_masker(background),
                    seed=args.seed,
                )(xp[None, :], max_evals=args.permutations * (2 * d + 1), silent=True)
                lx = LimeTabularExplainer(
                    background.astype(float), feature_names=names,
                    class_names=["benign", "attack"], mode="classification",
                    discretize_continuous=True, random_state=args.seed,
                ).explain_instance(xp.astype(float), predict_proba, labels=(1,),
                                   num_features=d, num_samples=args.lime_samples)
                lv = np.zeros(d)
                for j, value in lx.as_map()[1]:
                    lv[j] = value
                prob_change = float(predict(xp[None, :])[0]) - prob
                for method, vector in (("shap", np.asarray(sx.values[0])), ("lime", lv)):
                    neighbor_metrics.append(dict(
                        sample_id=sample_id, neighbor=neighbor, method=method,
                        probability_change=prob_change,
                        top_k_jaccard=top_overlap(explanations[method][0], vector, args.top_k),
                        input_linf=float(np.max(np.abs(xp - x))),
                    ))
        for method, values in explanations.items():
            for repeat, vector in enumerate(values):
                if condition == "paired_clean":
                    paired_explanations[(sample_id, method, repeat)] = (vector, prob)
                elif condition == args.attack:
                    ref, clean_prob = paired_explanations[(sample_id, method, repeat)]
                    denom = np.linalg.norm(ref) * np.linalg.norm(vector)
                    pair_metrics.append(dict(
                        sample_id=sample_id, method=method, repeat=repeat,
                        probability_change=prob - clean_prob,
                        attribution_l1_change=float(np.abs(vector - ref).sum()),
                        top_k_jaccard=top_overlap(ref, vector, args.top_k),
                        cosine_similarity=float(ref @ vector / denom) if denom > 1e-12 else np.nan,
                    ))
                for j, value in enumerate(vector):
                    attrs.append(dict(sample_id=sample_id, condition=condition,
                                      method=method, repeat=repeat, feature_index=j,
                                      feature=names[j], attribution=float(value)))
            if len(values) > 1:
                for repeat in range(1, len(values)):
                    metrics.append(dict(sample_id=sample_id, condition=condition,
                                        label=label, repeat=repeat, stability_method=method,
                                        top_k_jaccard=top_overlap(values[0], values[repeat], args.top_k)))
    out = ROOT / "paper2" / "results" / args.run_name / dataset / args.model
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out / "explanation_metrics.csv", index=False)
    pd.DataFrame(attrs).to_csv(out / "attributions.csv", index=False)
    if pair_metrics:
        pd.DataFrame(pair_metrics).to_csv(out / "paired_explanation_changes.csv", index=False)
    if neighbor_metrics:
        pd.DataFrame(neighbor_metrics).to_csv(out / "input_sensitivity.csv", index=False)
    metadata = dict(vars(args), features=d, background_n=len(background), holdout_n=len(holdout),
                    observations=len(observations), restored_probability_max_error=difference,
                    elapsed_seconds=time.time() - start,
                    versions={p: version(p) for p in ("shap", "lime", "numpy", "scikit-learn")},
                    scale="attack_probability", shap_method="permutation_interventional",
                    shap_mask_invariance="exact",
                    stability="repeat seeds on identical inputs",
                    lime_fidelity="weighted empirical training holdout",
                    limitations="Independent feature masking and LIME neighborhoods may violate dependencies.")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(observations)} observations to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=DATASETS, default="CICIDS2017")
    p.add_argument("--model", choices=("mlp", "rf", "xgb"), default="mlp")
    p.add_argument("--model-root", default=None)
    p.add_argument("--split", choices=("test_random", "test_leakage_controlled"), default="test_random")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--category", default=None, help="Restrict clean samples to this exact saved category")
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--attack", default="pgd_eps0p02")
    p.add_argument("--background", type=int, default=16)
    p.add_argument("--holdout", type=int, default=128)
    p.add_argument("--permutations", type=int, default=2)
    p.add_argument("--lime-samples", type=int, default=500)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--neighbors", type=int, default=1)
    p.add_argument("--neighbor-epsilon", type=float, default=0.001)
    p.add_argument("--run-name", default="pilot")
    args = p.parse_args()
    if args.model_root:
        args.model_root = str(Path(args.model_root).resolve())
    if args.split != "test_random" and args.pairs:
        p.error("Saved adversarial pairs belong to test_random; set --pairs 0 for the other split")
    if min(args.per_class, args.background, args.holdout, args.permutations,
           args.lime_samples, args.repeats, args.top_k) < 1 or args.pairs < 0 or args.neighbors < 0 or args.neighbor_epsilon < 0:
        p.error("Counts must be positive; pairs may be zero")
    if Path(args.run_name).name != args.run_name or Path(args.attack).name != args.attack:
        p.error("Run name and attack must be simple directory names")
    run(args)


if __name__ == "__main__":
    main()
