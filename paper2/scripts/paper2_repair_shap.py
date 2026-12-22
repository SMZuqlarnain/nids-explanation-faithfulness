"""Regenerate legacy SHAP outputs with exact masking and archive originals."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap

from paper2_explain import ROOT, RESULTS, exact_masker, load_predictor, read_rows, top_overlap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", choices=("mlp", "rf", "xgb"), required=True)
    args = p.parse_args()
    if any(Path(s).name != s or s in (".", "..") for s in (args.run_name, args.dataset)):
        p.error("Use simple names")
    folder = ROOT / "paper2" / "results" / args.run_name / args.dataset / args.model
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("shap_mask_invariance") == "exact":
        return
    archive = ROOT / "paper2" / "results" / "study_v1_mask_archive" / args.run_name / args.dataset / args.model
    if archive.exists():
        raise RuntimeError(f"Archive already exists: {archive}")
    processed = RESULTS / "processed" / args.dataset
    names = json.loads((processed / "feature_names.json").read_text(encoding="utf-8"))
    train = processed / "X_train.parquet"
    n = pq.ParquetFile(train).metadata.num_rows
    rng = np.random.default_rng(meta["seed"])
    ids = rng.choice(n, min(n, meta["background"] + meta["holdout"]), replace=False)
    background = read_rows(train, ids)[:meta["background"]]
    predict = load_predictor(args.dataset, args.model, len(names), meta.get("model_root"))
    attrs = pd.read_csv(folder / "attributions.csv")
    metrics = pd.read_csv(folder / "explanation_metrics.csv")
    samples = attrs[["sample_id", "condition"]].drop_duplicates()
    indices = sorted({int(s.split(":")[1]) for s in samples.sample_id})
    clean = read_rows(processed / meta.get("split", "test_random") / "X_test.parquet", indices)
    clean_by_id = dict(zip(indices, clean))
    pairs = None
    if (samples.condition == meta["attack"]).any():
        pairs = pd.read_parquet(RESULTS / "attacks" / args.dataset / meta["attack"] /
                                "adversarial_examples_sample.parquet").set_index("sample_index")
        if not pairs.index.is_unique:
            raise ValueError("Duplicate pair indices")
    vectors, probabilities = {}, {}
    for sample, condition in samples.itertuples(index=False, name=None):
        index = int(sample.split(":")[1])
        if condition in ("clean", "paired_clean"):
            x = clean_by_id[index]
        elif condition == meta["attack"]:
            x = pairs.loc[index, [f"adv_{i}" for i in range(len(names))]].to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unknown condition {condition}")
        prob = float(predict(x[None, :])[0])
        probabilities[sample, condition] = prob
        for repeat in range(meta["repeats"]):
            explainer = shap.PermutationExplainer(lambda z: predict(z), exact_masker(background),
                                                   seed=meta["seed"] + repeat)
            result = explainer(x[None, :], max_evals=meta["permutations"] * (2 * len(names) + 1),
                               silent=True)
            v = np.asarray(result.values[0], dtype=float)
            error = abs(float(result.base_values[0]) + v.sum() - prob)
            if error > 1e-5:
                raise ValueError(f"SHAP additivity error {error} for {sample}/{condition}")
            vectors[sample, condition, repeat] = v
            mask = ((metrics.sample_id == sample) & (metrics.condition == condition)
                    & (metrics.repeat == repeat) & metrics.probability.notna())
            metrics.loc[mask, "shap_additivity_error"] = error
            if repeat:
                mask = ((metrics.sample_id == sample) & (metrics.condition == condition)
                        & (metrics.repeat == repeat) & (metrics.stability_method == "shap"))
                metrics.loc[mask, "top_k_jaccard"] = top_overlap(
                    vectors[sample, condition, 0], v, meta["top_k"])
    shap_rows = []
    for (sample, condition, repeat), vector in vectors.items():
        shap_rows.extend(dict(sample_id=sample, condition=condition, method="shap", repeat=repeat,
                              feature_index=j, feature=names[j], attribution=float(v))
                         for j, v in enumerate(vector))
    attrs = pd.concat([attrs[attrs.method != "shap"], pd.DataFrame(shap_rows)], ignore_index=True)
    paired_file = folder / "paired_explanation_changes.csv"
    paired = pd.read_csv(paired_file) if paired_file.exists() else None
    if paired is not None:
        for i, row in paired[paired.method == "shap"].iterrows():
            sample, repeat = row.sample_id, int(row["repeat"])
            a, b = vectors[sample, "paired_clean", repeat], vectors[sample, meta["attack"], repeat]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            paired.loc[i, "attribution_l1_change"] = np.abs(a - b).sum()
            paired.loc[i, "top_k_jaccard"] = top_overlap(a, b, meta["top_k"])
            paired.loc[i, "cosine_similarity"] = a @ b / denom if denom > 1e-12 else np.nan
    meta["shap_mask_invariance"] = "exact"
    meta["repair_archive"] = str(archive)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        attrs.to_csv(tmp / "attributions.csv", index=False)
        metrics.to_csv(tmp / "explanation_metrics.csv", index=False)
        if paired is not None:
            paired.to_csv(tmp / paired_file.name, index=False)
        (tmp / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        archive.mkdir(parents=True)
        for file in folder.iterdir():
            if file.is_file():
                shutil.copy2(file, archive / file.name)
        # Existing controls depend on the old rankings. Preserve them in the archive.
        for pattern in ("faithfulness*", "conditional*"):
            for file in folder.glob(pattern):
                if file.is_file():
                    file.unlink()
        for file in sorted(tmp.iterdir(), key=lambda f: f.name == "metadata.json"):
            os.replace(file, folder / file.name)
    print(f"Repaired SHAP for {args.run_name}/{args.dataset}/{args.model}")


if __name__ == "__main__":
    main()
