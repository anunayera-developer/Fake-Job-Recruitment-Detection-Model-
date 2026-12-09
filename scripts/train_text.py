from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fakejob.metrics import classification_metrics
from fakejob.text import combine_job_fields


SEED = 42


def fit_classifier(train_matrix, labels, selected_count: int):
    if selected_count >= train_matrix.shape[1]:
        selector = None
        selected_train = train_matrix
    else:
        selector = SelectKBest(chi2, k=selected_count).fit(train_matrix, labels)
        selected_train = selector.transform(train_matrix)
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear"
    )
    started = time.perf_counter()
    classifier.fit(selected_train, labels)
    return selector, classifier, time.perf_counter() - started


def apply_selector(selector, matrix):
    return selector.transform(matrix) if selector is not None else matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EMSCAD text baselines and optimize TF-IDF features.")
    parser.add_argument("--data", type=Path, default=ROOT / "fake_job_postings.csv")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--max-features", type=int, default=80000)
    parser.add_argument("--max-validation-f1-drop", type=float, default=0.005)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "models").mkdir(exist_ok=True)
    (args.output / "reports" / "generated").mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.data, low_memory=False)
    frame = frame.drop_duplicates().reset_index(drop=True)
    texts = [combine_job_fields(record) for record in frame.to_dict(orient="records")]
    labels = frame["fraudulent"].astype(int).to_numpy()
    indices = np.arange(len(labels))
    development_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=SEED, stratify=labels
    )
    train_idx, validation_idx = train_test_split(
        development_idx, test_size=0.25, random_state=SEED, stratify=labels[development_idx]
    )

    vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=args.max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform([texts[index] for index in train_idx])
    validation_matrix = vectorizer.transform([texts[index] for index in validation_idx])
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    total_features = int(train_matrix.shape[1])

    validation_results = []
    for fraction in (0.25, 0.50, 0.75, 1.0):
        selected_count = max(1, int(total_features * fraction))
        selector, classifier, fit_seconds = fit_classifier(
            train_matrix, labels[train_idx], selected_count
        )
        result = classification_metrics(
            classifier,
            apply_selector(selector, validation_matrix),
            labels[validation_idx],
        )
        validation_results.append({
            "fraction": fraction,
            "features": selected_count,
            "fit_seconds": fit_seconds,
            **result,
        })
    best_f1 = max(row["f1"] for row in validation_results)
    eligible = [
        row for row in validation_results
        if row["f1"] >= best_f1 - args.max_validation_f1_drop
    ]
    best = min(eligible, key=lambda row: row["features"])

    vectorizer_started = time.perf_counter()
    development_matrix = vectorizer.fit_transform([texts[index] for index in development_idx])
    vectorizer_fit_seconds = time.perf_counter() - vectorizer_started
    test_matrix = vectorizer.transform([texts[index] for index in test_idx])
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    n_development_features = int(development_matrix.shape[1])
    selected_count = min(n_development_features, max(1, int(n_development_features * best["fraction"])))
    test_results = {}
    artifacts = {}

    for name, count in (
        ("full", n_development_features),
        ("optimized", selected_count),
    ):
        fit_started = time.perf_counter()
        if name == "optimized" and count < n_development_features:
            selector = SelectKBest(chi2, k=count).fit(
                development_matrix, labels[development_idx]
            )
            selected_names = feature_names[selector.get_support()].tolist()
            compact_vectorizer = TfidfVectorizer(
                lowercase=False,
                ngram_range=(1, 2),
                min_df=2,
                vocabulary={term: index for index, term in enumerate(selected_names)},
                sublinear_tf=True,
                dtype=np.float32,
            )
            compact_matrix = compact_vectorizer.fit_transform(
                [texts[index] for index in development_idx]
            )
            selector = None
            classifier = LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear"
            )
            classifier_started = time.perf_counter()
            classifier.fit(compact_matrix, labels[development_idx])
            classifier_fit_seconds = time.perf_counter() - classifier_started
            model_vectorizer = compact_vectorizer
        else:
            selector, classifier, classifier_fit_seconds = fit_classifier(
                development_matrix, labels[development_idx], count
            )
            model_vectorizer = vectorizer
            selected_names = feature_names.tolist()
        fit_seconds = time.perf_counter() - fit_started
        inference_started = time.perf_counter()
        selected_test = apply_selector(
            selector, model_vectorizer.transform([texts[index] for index in test_idx])
        )
        result = classification_metrics(classifier, selected_test, labels[test_idx])
        inference_seconds = time.perf_counter() - inference_started
        artifact = {
            "vectorizer": model_vectorizer,
            "selector": selector,
            "classifier": classifier,
            "feature_names": selected_names,
        }
        filename = "fake_job_text_model.pkl" if name == "full" else "optimized_feature_model.pkl"
        model_path = args.output / "models" / filename
        joblib.dump(artifact, model_path, compress=3)
        result.update({
            "feature_count": int(count),
            "feature_fraction": float(count / n_development_features),
            "vectorizer_fit_seconds": float(vectorizer_fit_seconds),
            "training_seconds": float(fit_seconds + vectorizer_fit_seconds),
            "classifier_fit_seconds": float(classifier_fit_seconds),
            "prediction_seconds": float(inference_seconds),
            "prediction_seconds_per_record": float(inference_seconds / len(test_idx)),
            "model_size_bytes": int(model_path.stat().st_size),
        })
        test_results[name] = result
        artifacts[name] = artifact

    algorithm_comparison = {}
    for name, estimator in (
        ("logistic_regression", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear")),
        ("multinomial_naive_bayes", MultinomialNB()),
        ("linear_svm", LinearSVC(class_weight="balanced", random_state=SEED)),
    ):
        fit_started = time.perf_counter()
        estimator.fit(development_matrix, labels[development_idx])
        fit_seconds = time.perf_counter() - fit_started
        metrics = classification_metrics(estimator, test_matrix, labels[test_idx])
        algorithm_comparison[name] = {
            "feature_count": n_development_features,
            "training_seconds": float(fit_seconds + vectorizer_fit_seconds),
            **metrics,
        }

    joblib.dump(artifacts["optimized"]["vectorizer"], args.output / "models" / "text_vectorizer.pkl", compress=3)
    if artifacts["optimized"]["selector"] is not None:
        joblib.dump(artifacts["optimized"]["selector"], args.output / "models" / "feature_selector.pkl", compress=3)
    metadata = {
        "experiment": "EMSCAD text feature-budget comparison",
        "seed": SEED,
        "split": {"development": 0.8, "train": 0.6, "validation": 0.2, "test": 0.2},
        "selection": "Chi-square SelectKBest, fitted on training partition; choose the smallest feature budget within the configured validation-F1 tolerance of the best budget; final metrics reported on untouched test partition.",
        "max_validation_f1_drop": args.max_validation_f1_drop,
        "vectorizer": {"type": "TfidfVectorizer", "ngram_range": [1, 2], "min_df": 2, "max_features": args.max_features},
        "class_weight": "balanced",
        "validation_feature_budgets": validation_results,
        "selected_fraction": best["fraction"],
        "test_results": test_results,
        "full_feature_algorithm_comparison": algorithm_comparison,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "label_mapping": {"0": "genuine", "1": "fraudulent"},
    }
    report_path = args.output / "reports" / "generated" / "text_experiments.json"
    report_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.output / "models" / "text_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    combined_metadata_path = args.output / "models" / "model_metadata.json"
    combined_metadata = (
        json.loads(combined_metadata_path.read_text(encoding="utf-8"))
        if combined_metadata_path.exists()
        else {}
    )
    combined_metadata["text"] = metadata
    combined_metadata_path.write_text(json.dumps(combined_metadata, indent=2), encoding="utf-8")
    feature_metadata = {
        name: {
            "feature_count": test_results[name]["feature_count"],
            "feature_names": artifacts[name]["feature_names"],
        }
        for name in artifacts
    }
    (args.output / "models" / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, ensure_ascii=False), encoding="utf-8"
    )
    for name, result in test_results.items():
        print(name, json.dumps(result))
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
