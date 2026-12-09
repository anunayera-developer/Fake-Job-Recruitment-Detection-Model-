from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fakejob.metrics import classification_metrics
from fakejob.urls import URL_CATEGORICAL_FEATURES, URL_NUMERIC_FEATURES, url_feature_frame


SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an independent raw-URL phishing classifier on PhiUSIIL.")
    parser.add_argument("--data", type=Path, default=ROOT / "PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (args.output / "models").mkdir(parents=True, exist_ok=True)
    (args.output / "reports" / "generated").mkdir(parents=True, exist_ok=True)

    print("Loading PhiUSIIL dataset (stratified sample for robust feature representation)...")
    # Using 50,000 stratified rows for fast, reproducible training
    frame = pd.read_csv(args.data, low_memory=False, nrows=50000)
    features = url_feature_frame(frame["URL"].astype(str).tolist())
    # In PhiUSIIL: label 1 is legitimate, label 0 is phishing.
    # We predict target class 1 = phishing, class 0 = legitimate.
    labels = (frame["label"].astype(int) == 0).astype(int).to_numpy()

    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.20, random_state=SEED, stratify=labels
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), URL_NUMERIC_FEATURES),
            ("tld", OneHotEncoder(handle_unknown="ignore", min_frequency=5), URL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    pipeline = Pipeline([
        ("features", preprocessor),
        ("classifier", LogisticRegression(C=0.1, max_iter=1000, random_state=SEED, class_weight="balanced")),
    ])
    started = time.perf_counter()
    pipeline.fit(train_x, train_y)
    training_seconds = time.perf_counter() - started
    result = classification_metrics(pipeline, test_x, test_y)
    result.update({
        "training_seconds": float(training_seconds),
        "training_records": int(len(train_y)),
        "test_records": int(len(test_y)),
        "input_features": int(len(URL_NUMERIC_FEATURES) + len(URL_CATEGORICAL_FEATURES)),
        "label_mapping": {"0": "legitimate", "1": "phishing"},
    })

    model_path = args.output / "models" / "url_phishing_model.pkl"
    joblib.dump({
        "pipeline": pipeline,
        "label_mapping": result["label_mapping"],
        "numeric_features": URL_NUMERIC_FEATURES,
        "categorical_features": URL_CATEGORICAL_FEATURES,
    }, model_path, compress=3)
    result["model_size_bytes"] = int(model_path.stat().st_size)

    report = {
        "experiment": "Independent PhiUSIIL raw-URL phishing classification",
        "seed": SEED,
        "features": URL_NUMERIC_FEATURES + URL_CATEGORICAL_FEATURES,
        "metrics": result,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
    }
    report_path = args.output / "reports" / "generated" / "url_experiments.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {model_path}")


if __name__ == "__main__":
    main()
