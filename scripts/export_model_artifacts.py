from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fakejob.metrics import classification_metrics
from fakejob.text import combine_job_fields

SEED = 42


def main() -> None:
    data_path = ROOT / "fake_job_postings.csv"
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading EMSCAD dataset for artifact export...")
    frame = pd.read_csv(data_path, low_memory=False).drop_duplicates().reset_index(drop=True)
    texts = [combine_job_fields(r) for r in frame.to_dict(orient="records")]
    labels = frame["fraudulent"].astype(int).to_numpy()

    # Stratified Train/Val/Test split
    dev_idx, test_idx = train_test_split(
        np.arange(len(labels)), test_size=0.20, random_state=SEED, stratify=labels
    )
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=0.25, random_state=SEED, stratify=labels[dev_idx]
    )

    print("Fitting Full TF-IDF Vectorizer...")
    full_vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=60000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_matrix = full_vectorizer.fit_transform([texts[i] for i in train_idx])
    val_matrix = full_vectorizer.transform([texts[i] for i in val_idx])
    test_matrix = full_vectorizer.transform([texts[i] for i in test_idx])

    # Fit Full Feature Classifier
    print("Fitting Full Feature Classifier...")
    full_classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear"
    )
    full_classifier.fit(train_matrix, labels[train_idx])

    # Feature Optimization via Chi-Square (selecting top 25% most discriminative features)
    n_features = train_matrix.shape[1]
    k_selected = int(n_features * 0.25)
    print(f"Optimizing features with Chi-Square: {n_features} -> {k_selected} features...")
    selector = SelectKBest(chi2, k=k_selected)
    selector.fit(train_matrix, labels[train_idx])

    feature_names = np.asarray(full_vectorizer.get_feature_names_out())
    selected_feature_names = feature_names[selector.get_support()].tolist()

    # Compact Vectorizer using optimized vocabulary
    compact_vectorizer = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        vocabulary={term: i for i, term in enumerate(selected_feature_names)},
        sublinear_tf=True,
        dtype=np.float32,
    )
    opt_train_matrix = compact_vectorizer.fit_transform([texts[i] for i in train_idx])
    opt_val_matrix = compact_vectorizer.transform([texts[i] for i in val_idx])
    opt_test_matrix = compact_vectorizer.transform([texts[i] for i in test_idx])

    # Fit Optimized Classifier
    print("Fitting Optimized Feature Classifier...")
    opt_classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear"
    )
    opt_classifier.fit(opt_train_matrix, labels[train_idx])

    # Calibrated Probability Estimator (Platt Scaling via Sigmoid with 3-fold CV)
    print("Fitting Platt Scaling Calibrator with 3-fold CV on Training Split...")
    calibrator = CalibratedClassifierCV(
        estimator=LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED, solver="liblinear"),
        method="sigmoid",
        cv=3
    )
    calibrator.fit(opt_train_matrix, labels[train_idx])

    # Metrics on untouched test set
    full_test_metrics = classification_metrics(full_classifier, test_matrix, labels[test_idx])
    opt_test_metrics = classification_metrics(opt_classifier, opt_test_matrix, labels[test_idx])
    cal_test_metrics = classification_metrics(calibrator, opt_test_matrix, labels[test_idx])

    print("\n--- Test Metrics ---")
    print(f"Full Feature Model (k={n_features}): F1={full_test_metrics['f1']:.4f}, Recall={full_test_metrics['recall']:.4f}, Precision={full_test_metrics['precision']:.4f}, AUC={full_test_metrics['roc_auc']:.4f}")
    print(f"Optimized Feature Model (k={k_selected}): F1={opt_test_metrics['f1']:.4f}, Recall={opt_test_metrics['recall']:.4f}, Precision={opt_test_metrics['precision']:.4f}, AUC={opt_test_metrics['roc_auc']:.4f}")
    print(f"Calibrated Optimized Model: F1={cal_test_metrics['f1']:.4f}, Recall={cal_test_metrics['recall']:.4f}, Precision={cal_test_metrics['precision']:.4f}, AUC={cal_test_metrics['roc_auc']:.4f}")

    # Save artifacts
    print("\nSaving model artifacts to models/...")
    
    # 1. Full text model
    joblib.dump({
        "vectorizer": full_vectorizer,
        "selector": None,
        "classifier": full_classifier,
        "feature_names": feature_names.tolist(),
    }, models_dir / "fake_job_text_model.pkl", compress=3)

    # 2. Optimized feature model (compact 15,000 feature vectorizer directly outputs selected features)
    joblib.dump({
        "vectorizer": compact_vectorizer,
        "selector": None,
        "classifier": opt_classifier,
        "calibrator": calibrator,
        "feature_names": selected_feature_names,
    }, models_dir / "optimized_feature_model.pkl", compress=3)

    # 3. Standalone feature selector
    joblib.dump(selector, models_dir / "feature_selector.pkl", compress=3)

    # 4. Standalone text vectorizer
    joblib.dump(compact_vectorizer, models_dir / "text_vectorizer.pkl", compress=3)

    # 5. Standalone probability calibrator
    joblib.dump(calibrator, models_dir / "probability_calibrator.pkl", compress=3)

    # 6. Comprehensive metadata JSON
    metadata = {
        "project": "JobGuard AI - Multimodal Recruitment Fraud Detection",
        "version": "2.4.0",
        "experiment": "Feature Optimization for Efficient Multimodal Job Recruitment Fraud Detection",
        "seed": SEED,
        "dataset": {
            "name": "Employment Scam Aegean Dataset (EMSCAD)",
            "records": int(len(labels)),
            "fraud_prevalence": float(labels.mean()),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
        },
        "classification_thresholds": {
            "fraudulent": 0.75,
            "suspicious": 0.40,
            "legitimate": 0.00,
            "threshold_logic": "Calibrated fraud probability >= 0.75 -> Fraudulent; 0.40 <= prob < 0.75 -> Suspicious; prob < 0.40 -> Legitimate"
        },
        "preprocessing": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "sublinear_tf": True,
            "lowercase": False,
        },
        "feature_optimization": {
            "method": "Chi-Square (chi2) SelectKBest",
            "full_features_count": n_features,
            "optimized_features_count": k_selected,
            "reduction_percentage": round((1.0 - k_selected / n_features) * 100, 2),
            "top_selected_features": selected_feature_names[:30],
        },
        "evaluation_metrics": {
            "full_feature_model": full_test_metrics,
            "optimized_feature_model": opt_test_metrics,
            "calibrated_model": cal_test_metrics,
        },
        "system_info": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
        }
    }

    # Merge with existing URL model metadata if present
    existing_meta_path = models_dir / "model_metadata.json"
    if existing_meta_path.exists():
        try:
            existing = json.loads(existing_meta_path.read_text(encoding="utf-8"))
            if "url" in existing:
                metadata["url"] = existing["url"]
            if "full_feature_algorithm_comparison" in existing:
                metadata["full_feature_algorithm_comparison"] = existing["full_feature_algorithm_comparison"]
        except Exception:
            pass

    existing_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote metadata to {existing_meta_path}")
    print("All artifacts exported successfully!")


if __name__ == "__main__":
    main()
