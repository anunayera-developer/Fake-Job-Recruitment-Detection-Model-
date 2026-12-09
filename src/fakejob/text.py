from __future__ import annotations

import html
import re
from collections.abc import Iterable


TEXT_FIELDS = (
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
)


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value)).lower()
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def combine_job_fields(record: dict[str, object]) -> str:
    parts = []
    for field in TEXT_FIELDS:
        value = normalize_text(record.get(field, ""))
        if value:
            parts.append(f"{field.replace('_', ' ')}: {value}")
    for field in ("telecommuting", "has_company_logo", "has_questions"):
        value = record.get(field)
        if value is not None:
            parts.append(f"{field.replace('_', ' ')}: {value}")
    return " ".join(parts)


def combine_job_records(records: Iterable[dict[str, object]]) -> list[str]:
    return [combine_job_fields(record) for record in records]


def explain_text_prediction(artifact: dict, text: str, top_k: int = 8) -> dict:
    vectorizer = artifact["vectorizer"]
    selector = artifact.get("selector")
    classifier = artifact.get("classifier")
    calibrator = artifact.get("calibrator")

    matrix = vectorizer.transform([text])
    if selector is not None:
        matrix = selector.transform(matrix)

    # Use calibrator if available for properly calibrated probabilities
    if calibrator is not None:
        probabilities = calibrator.predict_proba(matrix)[0]
    elif classifier is not None and hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(matrix)[0]
    else:
        probabilities = [0.5, 0.5]

    names = vectorizer.get_feature_names_out()
    if selector is not None:
        names = names[selector.get_support()]

    # Extract weights for feature attribution
    weights = None
    if classifier is not None and hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    elif calibrator is not None and hasattr(calibrator, "calibrated_classifiers_"):
        first_clf = calibrator.calibrated_classifiers_[0]
        if hasattr(first_clf, "estimator") and hasattr(first_clf.estimator, "coef_"):
            weights = first_clf.estimator.coef_[0]
    elif "base_classifier" in artifact and hasattr(artifact["base_classifier"], "coef_"):
        weights = artifact["base_classifier"].coef_[0]

    contributions = []
    if weights is not None:
        row = matrix.tocoo()
        for index, value in zip(row.col, row.data):
            if index < len(names) and index < len(weights):
                contributions.append({
                    "feature": str(names[index]),
                    "contribution": float(value * weights[index]),
                })
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    return {
        "predicted_class": int(probabilities[1] >= 0.5),
        "fraud_probability": float(probabilities[1]),
        "genuine_probability": float(probabilities[0]),
        "contributing_terms": contributions[:top_k],
        "explanation_note": "Terms are model contributions, not proof of fraud or genuineness.",
    }
