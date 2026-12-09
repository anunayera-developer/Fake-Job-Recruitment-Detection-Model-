"""End-to-End Test Suite for JobGuard AI.

Validates 10 scenarios covering:
- Legitimacy detection
- Fraudulent scam patterns (fees, urgent cash, brand impersonation, chat channels, crypto)
- Independent URL phishing classification (PhiUSIIL)
- Non-penalization of missing metadata
- Multimodal evidence synthesis
- Zero contradictory explanations
"""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import joblib
from fakejob.text import combine_job_fields, explain_text_prediction
from fakejob.explain import build_coherent_explanation
from fakejob.urls import url_feature_frame
import backend.app as app


@pytest.fixture(scope="module")
def text_model():
    return joblib.load(ROOT / "models" / "optimized_feature_model.pkl")


@pytest.fixture(scope="module")
def url_model():
    return joblib.load(ROOT / "models" / "url_phishing_model.pkl")


def test_01_verified_legitimate_software_engineer(text_model):
    """Case 1: Standard professional posting with domain requirements, benefits, clear duties."""
    text = (
        "We are hiring a Senior Software Engineer to design high-throughput backend services. "
        "Minimum 5 years experience in Python, PostgreSQL, and distributed architectures. "
        "Benefits include comprehensive medical insurance, 401(k) matching, and generous PTO. "
        "Candidates will complete a technical interview with our engineering team."
    )
    result = app._analyze_text(text, title="Senior Software Engineer", company="Datasync Global")
    assert result["prediction_category"] == "Genuine"
    assert result["risk_level"] == "low"
    assert result["fraud_probability"] < 0.40
    assert result["genuine_probability"] > 0.60
    assert len(result["red_flags"]) == 0
    # Explanation should contain legitimate indicators and no fee warnings
    assert len(result["explanation"]["fraud_indicators"]) == 0
    assert len(result["explanation"]["legitimate_indicators"]) > 0


def test_02_upfront_registration_fee_scam():
    """Case 2: Demanding advance registration / processing fee is a critical fraud marker."""
    text = (
        "Immediate opening for administrative assistant. Earn 25000 weekly from home. "
        "A mandatory one-time registration fee of 1500 rupees must be paid before training kit dispatch. "
        "Refundable deposit required to confirm candidate slot."
    )
    result = app._analyze_text(text, title="Administrative Assistant", company="Direct Hire")
    assert result["prediction_category"] in ("Potentially Fraudulent", "Suspicious")
    assert result["risk_level"] in ("high", "medium")
    assert result["fraud_probability"] >= 0.75
    # Must have detected the upfront fee flag
    rules = [rf["rule"] for rf in result["red_flags"]]
    assert any("Fee" in r or "Payment" in r for r in rules)
    # Explanation must not claim the description is realistic or contains no fees
    assert len(result["explanation"]["legitimate_indicators"]) == 0


def test_03_unrealistic_daily_cash_zero_experience():
    """Case 3: Unrealistic guaranteed income with zero experience required."""
    text = (
        "Urgent requirement! Data entry operator. No experience needed. Zero qualification required. "
        "Guaranteed income! Earn 5000 daily with simple typing tasks. Work 1 hour earn daily cash."
    )
    result = app._analyze_text(text, title="Data Entry Operator", company="Quick Cash Ltd")
    assert result["prediction_category"] in ("Potentially Fraudulent", "Suspicious")
    assert result["fraud_probability"] >= 0.50
    rules = [rf["rule"] for rf in result["red_flags"]]
    assert any("Disproportionate" in r or "Guarantee" in r or "Earning" in r for r in rules)


def test_04_brand_impersonation_role_anomaly():
    """Case 4: Global enterprise brand name paired with anomalous blue-collar requisition."""
    text = "Immediate hiring for domestic helper and office cleaner at Google corporate branch."
    result = app._analyze_text(text, title="Office Cleaner", company="Google")
    rules = [rf["rule"] for rf in result["red_flags"]]
    assert any("Brand Impersonation" in r for r in rules)
    assert result["fraud_probability"] >= 0.70


def test_05_informal_encrypted_chat_channel():
    """Case 5: Requiring candidate to interview exclusively over Telegram/WhatsApp."""
    text = (
        "Customer support executive needed. Work from anywhere. "
        "Send your resume directly and contact via WhatsApp hr desk for immediate interview."
    )
    result = app._analyze_text(text, title="Customer Support", company="Apex Services")
    rules = [rf["rule"] for rf in result["red_flags"]]
    assert any("Chat" in r for r in rules)


def test_06_unregulated_crypto_payment_channel():
    """Case 6: Demanding payments or financial routing via Cryptocurrency or Wire Transfer."""
    text = (
        "Financial dispatcher role. Receive daily merchant funds and transfer balance via bitcoin "
        "or USDT wallet to designated international addresses. Earn 10% commission on all transfers."
    )
    result = app._analyze_text(text, title="Financial Dispatcher", company="FinTrade")
    assert result["fraud_probability"] >= 0.75
    rules = [rf["rule"] for rf in result["red_flags"]]
    assert any("Payment Channel" in r for r in rules)


def test_07_url_phishing_model_standalone_risk(url_model):
    """Case 7: PhiUSIIL model evaluates suspicious phishing URL independently."""
    suspicious_url = "http://secure-login-account-update.paypal-verify.com.ru/billing/login.php?session=38291"
    features = url_feature_frame([suspicious_url])
    probabilities = url_model["pipeline"].predict_proba(features)[0]
    # Phishing probability index 1
    assert probabilities[1] > 0.50


def test_08_url_legitimate_domain(url_model):
    """Case 8: PhiUSIIL model verifies standard corporate domains as low phishing risk."""
    legit_url = "https://careers.google.com/jobs/results"
    features = url_feature_frame([legit_url])
    probabilities = url_model["pipeline"].predict_proba(features)[0]
    assert probabilities[0] > 0.70  # Legitimate probability


def test_09_omitted_metadata_does_not_falsely_flag_fraud():
    """Case 9: Missing salary or requirements is common in normal postings and must not trigger fraud."""
    minimal_legit_text = (
        "Junior Graphic Designer. We are looking for a creative individual to join our design studio. "
        "You will collaborate on marketing collaterals and social media assets. Portfolio required."
    )
    result = app._analyze_text(minimal_legit_text, title="Junior Graphic Designer", company="Studio Lumina")
    assert result["prediction_category"] == "Genuine"
    assert result["risk_level"] == "low"
    assert len(result["red_flags"]) == 0


def test_10_multimodal_evidence_synthesis():
    """Case 10: Combining text analysis, independent URL assessment, and feature contributions."""
    legit_text = (
        "Site Reliability Engineer. Responsible for uptime, automated deployments, and Kubernetes clusters. "
        "Requires 4+ years in cloud infrastructure, Terraform, and monitoring tools."
    )
    text_res = app._analyze_text(legit_text, title="SRE", company="InfraCloud")
    url_res = app._analyze_url("https://infracloud.example.com/careers/sre")

    explanation = build_coherent_explanation(
        prediction_category=text_res["prediction_category"],
        fraud_probability=text_res["fraud_probability"],
        genuine_probability=text_res["genuine_probability"],
        raw_text=legit_text,
        title="SRE",
        company="InfraCloud",
        url_result=url_res,
        contributing_terms=text_res.get("contributing_terms", []),
    )

    assert "verdict_summary" in explanation
    assert len(explanation["fraud_indicators"]) == 0
    assert len(explanation["legitimate_indicators"]) > 0

