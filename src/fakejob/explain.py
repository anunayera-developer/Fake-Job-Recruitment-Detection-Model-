from __future__ import annotations

import re
from typing import Any


FRAUD_PATTERNS = [
    # 1. Advance Fee / Upfront Payment Demands
    (
        r"\b(registration fee|application fee|processing fee|security deposit|caution deposit|training fee|kit charge|refundable fee|pay to apply|pay to join|fee required|fee needed|upfront fee|deposit required)\b",
        "Upfront Payment / Fee Demand",
        "Demanding candidate fees for registration, screening, training, or equipment is a primary indicator of recruitment fraud. Legitimate employers never charge jobseekers.",
    ),
    (
        r"\b(pay|send|transfer|wire|deposit)\b.{0,40}\b(\d+|money|cash|rs|inr|usd|\$|rupees)\b.{0,40}\b(join|apply|register|start|kit|training|laptop|uniform)\b",
        "Advance Monetary Transfer Request",
        "Soliciting upfront monetary transfer or deposit before job commencement violates fair recruitment standards.",
    ),
    # 2. High-Risk Payment Channels
    (
        r"\b(wire transfer|western union|moneygram|cashiers? check|gift card|crypto|bitcoin|usdt|binance|ethereum)\b",
        "High-Risk Unregulated Payment Channel",
        "Payment via cryptocurrency, wire transfer, cashier check, or gift card is typical of money mule operations or advance-fee fraud.",
    ),
    # 3. Off-platform Chat Recruitment
    (
        r"\b(telegram|whatsapp|signal|viber)\b.{0,30}\b(interview|hr|contact|text|message|reach|dm|chat)\b",
        "Informal Encrypted Chat Recruitment",
        "Recruiting or conducting preliminary interviews strictly via private personal chat apps rather than verified corporate email domains.",
    ),
    (
        r"\b(contact via whatsapp|message on telegram|whatsapp number|telegram @\w+)\b",
        "Direct Personal Messaging Funnel",
        "Rerouting applicants to personal messaging platforms evades corporate compliance and dispute audit trails.",
    ),
    # 4. Unrealistic Guarantees with Zero Qualification
    (
        r"\b(no experience|no skills?|zero experience)\b.{0,50}\b(earn|salary|make|daily|guaranteed|day|per day|hourly|fee|rs|\$)\b.{0,40}\b(\d{3,}|\$\d+|rs\s*\d+|rupees|fee)\b",
        "Disproportionate Income vs Qualification",
        "Promising high guaranteed income or rapid daily payouts with zero experience or skill requirements.",
    ),
    (
        r"\b(guaranteed income|earn money fast|instant payout|daily cash|work 1 hour earn)\b",
        "Unrealistic Earning Promise",
        "Promising immediate daily cash returns or quick wealth is typical of task-based or Ponzi recruitment schemes.",
    ),
    # 5. Enterprise Brand Impersonation Mismatch
    (
        r"\b(apple|google|microsoft|amazon|meta|netflix|tesla)\b",
        r"\b(plumber|driver|delivery|cleaner|data entry|typist|receptionist|cashier|helper|gardener|cook)\b",
        "Brand Impersonation / Role Anomaly",
        "Global technology enterprise name paired with blue-collar or clerical tasks without verified corporate requisition identifiers.",
    ),
]


def extract_fraud_indicators(
    text: str,
    title: str = "",
    company: str = "",
    url_result: dict[str, Any] | None = None,
    contributing_terms: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    indicators: list[dict[str, str]] = []
    combined = f"{title} {company} {text}".lower()

    # Heuristic rules
    for pattern_tuple in FRAUD_PATTERNS:
        if len(pattern_tuple) == 3:
            pat, rule, desc = pattern_tuple
            if re.search(pat, combined):
                indicators.append({
                    "rule": rule,
                    "description": desc,
                    "severity": "CRITICAL" if "fee" in rule.lower() or "payment" in rule.lower() else "HIGH"
                })
        elif len(pattern_tuple) == 4:
            brand_pat, role_pat, rule, desc = pattern_tuple
            if (re.search(brand_pat, f"{company} {text}".lower()) or re.search(brand_pat, title.lower())) and re.search(role_pat, f"{title} {text}".lower()):
                indicators.append({
                    "rule": rule,
                    "description": desc,
                    "severity": "HIGH"
                })

    # URL Security model findings
    if url_result:
        phish_prob = float(url_result.get("phishing_probability", 0.0))
        if phish_prob >= 0.70:
            indicators.append({
                "rule": "Phishing-Risk Application URL",
                "description": f"The provided application URL demonstrates high-risk phishing indicators (risk score: {phish_prob * 100:.1f}%).",
                "severity": "HIGH"
            })
        elif phish_prob >= 0.40:
            indicators.append({
                "rule": "Suspicious URL Structure",
                "description": f"The application URL contains anomalous domain patterns or non-standard routing (suspicion score: {phish_prob * 100:.1f}%).",
                "severity": "MEDIUM"
            })

    # ML Feature Contributions favoring fraud
    if contributing_terms:
        strong_fraud_terms = [
            t["feature"] for t in contributing_terms
            if t.get("contribution", 0) > 0.15 and len(t["feature"]) > 2
        ]
        if strong_fraud_terms:
            indicators.append({
                "rule": "Statistical NLP Risk Terms",
                "description": f"High statistical model weight on known predatory vocabulary: {', '.join(strong_fraud_terms[:4])}.",
                "severity": "MEDIUM"
            })

    return indicators


def extract_legitimate_indicators(
    text: str,
    title: str = "",
    company: str = "",
    raw_fields: dict[str, Any] | None = None,
    url_result: dict[str, Any] | None = None,
    contributing_terms: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    indicators: list[dict[str, str]] = []
    fields = raw_fields or {}
    desc = fields.get("description", text) or ""
    reqs = fields.get("requirements", "") or ""
    profile = fields.get("company_profile", "") or ""

    if len(desc) >= 200:
        indicators.append({
            "title": "Comprehensive Job Scope",
            "detail": "Advertisement provides a detailed description of duties, expectations, and role parameters.",
        })

    if len(reqs) >= 40:
        indicators.append({
            "title": "Structured Role Requirements",
            "detail": "Listing explicitly details professional experience, educational background, or domain qualifications.",
        })

    if len(profile) >= 50:
        indicators.append({
            "title": "Organizational Profile Disclosed",
            "detail": "Company background, operating industry, and mission are described in detail.",
        })

    if fields.get("has_company_logo") in (1, "1", True):
        indicators.append({
            "title": "Verified Corporate Logo Disclosed",
            "detail": "Employer has included an identifiable organization branding logo.",
        })

    if fields.get("has_questions") in (1, "1", True):
        indicators.append({
            "title": "Formal Applicant Screening Process",
            "detail": "Application includes candidate screening questions aligned with formal HR pipelines.",
        })

    if url_result:
        phish_prob = float(url_result.get("phishing_probability", 0.0))
        if phish_prob < 0.20:
            indicators.append({
                "title": "Legitimate Application URL",
                "detail": "URL conforms to recognized domain structures with standard HTTPS encryption parameters.",
            })

    if contributing_terms:
        strong_genuine_terms = [
            t["feature"] for t in contributing_terms
            if t.get("contribution", 0) < -0.10 and len(t["feature"]) > 2
        ]
        if strong_genuine_terms:
            indicators.append({
                "title": "Domain Professional Vocabulary",
                "detail": f"NLP features align strongly with verified corporate terminology: {', '.join(strong_genuine_terms[:4])}.",
            })

    return indicators


def extract_missing_information(raw_fields: dict[str, Any] | None) -> list[dict[str, str]]:
    missing: list[dict[str, str]] = []
    fields = raw_fields or {}

    if not fields.get("salary_range"):
        missing.append({
            "field": "Salary Range",
            "impact": "Unspecified compensation structure. Common in recruitment, but requires independent offer verification.",
        })

    if not fields.get("company_profile"):
        missing.append({
            "field": "Company Profile",
            "impact": "Employer background or corporate description omitted.",
        })

    if not fields.get("requirements"):
        missing.append({
            "field": "Structured Requirements",
            "impact": "Candidate eligibility credentials and experience requirements omitted.",
        })

    if not fields.get("benefits"):
        missing.append({
            "field": "Employment Benefits",
            "impact": "Healthcare, retirement, or secondary benefits details omitted.",
        })

    return missing


def build_coherent_explanation(
    prediction_category: str,
    fraud_probability: float,
    genuine_probability: float,
    raw_text: str,
    title: str = "",
    company: str = "",
    raw_fields: dict[str, Any] | None = None,
    url_result: dict[str, Any] | None = None,
    contributing_terms: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    fraud_inds = extract_fraud_indicators(
        raw_text, title=title, company=company, url_result=url_result, contributing_terms=contributing_terms
    )
    legit_inds = extract_legitimate_indicators(
        raw_text, title=title, company=company, raw_fields=raw_fields, url_result=url_result, contributing_terms=contributing_terms
    )
    missing_info = extract_missing_information(raw_fields)

    # Contradiction prevention: suppress legitimate indicators for fraud/suspicious predictions
    if prediction_category in ("Potentially Fraudulent", "Fraudulent"):
        # For confirmed fraud, do not display legit indicators to avoid contradictions
        legit_inds = []
    elif prediction_category == "Suspicious" and fraud_inds:
        # For suspicious with detected fraud signals, limit positive framing
        legit_inds = [li for li in legit_inds if li.get("title") not in (
            "Formal Applicant Screening Process", "Verified Corporate Logo Disclosed"
        )]

    # Clean narrative summary based on category
    if prediction_category in ("Potentially Fraudulent", "Fraudulent"):
        verdict_summary = (
            "High-risk predatory signals identified in this recruitment posting. Multiple fraud rules "
            "and statistical anomalies were detected. Candidates are strongly advised not to transfer funds, "
            "pay registration charges, or disclose private financial credentials."
        )
    elif prediction_category == "Suspicious":
        verdict_summary = (
            "Moderate risk profile detected. While some standard recruitment elements may be present, "
            "unusual patterns or verification discrepancies warrant heightened scrutiny. Independently verify the "
            "employer through official registered corporate career portals before proceeding."
        )
    else:
        verdict_summary = (
            "Standard professional recruitment criteria verified. Textual patterns, domain expectations, and "
            "structural attributes match legitimate employment benchmarks with zero predatory payment demands."
        )

    return {
        "verdict_summary": verdict_summary,
        "fraud_indicators": fraud_inds,
        "legitimate_indicators": legit_inds,
        "missing_information": missing_info,
        "contributing_terms": contributing_terms or [],
    }

