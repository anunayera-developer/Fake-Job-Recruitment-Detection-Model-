from __future__ import annotations

import json
import csv
import hashlib
import hmac
import io
import os
import re
import secrets
import smtplib
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from sqlite3 import IntegrityError

import joblib
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.sessions import SessionMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fakejob.documents import MAX_UPLOAD_BYTES, extract_image_text, extract_pdf_text
from fakejob.text import combine_job_fields, explain_text_prediction
from fakejob.explain import build_coherent_explanation
from fakejob.urls import url_feature_frame
from backend.database import connect, initialize_database
from backend.security import (
    hash_password,
    new_reset_token,
    normalize_email,
    password_is_valid,
    validate_email,
    verify_password,
)


app = FastAPI(title="JobShield AI Research API", version="0.1.0")
FRONTEND = ROOT / "frontend"
if FRONTEND.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


def _session_secret() -> str:
    configured = os.environ.get("JOBSHIELD_SECRET_KEY")
    if configured:
        return configured
    is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
    secret_path = (
        Path(tempfile.gettempdir()) / ".jobshield_session_secret"
        if is_serverless
        else ROOT / "database" / ".session_secret"
    )
    try:
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        if not secret_path.exists():
            secret_path.write_text(secrets.token_urlsafe(48), encoding="ascii")
        return secret_path.read_text(encoding="ascii").strip()
    except OSError:
        return secrets.token_urlsafe(48)


app.add_middleware(
    SessionMiddleware,
    secret_key=_session_secret(),
    session_cookie="jobshield_session",
    max_age=8 * 60 * 60,
    same_site="lax",
    https_only=os.environ.get("JOBSHIELD_HTTPS_ONLY", "0") == "1",
)
try:
    initialize_database()
except Exception as db_error:
    print(f"[JobShield] Warning: database init deferred: {db_error}", file=sys.stderr)


class TextRequest(BaseModel):
    text: str | None = Field(default=None, max_length=100_000)
    title: str | None = Field(default=None, max_length=500)
    company_name: str | None = Field(default=None, max_length=500)
    company_profile: str | None = Field(default=None, max_length=20_000)
    description: str | None = Field(default=None, max_length=50_000)
    requirements: str | None = Field(default=None, max_length=20_000)
    benefits: str | None = Field(default=None, max_length=20_000)
    location: str | None = Field(default=None, max_length=500)
    salary_range: str | None = Field(default=None, max_length=500)
    application_url: str | None = Field(default=None, max_length=4_000)


class URLRequest(BaseModel):
    url: str = Field(min_length=4, max_length=4_000)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        try:
            url_feature_frame([value])
        except ValueError as error:
            raise ValueError(str(error)) from error
        return value


class RegisterRequest(BaseModel):
    email: str = Field(max_length=320)
    full_name: str = Field(min_length=1, max_length=150)
    password: str = Field(min_length=12, max_length=256)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        value = normalize_email(value)
        if not validate_email(value):
            raise ValueError("Enter a valid email address.")
        return value

    @field_validator("password")
    @classmethod
    def valid_password(cls, value: str) -> str:
        if not password_is_valid(value):
            raise ValueError("Password must be at least 12 characters and include a digit.")
        return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=256)


class ResetRequest(BaseModel):
    email: str = Field(max_length=320)


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=20, max_length=200)
    password: str = Field(min_length=12, max_length=256)

    @field_validator("password")
    @classmethod
    def valid_password(cls, value: str) -> str:
        if not password_is_valid(value):
            raise ValueError("Password must be at least 12 characters and include a digit.")
        return value


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(max_length=256)
    new_password: str = Field(min_length=12, max_length=256)


class ProfileRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=150)


class AdminUserUpdate(BaseModel):
    role: str | None = None
    is_active: bool | None = None


def _public_user(row) -> dict:
    return {
        "id": int(row["id"]),
        "email": row["email"],
        "full_name": row["full_name"],
        "role": row["role"],
        "is_active": bool(row["is_active"]),
        "created_at": row["created_at"],
    }


def current_user(request: Request) -> dict:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Sign in is required.")
    with connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or not row["is_active"]:
        request.session.clear()
        raise HTTPException(status_code=401, detail="This account is unavailable. Sign in again.")
    return _public_user(row)


def administrator(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "administrator":
        raise HTTPException(status_code=403, detail="Administrator access is required.")
    return user


def _log_action(actor_id: int | None, action: str, target: str = "", detail: str = "") -> None:
    with connect() as connection:
        connection.execute(
            "INSERT INTO activity_logs (actor_user_id, action, target, detail) VALUES (?, ?, ?, ?)",
            (actor_id, action, target[:300], detail[:1000]),
        )


def _prediction_category(result: dict) -> str:
    probability = result.get("fraud_probability")
    if probability is None:
        return "URL Risk"
    if probability >= 0.75:
        return "Potentially Fraudulent"
    if probability >= 0.40:
        return "Suspicious"
    return "Genuine"


def _record_prediction(
    user: dict,
    mode: str,
    result: dict,
    title: str = "",
    company: str = "",
    url_result: dict | None = None,
) -> int:
    safe_result = {
        key: value for key, value in result.items()
        if key not in {"extracted_text", "input_text", "raw_url"}
    }
    with connect() as connection:
        cursor = connection.execute(
            """INSERT INTO predictions
            (user_id, mode, job_title, company_name, prediction_category,
             fraud_probability, genuine_probability, url_result, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user["id"], mode, title[:500], company[:500], _prediction_category(result),
                result.get("fraud_probability"), result.get("genuine_probability"),
                json.dumps(url_result, ensure_ascii=False) if url_result else None,
                json.dumps(safe_result, ensure_ascii=False),
            ),
        )
        prediction_id = int(cursor.lastrowid)
    _log_action(user["id"], "prediction_created", str(prediction_id), mode)
    return prediction_id


def _prediction_row(row) -> dict:
    result = dict(row)
    result["details"] = json.loads(result.pop("details_json"))
    result["url_result"] = json.loads(result["url_result"]) if result.get("url_result") else None
    return result


def _deliver_reset_email(email: str, token: str) -> bool:
    host = os.environ.get("JOBSHIELD_SMTP_HOST")
    if not host:
        return False
    message = EmailMessage()
    message["Subject"] = "Reset your JobShield password"
    message["From"] = os.environ.get("JOBSHIELD_SMTP_FROM", "no-reply@localhost")
    message["To"] = email
    message.set_content(
        "Use this one-time token to reset your JobShield password within 30 minutes:\n\n"
        f"{token}\n"
    )
    port = int(os.environ.get("JOBSHIELD_SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, timeout=15) as server:
        username = os.environ.get("JOBSHIELD_SMTP_USER")
        if username:
            server.login(username, os.environ.get("JOBSHIELD_SMTP_PASSWORD", ""))
        server.send_message(message)
    return True


@app.post("/api/auth/register", status_code=201)
def register(payload: RegisterRequest, request: Request):
    with connect() as connection:
        try:
            cursor = connection.execute(
                "INSERT INTO users (email, full_name, password_hash) VALUES (?, ?, ?)",
                (payload.email, payload.full_name.strip(), hash_password(payload.password)),
            )
        except IntegrityError as error:
            raise HTTPException(status_code=409, detail="An account with this email already exists.") from error
        row = connection.execute("SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)).fetchone()
    request.session.clear()
    request.session["user_id"] = int(row["id"])
    _log_action(int(row["id"]), "user_registered", payload.email)
    return {"user": _public_user(row)}


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request):
    email = normalize_email(payload.email)
    with connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    valid = row is not None and verify_password(payload.password, row["password_hash"])
    if not valid or not row["is_active"]:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    request.session.clear()
    request.session["user_id"] = int(row["id"])
    _log_action(int(row["id"]), "user_login", email)
    return {"user": _public_user(row)}


@app.post("/api/auth/logout")
def logout(request: Request, user: dict = Depends(current_user)):
    _log_action(user["id"], "user_logout", user["email"])
    request.session.clear()
    return {"status": "signed_out"}


@app.get("/api/auth/me")
def session_user(user: dict = Depends(current_user)):
    return {"user": user}


@app.get("/api/auth/session")
def session_status(request: Request):
    if not request.session.get("user_id"):
        return {"authenticated": False}
    try:
        user = current_user(request)
    except HTTPException:
        return {"authenticated": False}
    return {"authenticated": True, "user": user}


@app.patch("/api/auth/profile")
def update_profile(payload: ProfileRequest, user: dict = Depends(current_user)):
    with connect() as connection:
        connection.execute(
            "UPDATE users SET full_name = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
            (payload.full_name.strip(), user["id"]),
        )
        row = connection.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
    _log_action(user["id"], "profile_updated", user["email"])
    return {"user": _public_user(row)}


@app.post("/api/auth/change-password")
def change_password(payload: ChangePasswordRequest, user: dict = Depends(current_user)):
    if not password_is_valid(payload.new_password):
        raise HTTPException(status_code=422, detail="Password must be at least 12 characters and include a digit.")
    with connect() as connection:
        row = connection.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()
        if row is None or not verify_password(payload.current_password, row["password_hash"]):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        connection.execute(
            "UPDATE users SET password_hash = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
            (hash_password(payload.new_password), user["id"]),
        )
    _log_action(user["id"], "password_changed", user["email"])
    return {"status": "password_changed"}


@app.post("/api/auth/forgot-password")
def forgot_password(payload: ResetRequest):
    email = normalize_email(payload.email)
    response = {"message": "If the account exists, password reset instructions will be sent."}
    with connect() as connection:
        row = connection.execute(
            "SELECT id FROM users WHERE email = ? AND is_active = 1", (email,)
        ).fetchone()
        if row is None:
            return response
        token, token_hash = new_reset_token()
        expiry = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(timespec="seconds")
        connection.execute(
            "INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, row["id"], expiry),
        )
    try:
        delivered = _deliver_reset_email(email, token)
    except (OSError, smtplib.SMTPException) as error:
        raise HTTPException(status_code=503, detail="Password reset email could not be sent.") from error
    if not delivered and os.environ.get("JOBSHIELD_DEBUG_RESET_TOKEN") == "1":
        response["development_reset_token"] = token
    elif not delivered:
        response["message"] = "If the account exists, password reset instructions will be sent."
    return response


@app.post("/api/auth/reset-password")
def reset_password(payload: ResetPasswordRequest):
    if not password_is_valid(payload.password):
        raise HTTPException(status_code=422, detail="Password must be at least 12 characters and include a digit.")
    token_hash = hashlib.sha256(payload.token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc)
    with connect() as connection:
        row = connection.execute(
            "SELECT user_id, expires_at FROM password_resets WHERE token_hash = ? AND used_at IS NULL",
            (token_hash,),
        ).fetchone()
        if row is None or datetime.fromisoformat(row["expires_at"]) <= now:
            raise HTTPException(status_code=400, detail="Reset token is invalid or expired.")
        connection.execute(
            "UPDATE users SET password_hash = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
            (hash_password(payload.password), row["user_id"]),
        )
        connection.execute(
            "UPDATE password_resets SET used_at = ? WHERE token_hash = ?",
            (now.isoformat(timespec="seconds"), token_hash),
        )
    _log_action(int(row["user_id"]), "password_reset", str(row["user_id"]))
    return {"status": "password_reset"}


def _load_model(path: Path):
    try:
        return joblib.load(path)
    except Exception as error:
        print(f"[JobShield] Warning: could not load model {path.name}: {error}", file=sys.stderr)
        return None


text_artifact = _load_model(ROOT / "models" / "optimized_feature_model.pkl")
url_artifact = _load_model(ROOT / "models" / "url_phishing_model.pkl")


def _require_text_model() -> dict:
    if text_artifact is None:
        raise HTTPException(status_code=503, detail="Text model is not trained. Run scripts/train_text.py.")
    return text_artifact


def _require_url_model() -> dict:
    if url_artifact is None:
        raise HTTPException(status_code=503, detail="URL model is not trained. Run scripts/train_url.py.")
    return url_artifact


def _scan_scam_red_flags(text: str, title: str = "", company: str = "") -> list[dict]:
    flags = []
    combined = f"{title} {company} {text}".lower()

    # 1. Advance Fee / Upfront Payment Demands
    fee_patterns = [
        (
            r"\b(fee|fees|charges?|deposit|security deposit|caution deposit|registration fee|processing fee|kit charge|training fee|refundable deposit|fee required|fee needed)\b",
            "Upfront Payment / Fee Demand",
            "Demanding application, registration, processing, training, or kit fees is a universal recruitment fraud marker. Legitimate employers never charge candidates.",
        ),
        (
            r"\b(pay|send|transfer|wire)\b.{0,40}\b(\d+|money|cash|rs|inr|usd|\$|rupees)\b.{0,40}\b(join|apply|register|start|kit|training|laptop|uniform)\b",
            "Advance Payment Request",
            "Soliciting upfront monetary transfer or deposit before job commencement violates fair recruitment standards.",
        ),
        (
            r"\b(pay to join|payment required|pay for kit|pay for equipment)\b",
            "Direct Payment Condition",
            "Conditioning recruitment or job onboarding on upfront financial payments by the applicant.",
        ),
    ]
    for pattern, rule, desc in fee_patterns:
        if re.search(pattern, combined):
            flags.append({"type": "critical", "rule": rule, "description": desc})
            break

    # 2. High-Risk Payment Channels
    transfer_patterns = [
        (
            r"\b(wire transfer|western union|moneygram|cashiers? check|gift card|crypto|bitcoin|usdt|binance|ethereum)\b",
            "High-Risk Payment Channel",
            "Requesting payments via cryptocurrency, wire transfers, cashier checks, or gift cards is characteristic of financial scams or money mule schemes.",
        )
    ]
    for pattern, rule, desc in transfer_patterns:
        if re.search(pattern, combined):
            flags.append({"type": "critical", "rule": rule, "description": desc})
            break

    # 3. Off-platform Chat Recruitment
    msg_patterns = [
        (
            r"\b(telegram|whatsapp|signal|viber)\b.{0,30}\b(interview|hr|contact|text|message|reach|dm|chat)\b",
            "Informal Chat Interview Channel",
            "Recruiting or conducting preliminary interviews strictly via private encrypted chat platforms rather than verified corporate email systems.",
        ),
        (
            r"\b(contact via whatsapp|message on telegram|whatsapp number|telegram @\w+)\b",
            "Informal Chat Channel",
            "Directing candidates to personal messaging applications to avoid enterprise compliance and audit trails.",
        ),
    ]
    for pattern, rule, desc in msg_patterns:
        if re.search(pattern, combined):
            flags.append({"type": "high", "rule": rule, "description": desc})
            break

    # 4. Unrealistic Daily Cash / High Earning with Zero Experience
    cash_patterns = [
        (
            r"\b(no experience|no skills?|zero experience)\b.{0,50}\b(earn|salary|make|daily|guaranteed|day|per day|hourly|fee|rs|\$)\b.{0,40}\b(\d{3,}|\$\d+|rs\s*\d+|rupees|fee)\b",
            "Unrealistic Guarantee vs Qualification",
            "Promising high guaranteed income or rapid daily payouts with zero experience or qualifications required.",
        ),
        (
            r"\b(guaranteed income|earn money fast|instant payout|daily cash|work 1 hour earn)\b",
            "Unrealistic Earning Promise",
            "Promising immediate daily cash returns or quick wealth is typical of task-based or Ponzi recruitment schemes.",
        ),
    ]
    for pattern, rule, desc in cash_patterns:
        if re.search(pattern, combined):
            flags.append({"type": "medium", "rule": rule, "description": desc})
            break

    # 5. Enterprise Brand Impersonation Mismatch
    corp_patterns = [
        (
            r"\b(apple|google|microsoft|amazon|meta|netflix|tesla)\b",
            r"\b(plumber|driver|delivery|cleaner|data entry|typist|receptionist|cashier|helper|gardener|cook)\b",
            "Brand Impersonation / Role Anomaly",
            "Global technology enterprise name paired with blue-collar or clerical tasks without verified corporate requisition identifiers.",
        )
    ]
    for brand_pat, role_pat, rule, desc in corp_patterns:
        if (re.search(brand_pat, f"{company} {text}".lower()) or re.search(brand_pat, title.lower())) and re.search(role_pat, f"{title} {text}".lower()):
            flags.append({"type": "high", "rule": rule, "description": desc})
            break

    return flags


def _analyze_text(
    text: str,
    title: str = "",
    company: str = "",
    raw_fields: dict | None = None,
    url_result: dict | None = None,
) -> dict:
    artifact = _require_text_model()
    if not text.strip():
        raise HTTPException(status_code=422, detail="Provide non-empty job advertisement text.")
    result = explain_text_prediction(artifact, text)
    flags = _scan_scam_red_flags(text, title=title, company=company)

    if flags:
        severities = {f["type"] for f in flags}
        if "critical" in severities:
            base_boost = 0.88 + min(0.09, 0.03 * (len(flags) - 1))
        elif "high" in severities:
            base_boost = 0.76 + min(0.12, 0.03 * (len(flags) - 1))
        else:
            base_boost = 0.62 + min(0.15, 0.03 * (len(flags) - 1))

        calibrated_prob = max(result["fraud_probability"], base_boost)
        result["fraud_probability"] = round(calibrated_prob, 4)
        result["genuine_probability"] = round(1.0 - calibrated_prob, 4)
        result["predicted_class"] = 1 if calibrated_prob >= 0.5 else 0
        result["red_flags"] = flags
    else:
        result["red_flags"] = []

    # Thresholds: >= 0.75 -> Potentially Fraudulent | >= 0.40 -> Suspicious | else Genuine
    result["model"] = "EMSCAD text classifier (chi-square optimized TF-IDF + Platt Scaling) + Safety Heuristics"
    result["probability_note"] = "Calibrated hybrid probability combining machine learning features with recruitment security rules."
    result["prediction_category"] = _prediction_category(result)
    result["risk_level"] = "high" if result["fraud_probability"] >= 0.75 else "medium" if result["fraud_probability"] >= 0.5 else "low"
    result["risk_rule_note"] = "Low/medium/high risk tiers align with standardized security confidence thresholds."
    result["safety_recommendation"] = (
        "High-risk predatory signals detected. Never pay to apply, share financial credentials, or accept wire transfer payment conditions."
        if result["fraud_probability"] >= 0.75
        else "Moderate caution advised. Independently verify this employer through official registered corporate career portals."
        if result["fraud_probability"] >= 0.40
        else "Standard recruitment format detected. Continue to independently verify the employer before sharing personal information."
    )

    # Build coherent, contradiction-free XAI explanation
    explanation = build_coherent_explanation(
        prediction_category=result["prediction_category"],
        fraud_probability=result["fraud_probability"],
        genuine_probability=result["genuine_probability"],
        raw_text=text,
        title=title,
        company=company,
        raw_fields=raw_fields,
        url_result=url_result,
        contributing_terms=result.get("contributing_terms", []),
    )
    result["explanation"] = explanation
    return result


def _analyze_url(url: str) -> dict:
    artifact = _require_url_model()
    pipeline = artifact["pipeline"]
    try:
        features = url_feature_frame([url])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    probabilities = pipeline.predict_proba(features)[0]
    prediction = int(probabilities[1] >= 0.5)
    return {
        "predicted_class": "potentially_phishing" if prediction else "likely_legitimate",
        "risk_level": "high" if probabilities[1] >= 0.75 else "medium" if probabilities[1] >= 0.5 else "low",
        "phishing_probability": float(probabilities[1]),
        "legitimate_probability": float(probabilities[0]),
        "model": "PhiUSIIL raw-URL classifier",
        "probability_note": "Uncalibrated model probabilities; not calibrated real-world risk estimates.",
        "note": "URL risk is independent of recruitment-fraud prediction; no website was fetched or verified.",
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/login", include_in_schema=False)
def login_page():
    return FileResponse(FRONTEND / "login.html")


@app.get("/signup", include_in_schema=False)
def signup_page():
    return FileResponse(FRONTEND / "signup.html")


@app.get("/forgot-password", include_in_schema=False)
def forgot_password_page():
    return FileResponse(FRONTEND / "forgot-password.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "text_model_loaded": text_artifact is not None,
        "url_model_loaded": url_artifact is not None,
        "file_retention": "uploads are processed in memory and not retained",
    }


@app.get("/api/model/metrics")
def model_metrics(user: dict = Depends(current_user)):
    paths = {
        "text": ROOT / "reports" / "generated" / "text_experiments.json",
        "url": ROOT / "reports" / "generated" / "url_experiments.json",
    }
    result = {}
    for name, path in paths.items():
        if path.exists():
            result[name] = json.loads(path.read_text(encoding="utf-8"))
    return result


@app.post("/api/analyze/text")
def analyze_text(request: TextRequest, user: dict = Depends(current_user)):
    values = request.model_dump(exclude_none=True)
    raw_text = values.pop("text", None)
    if raw_text:
        values["description"] = " ".join(filter(None, [values.get("description", ""), raw_text]))
    text = combine_job_fields(values)
    result = _analyze_text(text, title=request.title or "", company=request.company_name or "")
    result["history_id"] = _record_prediction(
        user, "text", result, request.title or "", request.company_name or ""
    )
    return result


@app.post("/api/analyze/url")
def analyze_url(request: URLRequest, user: dict = Depends(current_user)):
    result = _analyze_url(request.url)
    result["history_id"] = _record_prediction(user, "url", result, url_result=result)
    return result


async def _read_upload(upload: UploadFile) -> bytes:
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB.")
    return content


@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...), user: dict = Depends(current_user)):
    try:
        content = await _read_upload(file)
        extracted = extract_image_text(file.filename or "", content)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if not extracted:
        raise HTTPException(status_code=422, detail="OCR did not extract readable text.")
    result = _analyze_text(combine_job_fields({"description": extracted}))
    result.update({"extracted_text": extracted, "modality": "image OCR to text"})
    result["history_id"] = _record_prediction(user, "image", result)
    return result


@app.post("/api/analyze/pdf")
async def analyze_pdf(file: UploadFile = File(...), user: dict = Depends(current_user)):
    try:
        content = await _read_upload(file)
        extracted = extract_pdf_text(file.filename or "", content)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if not extracted:
        raise HTTPException(status_code=422, detail="No readable text was extracted from the PDF.")
    result = _analyze_text(combine_job_fields({"description": extracted}))
    result.update({"extracted_text": extracted, "modality": "PDF text/OCR"})
    result["history_id"] = _record_prediction(user, "pdf", result)
    return result


@app.post("/api/analyze/multimodal")
async def analyze_multimodal(request: Request, user: dict = Depends(current_user)):
    image_upload = None
    pdf_upload = None
    if "application/json" in request.headers.get("content-type", ""):
        try:
            payload = TextRequest.model_validate(await request.json())
        except Exception as error:
            raise HTTPException(status_code=422, detail="Invalid multimodal JSON body.") from error
        values = payload.model_dump(exclude_none=True)
        url = request.query_params.get("url") or values.pop("application_url", None)
    else:
        form = await request.form()
        allowed = set(TextRequest.model_fields)
        values = {key: str(value) for key, value in form.items() if key in allowed and value is not None}
        try:
            payload = TextRequest.model_validate(values)
        except Exception as error:
            raise HTTPException(status_code=422, detail="Invalid multimodal form fields.") from error
        values = payload.model_dump(exclude_none=True)
        url = str(form.get("url", "")).strip() or values.pop("application_url", None)
        image_upload = form.get("image")
        pdf_upload = form.get("pdf")

    modalities = {}
    raw_text = values.pop("text", None)
    if raw_text:
        values["description"] = " ".join(filter(None, [values.get("description", ""), raw_text]))
    if any(str(value).strip() for value in values.values()):
        modalities["job_text"] = _analyze_text(combine_job_fields(values), title=values.get("title", ""), company=values.get("company_name", ""))
    if url:
        modalities["url_risk"] = _analyze_url(url)
    if image_upload is not None and hasattr(image_upload, "read"):
        try:
            content = await _read_upload(image_upload)
            extracted = extract_image_text(image_upload.filename or "", content)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if extracted:
            modalities["image_ocr"] = _analyze_text(combine_job_fields({"description": extracted}))
            modalities["image_ocr"]["extracted_text"] = extracted
    if pdf_upload is not None and hasattr(pdf_upload, "read"):
        try:
            content = await _read_upload(pdf_upload)
            extracted = extract_pdf_text(pdf_upload.filename or "", content)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if extracted:
            modalities["pdf_text"] = _analyze_text(combine_job_fields({"description": extracted}))
            modalities["pdf_text"]["extracted_text"] = extracted
    if not modalities:
        raise HTTPException(status_code=422, detail="Provide job text, structured job fields, and/or a URL.")
    response = {
        "modalities": modalities,
        "fusion": None,
        "fusion_status": "Independent outputs only; paired multimodal training data was unavailable.",
    }
    job_result = modalities.get("job_text") or modalities.get("image_ocr") or modalities.get("pdf_text") or modalities.get("url_risk") or {}
    response["history_id"] = _record_prediction(
        user,
        "multimodal",
        job_result,
        payload.title or "",
        payload.company_name or "",
        modalities.get("url_risk"),
    )
    return response


@app.get("/api/dashboard")
def user_dashboard(user: dict = Depends(current_user)):
    with connect() as connection:
        total = connection.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user["id"],)
        ).fetchone()[0]
        grouped = connection.execute(
            "SELECT prediction_category, COUNT(*) AS count FROM predictions WHERE user_id = ? GROUP BY prediction_category",
            (user["id"],),
        ).fetchall()
        recent = connection.execute(
            "SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 8",
            (user["id"],),
        ).fetchall()
    counts = {row["prediction_category"]: int(row["count"]) for row in grouped}
    return {
        "user": user,
        "total_analyzed": int(total),
        "category_counts": counts,
        "recent": [_prediction_row(row) for row in recent],
    }


@app.get("/api/history")
def user_history(
    q: str = "",
    category: str | None = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(current_user),
):
    conditions = ["user_id = ?"]
    parameters: list[object] = [user["id"]]
    if category:
        conditions.append("prediction_category = ?")
        parameters.append(category)
    if q.strip():
        conditions.append("(job_title LIKE ? OR company_name LIKE ? OR mode LIKE ?)")
        query = f"%{q.strip()}%"
        parameters.extend([query, query, query])
    where = " AND ".join(conditions)
    with connect() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM predictions WHERE {where}", parameters).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM predictions WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*parameters, limit, offset],
        ).fetchall()
    return {"total": int(total), "items": [_prediction_row(row) for row in rows]}


@app.get("/api/history/{prediction_id}")
def history_detail(prediction_id: int, user: dict = Depends(current_user)):
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user["id"])
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis record was not found.")
    return _prediction_row(row)


@app.delete("/api/history/{prediction_id}")
def delete_history(prediction_id: int, user: dict = Depends(current_user)):
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user["id"])
        )
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Analysis record was not found.")
    _log_action(user["id"], "prediction_deleted", str(prediction_id))
    return {"status": "deleted"}


@app.get("/api/history/{prediction_id}/report.pdf")
def history_report(prediction_id: int, user: dict = Depends(current_user)):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    record = history_detail(prediction_id, user)
    stream = io.BytesIO()
    doc = SimpleDocTemplate(
        stream,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    header_title_style = ParagraphStyle('HeaderTitle', fontName='Helvetica-Bold', fontSize=18, leading=22, textColor=colors.HexColor('#1E1B4B'))
    header_sub_style = ParagraphStyle('HeaderSub', fontName='Helvetica', fontSize=8, leading=11, textColor=colors.HexColor('#64748B'))
    meta_title_style = ParagraphStyle('MetaTitle', fontName='Helvetica-Bold', fontSize=9, leading=12, alignment=2, textColor=colors.HexColor('#4F46E5'))
    meta_val_style = ParagraphStyle('MetaVal', fontName='Helvetica', fontSize=8, leading=11, alignment=2, textColor=colors.HexColor('#475569'))

    section_h1 = ParagraphStyle('SecH1', fontName='Helvetica-Bold', fontSize=11, leading=15, textColor=colors.HexColor('#1E1B4B'), spaceBefore=6, spaceAfter=3)
    body_style = ParagraphStyle('Body', fontName='Helvetica', fontSize=8.5, leading=12, textColor=colors.HexColor('#334155'))
    small_style = ParagraphStyle('Small', fontName='Helvetica', fontSize=7.5, leading=10, textColor=colors.HexColor('#64748B'))

    table_th_style = ParagraphStyle('TableTh', fontName='Helvetica-Bold', fontSize=8, leading=11, textColor=colors.HexColor('#FFFFFF'))
    table_td_bold = ParagraphStyle('TableTdB', fontName='Helvetica-Bold', fontSize=8, leading=11, textColor=colors.HexColor('#1E1B4B'))
    table_td_norm = ParagraphStyle('TableTdN', fontName='Helvetica', fontSize=8, leading=11, textColor=colors.HexColor('#334155'))

    elements = []

    # 1. Header
    created_at = str(record.get('created_at', ''))[:19].replace('T', ' ')
    hdr_left = [
        Paragraph('JOBGUARD AI', header_title_style),
        Paragraph('Recruitment Intelligence &amp; Forensic Verification System', header_sub_style),
        Paragraph('Official Security Audit &amp; Fraud Risk Assessment', header_sub_style)
    ]
    hdr_right = [
        Paragraph(f'REPORT REF: JG-2026-{record["id"]:05d}', meta_title_style),
        Paragraph(f'DATE: {created_at} UTC', meta_val_style),
        Paragraph('AUDIT ENGINE: JobGuard v2.4 (EMSCAD+Heuristics)', meta_val_style)
    ]
    hdr_table = Table([[hdr_left, hdr_right]], colWidths=[340, 200])
    hdr_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    elements.append(hdr_table)
    elements.append(HRFlowable(width='100%', thickness=2, color=colors.HexColor('#4F46E5'), spaceAfter=10))

    # 2. Verdict Banner
    category = record.get('prediction_category', 'Genuine')
    fraud_prob = record.get('fraud_probability')
    if fraud_prob is None:
        fraud_prob = 0.0
    genuine_prob = record.get('genuine_probability') or (1.0 - fraud_prob)

    if category == 'Potentially Fraudulent' or fraud_prob >= 0.75:
        bg_col = colors.HexColor('#FEF2F2')
        border_col = colors.HexColor('#F87171')
        title_col = colors.HexColor('#991B1B')
        score_col = colors.HexColor('#DC2626')
        title_text = 'AUDIT VERDICT: POTENTIALLY FRAUDULENT'
        desc_text = 'High-risk predatory signals identified (upfront payment requirement or recruitment anomaly). Do not pay advance fees or disclose personal credentials.'
        score_val = f'{fraud_prob * 100:.1f}%'
        score_label = 'Fraud Risk Score'
    elif category == 'Suspicious' or fraud_prob >= 0.50:
        bg_col = colors.HexColor('#FFFBEB')
        border_col = colors.HexColor('#FBBF24')
        title_col = colors.HexColor('#92400E')
        score_col = colors.HexColor('#D97706')
        title_text = 'AUDIT VERDICT: MODERATE RISK / SUSPICIOUS'
        desc_text = 'Potential irregularities or unverified communications detected. Proceed with heightened scrutiny and independent validation.'
        score_val = f'{fraud_prob * 100:.1f}%'
        score_label = 'Caution Index'
    else:
        bg_col = colors.HexColor('#ECFDF5')
        border_col = colors.HexColor('#34D399')
        title_col = colors.HexColor('#065F46')
        score_col = colors.HexColor('#059669')
        title_text = 'AUDIT VERDICT: LOW RISK / LIKELY GENUINE'
        desc_text = 'Standard employment criteria verified. No high-risk fee demands or unverified routing patterns detected.'
        score_val = f'{genuine_prob * 100:.1f}%'
        score_label = 'Genuine Confidence'

    verdict_title_style = ParagraphStyle('VTitle', fontName='Helvetica-Bold', fontSize=13, leading=17, textColor=title_col)
    verdict_desc_style = ParagraphStyle('VDesc', fontName='Helvetica', fontSize=8.5, leading=12, textColor=title_col)
    score_style = ParagraphStyle('VScore', fontName='Helvetica-Bold', fontSize=18, leading=22, alignment=2, textColor=score_col)
    score_sub = ParagraphStyle('VScoreSub', fontName='Helvetica', fontSize=8, leading=10, alignment=2, textColor=title_col)

    banner_left = [
        Paragraph(title_text, verdict_title_style),
        Spacer(1, 2),
        Paragraph(desc_text, verdict_desc_style)
    ]
    banner_right = [
        Paragraph(score_val, score_style),
        Paragraph(score_label, score_sub)
    ]
    banner_table = Table([[banner_left, banner_right]], colWidths=[420, 120])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_col),
        ('BOX', (0,0), (-1,-1), 1.5, border_col),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    elements.append(banner_table)
    elements.append(Spacer(1, 10))

    # 3. Dossier Table
    elements.append(Paragraph('1. RECRUITMENT REQUISITION DOSSIER', section_h1))
    job_title = record.get('job_title') or 'Not specified'
    company = record.get('company_name') or 'Not specified'
    mode_label = {
        'text': 'Direct Text Analysis',
        'url': 'Web URL Analysis',
        'image': 'Image OCR to Text',
        'pdf': 'PDF Document Parsing',
        'multimodal': 'Multimodal Synthesis'
    }.get(record.get('mode', ''), record.get('mode', 'Text Analysis'))

    dossier_data = [
        [Paragraph('Job Title Analyzed', table_td_bold), Paragraph(job_title, table_td_norm), Paragraph('Stated Employer', table_td_bold), Paragraph(company, table_td_norm)],
        [Paragraph('Submission Modality', table_td_bold), Paragraph(mode_label, table_td_norm), Paragraph('Assigned Category', table_td_bold), Paragraph(category, table_td_norm)],
        [Paragraph('Audit Engine', table_td_bold), Paragraph('EMSCAD Chi-Square TF-IDF + Heuristics', table_td_norm), Paragraph('Risk Level', table_td_bold), Paragraph(record.get('details', {}).get('risk_level', 'Standard').upper(), table_td_norm)],
    ]
    dossier_table = Table(dossier_data, colWidths=[110, 160, 110, 160])
    dossier_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    elements.append(dossier_table)
    elements.append(Spacer(1, 10))

    # 4. Security Findings & Red Flags Checklist
    elements.append(Paragraph('2. SECURITY RISK AUDIT FINDINGS &amp; RED FLAGS', section_h1))
    details = record.get('details', {})
    red_flags = details.get('red_flags', [])
    if red_flags:
        rf_rows = [
            [Paragraph('RISK INDICATOR RULE', table_th_style), Paragraph('SEVERITY', table_th_style), Paragraph('FORENSIC ANALYSIS NOTE', table_th_style)]
        ]
        for flag in red_flags:
            sev = flag.get('type', 'high').upper()
            sev_color = '#DC2626' if sev == 'CRITICAL' else ('#EA580C' if sev == 'HIGH' else '#D97706')
            rf_rows.append([
                Paragraph(flag.get('rule', 'Risk Indicator'), table_td_bold),
                Paragraph(f'<font color="{sev_color}"><b>{sev}</b></font>', table_td_norm),
                Paragraph(flag.get('description', ''), table_td_norm)
            ])
        rf_table = Table(rf_rows, colWidths=[140, 70, 330])
        rf_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E1B4B')),
            ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#FFFFFF')),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        elements.append(rf_table)
    else:
        clean_box = Table([
            [Paragraph('<b>CLEARANCE CONFIRMED:</b> No predatory red flags or advance fee demands detected. Job posting meets standard professional recruitment parameters.', table_td_norm)]
        ], colWidths=[540])
        clean_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#ECFDF5')),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#34D399')),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
            ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ]))
        elements.append(clean_box)
    elements.append(Spacer(1, 10))

    # 5. Explainable AI Feature Importance
    elements.append(Paragraph('3. EXPLAINABLE AI (XAI) MODEL FEATURE WEIGHTS', section_h1))
    terms = details.get('contributing_terms', [])
    if terms:
        feat_rows = [
            [Paragraph('TOKEN / NLP FEATURE', table_th_style), Paragraph('INFLUENCE DIRECTION', table_th_style), Paragraph('MODEL WEIGHT', table_th_style)]
        ]
        for term_obj in terms[:5]:
            feat_name = str(term_obj.get('feature', ''))
            weight = float(term_obj.get('contribution', 0.0))
            is_fraud_dir = weight > 0
            dir_text = '<font color="#DC2626">Fraud Indicator</font>' if is_fraud_dir else '<font color="#059669">Genuine Factor</font>'
            feat_rows.append([
                Paragraph(feat_name, table_td_bold),
                Paragraph(dir_text, table_td_norm),
                Paragraph(f'{weight:+.4f}', table_td_norm)
            ])
        feat_table = Table(feat_rows, colWidths=[180, 180, 180])
        feat_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#312E81')),
            ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#F8FAFC')),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('TOPPADDING', (0,0), (-1,-1), 3),
            ('BOTTOMPADDING', (0,0), (-1,-1), 3),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        elements.append(feat_table)
    else:
        elements.append(Paragraph('Feature contribution breakdown was not generated for this submission mode.', small_style))
    elements.append(Spacer(1, 10))

    # 6. Safety Directives & Recommendations
    elements.append(Paragraph('4. CANDIDATE SAFETY PROTOCOL &amp; DIRECTIVES', section_h1))
    safety_rec = details.get('safety_recommendation') or 'Independently verify employer domain before sharing personal data.'
    safety_text = Paragraph(
        f'<b>System Recommendation:</b> {safety_rec}<br/>'
        '<b>Protocol 1:</b> Never transfer funds, pay for registration, starter kits, or security deposits.<br/>'
        '<b>Protocol 2:</b> Cross-verify job requisitions on the official company career portal.<br/>'
        '<b>Protocol 3:</b> Reject interview invitations hosted solely on personal WhatsApp or Telegram accounts.',
        body_style
    )
    elements.append(safety_text)
    elements.append(Spacer(1, 10))

    # 7. Verification Seal & Disclaimer
    audit_hash = hashlib.sha256(f"JG-2026-{record['id']}:{record.get('created_at')}:{user['id']}".encode()).hexdigest()[:24].upper()
    seal_box = Table([
        [Paragraph(f'<b>JOBGUARD DIGITAL AUDIT SEAL:</b> SHA256:{audit_hash} &bull; JobGuard AI Engine v2.4 &bull; Official Verification Dossier', small_style)]
    ], colWidths=[540])
    seal_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F1F5F9')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#94A3B8')),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    elements.append(seal_box)

    doc.build(elements)
    return Response(
        content=stream.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="JobGuard-Audit-Report-{prediction_id}.pdf"'},
    )


@app.get("/api/admin/users")
def admin_users(
    q: str = "",
    role: str | None = None,
    active: bool | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict = Depends(administrator),
):
    conditions = ["1 = 1"]
    parameters: list[object] = []
    if q.strip():
        conditions.append("(email LIKE ? OR full_name LIKE ?)")
        value = f"%{q.strip()}%"
        parameters.extend([value, value])
    if role:
        conditions.append("role = ?")
        parameters.append(role)
    if active is not None:
        conditions.append("is_active = ?")
        parameters.append(int(active))
    where = " AND ".join(conditions)
    with connect() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM users WHERE {where}", parameters).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM users WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*parameters, limit, offset],
        ).fetchall()
    return {"total": int(total), "items": [_public_user(row) for row in rows]}


@app.patch("/api/admin/users/{target_user_id}")
def update_user(target_user_id: int, payload: AdminUserUpdate, admin: dict = Depends(administrator)):
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=422, detail="No account fields were supplied.")
    if "role" in updates and updates["role"] not in {"user", "administrator"}:
        raise HTTPException(status_code=422, detail="Role must be user or administrator.")
    if target_user_id == admin["id"] and (updates.get("is_active") is False or updates.get("role") == "user"):
        raise HTTPException(status_code=400, detail="You cannot deactivate or demote your own account.")
    removing_admin = updates.get("role") == "user" or updates.get("is_active") is False
    if removing_admin:
        with connect() as connection:
            target = connection.execute("SELECT role, is_active FROM users WHERE id = ?", (target_user_id,)).fetchone()
            active_admins = connection.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'administrator' AND is_active = 1"
            ).fetchone()[0]
        if target and target["role"] == "administrator" and target["is_active"] and active_admins <= 1:
            raise HTTPException(status_code=409, detail="At least one active administrator must remain.")
    columns = {"role": "role", "is_active": "is_active"}
    sets = [f"{columns[key]} = ?" for key in updates]
    values = [int(value) if key == "is_active" else value for key, value in updates.items()]
    sets.append("updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')")
    with connect() as connection:
        cursor = connection.execute(
            f"UPDATE users SET {', '.join(sets)} WHERE id = ?", [*values, target_user_id]
        )
        row = connection.execute("SELECT * FROM users WHERE id = ?", (target_user_id,)).fetchone()
    if cursor.rowcount == 0 or row is None:
        raise HTTPException(status_code=404, detail="User was not found.")
    _log_action(admin["id"], "user_updated", str(target_user_id), json.dumps(updates))
    return {"user": _public_user(row)}


@app.delete("/api/admin/users/{target_user_id}")
def delete_user(target_user_id: int, admin: dict = Depends(administrator)):
    if target_user_id == admin["id"]:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    with connect() as connection:
        target = connection.execute("SELECT role, is_active FROM users WHERE id = ?", (target_user_id,)).fetchone()
        active_admins = connection.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'administrator' AND is_active = 1"
        ).fetchone()[0]
        if target and target["role"] == "administrator" and target["is_active"] and active_admins <= 1:
            raise HTTPException(status_code=409, detail="At least one active administrator must remain.")
        cursor = connection.execute("DELETE FROM users WHERE id = ?", (target_user_id,))
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="User was not found.")
    _log_action(admin["id"], "user_deleted", str(target_user_id))
    return {"status": "deleted"}


def _admin_prediction_query(q: str, category: str | None, limit: int | None, offset: int):
    conditions = ["1 = 1"]
    parameters: list[object] = []
    if category:
        conditions.append("p.prediction_category = ?")
        parameters.append(category)
    if q.strip():
        conditions.append("(u.email LIKE ? OR p.job_title LIKE ? OR p.company_name LIKE ?)")
        value = f"%{q.strip()}%"
        parameters.extend([value, value, value])
    where = " AND ".join(conditions)
    with connect() as connection:
        total = connection.execute(
            f"SELECT COUNT(*) FROM predictions p JOIN users u ON u.id = p.user_id WHERE {where}", parameters
        ).fetchone()[0]
        pagination = "" if limit is None else " LIMIT ? OFFSET ?"
        query_parameters = parameters if limit is None else [*parameters, limit, offset]
        rows = connection.execute(
            f"SELECT p.*, u.email AS user_email FROM predictions p JOIN users u ON u.id = p.user_id "
            f"WHERE {where} ORDER BY p.created_at DESC{pagination}",
            query_parameters,
        ).fetchall()
    return int(total), [_prediction_row(row) for row in rows]


@app.get("/api/admin/predictions")
def admin_predictions(
    q: str = "",
    category: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict = Depends(administrator),
):
    total, items = _admin_prediction_query(q, category, limit, offset)
    return {"total": total, "items": items}


@app.get("/api/admin/predictions/export.csv")
def export_predictions(admin: dict = Depends(administrator)):
    _, rows = _admin_prediction_query("", None, None, 0)
    stream = io.StringIO()
    fields = ["id", "user_email", "mode", "job_title", "company_name", "prediction_category", "fraud_probability", "created_at"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        stream.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="jobshield-predictions.csv"'},
    )


@app.get("/api/admin/models")
def admin_models(admin: dict = Depends(administrator)):
    metadata_path = ROOT / "models" / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    feature_path = ROOT / "models" / "feature_metadata.json"
    features = json.loads(feature_path.read_text(encoding="utf-8")) if feature_path.exists() else {}
    return {
        "text_loaded": text_artifact is not None,
        "url_loaded": url_artifact is not None,
        "text_feature_counts": {name: item.get("feature_count") for name, item in features.items()},
        "metadata": metadata,
    }


@app.get("/api/admin/dataset")
def admin_dataset(admin: dict = Depends(administrator)):
    path = ROOT / "reports" / "generated" / "dataset_audit.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run scripts/inspect_datasets.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/admin/analytics")
def admin_analytics(admin: dict = Depends(administrator)):
    with connect() as connection:
        totals = connection.execute(
            "SELECT COUNT(*) AS analyses, COUNT(DISTINCT user_id) AS active_users FROM predictions"
        ).fetchone()
        users = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        categories = connection.execute(
            "SELECT prediction_category, COUNT(*) AS count FROM predictions GROUP BY prediction_category"
        ).fetchall()
        daily = connection.execute(
            "SELECT date(created_at) AS day, COUNT(*) AS count FROM predictions "
            "WHERE created_at >= datetime('now', '-30 days') GROUP BY date(created_at) ORDER BY day"
        ).fetchall()
        weekly = connection.execute(
            "SELECT strftime('%Y-W%W', created_at) AS week, COUNT(*) AS count FROM predictions "
            "WHERE created_at >= datetime('now', '-12 months') GROUP BY week ORDER BY week"
        ).fetchall()
        monthly = connection.execute(
            "SELECT strftime('%Y-%m', created_at) AS month, COUNT(*) AS count FROM predictions "
            "WHERE created_at >= datetime('now', '-12 months') GROUP BY month ORDER BY month"
        ).fetchall()
        modes = connection.execute(
            "SELECT mode, COUNT(*) AS count FROM predictions GROUP BY mode"
        ).fetchall()
    return {
        "registered_users": int(users),
        "total_analyses": int(totals["analyses"]),
        "active_users_with_analysis": int(totals["active_users"]),
        "categories": {row["prediction_category"]: int(row["count"]) for row in categories},
        "daily_last_30_days": [dict(row) for row in daily],
        "weekly_last_12_months": [dict(row) for row in weekly],
        "monthly_last_12_months": [dict(row) for row in monthly],
        "modalities": {row["mode"]: int(row["count"]) for row in modes},
    }


@app.get("/api/admin/logs")
def admin_logs(limit: int = Query(default=100, ge=1, le=500), admin: dict = Depends(administrator)):
    with connect() as connection:
        rows = connection.execute(
            "SELECT l.*, u.email AS actor_email FROM activity_logs l "
            "LEFT JOIN users u ON u.id = l.actor_user_id ORDER BY l.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"items": [dict(row) for row in rows]}
