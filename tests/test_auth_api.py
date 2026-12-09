from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import app
from backend.database import connect, initialize_database
from backend.security import hash_password


def test_registration_analysis_history_isolation_and_admin_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBSHIELD_DATABASE", str(tmp_path / "test.sqlite3"))
    initialize_database()
    client = TestClient(app)
    other_client = TestClient(app)

    user_response = client.post(
        "/api/auth/register",
        json={
            "email": "researcher@example.test",
            "full_name": "Researcher",
            "password": "LongPassphrase2026",
        },
    )
    assert user_response.status_code == 201
    assert user_response.json()["user"]["role"] == "user"
    assert client.get("/api/admin/users").status_code == 403
    assert other_client.post("/api/analyze/text", json={"text": "anonymous"}).status_code == 401
    monkeypatch.delenv("JOBSHIELD_SMTP_HOST", raising=False)
    monkeypatch.delenv("JOBSHIELD_DEBUG_RESET_TOKEN", raising=False)
    known_reset = client.post("/api/auth/forgot-password", json={"email": "researcher@example.test"})
    unknown_reset = client.post("/api/auth/forgot-password", json={"email": "unknown@example.test"})
    assert known_reset.json() == unknown_reset.json()

    prediction = client.post(
        "/api/analyze/text",
        json={"title": "Office assistant", "company_name": "Example", "text": "Apply at example.test"},
    )
    assert prediction.status_code == 200
    record_id = prediction.json()["history_id"]
    assert client.get("/api/history").json()["total"] == 1
    assert other_client.get(f"/api/history/{record_id}").status_code == 401
    assert client.get(f"/api/history/{record_id}/report.pdf").headers["content-type"] == "application/pdf"

    monkeypatch.setattr("backend.app.extract_image_text", lambda filename, content: "Screenshot job text")
    monkeypatch.setattr("backend.app.extract_pdf_text", lambda filename, content: "PDF job text")
    multimodal = client.post(
        "/api/analyze/multimodal",
        data={"text": "Manual job text", "url": "https://jobs.example.test/apply"},
        files={
            "image": ("ad.png", b"test-image-bytes", "image/png"),
            "pdf": ("ad.pdf", b"%PDF-test-bytes", "application/pdf"),
        },
    )
    assert multimodal.status_code == 200
    assert set(multimodal.json()["modalities"]) == {"job_text", "url_risk", "image_ocr", "pdf_text"}
    assert multimodal.json()["fusion"] is None
    assert multimodal.json()["history_id"]

    admin_password = "AdministratorPass2026"
    with connect() as connection:
        connection.execute(
            "INSERT INTO users (email, full_name, password_hash, role) VALUES (?, ?, ?, 'administrator')",
            ("administrator@example.test", "Administrator", hash_password(admin_password)),
        )
    admin_client = TestClient(app)
    login = admin_client.post(
        "/api/auth/login",
        json={"email": "administrator@example.test", "password": admin_password},
    )
    assert login.status_code == 200
    assert admin_client.get("/api/admin/users").status_code == 200
    assert admin_client.get("/api/admin/analytics").json()["total_analyses"] == 2

    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").status_code == 401
