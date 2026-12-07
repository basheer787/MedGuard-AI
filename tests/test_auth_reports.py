import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.api import app
from backend.database.repository import save


class AuthAndReportApiTests(unittest.TestCase):
    def test_shared_token_protects_data_and_filtered_report(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {
            "FEEDBACK_DB_PATH": str(Path(temp_dir) / "auth.sqlite3"),
            "DATABASE_URL": "",
            "APP_API_TOKEN": "test-token-with-enough-entropy",
            "AUTH_REQUIRED": "false",
        }):
            save({"source_id": "R-1", "feedback_text": "Delivery was late",
                  "original_text": "Delivery was late", "normalized_text": "Delivery was late",
                  "product": "Widget", "language": {"code": "en"},
                  "sentiment": {"label": "negative", "confidence": 0.91},
                  "aspects": [{"aspect": "delivery", "sentiment": "negative"}],
                  "emotions": {"frustration": 0.8}})
            save({"source_id": "R-2", "feedback_text": "Great quality",
                  "product": "Gadget", "language": {"code": "en"},
                  "sentiment": {"label": "positive", "confidence": 0.95}})
            with TestClient(app) as client:
                self.assertTrue(client.get("/api/auth/status").json()["required"])
                self.assertEqual(client.get("/api/health").status_code, 200)
                denied = client.get("/api/reports/feedback.csv", headers={"Origin": "http://localhost:5173"})
                self.assertEqual(denied.status_code, 401)
                self.assertEqual(denied.headers.get("access-control-allow-origin"), "http://localhost:5173")
                headers = {"Authorization": "Bearer test-token-with-enough-entropy"}
                self.assertEqual(client.get("/api/auth/verify", headers=headers).status_code, 200)
                response = client.get(
                    "/api/reports/feedback.csv?product=Widget&sentiment=negative&language=en",
                    headers=headers,
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("attachment", response.headers["content-disposition"])
                rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["feedback_id"], "R-1")
                self.assertEqual(rows[0]["original_text"], "Delivery was late")
                self.assertEqual(rows[0]["product"], "Widget")
                self.assertIn("delivery", rows[0]["aspects"])

    def test_api_stays_open_without_token(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {
            "FEEDBACK_DB_PATH": str(Path(temp_dir) / "open.sqlite3"),
            "DATABASE_URL": "",
            "APP_API_TOKEN": "",
            "AUTH_REQUIRED": "false",
        }):
            with TestClient(app) as client:
                self.assertFalse(client.get("/api/auth/status").json()["required"])
                self.assertEqual(client.get("/api/summary").status_code, 200)

    def test_account_signup_signin_and_protected_dashboard(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {
            "FEEDBACK_DB_PATH": str(Path(temp_dir) / "accounts.sqlite3"),
            "DATABASE_URL": "", "APP_API_TOKEN": "", "AUTH_REQUIRED": "true",
            "AUTH_SECRET_KEY": "test-only-session-signing-key-with-entropy",
        }):
            with TestClient(app) as client:
                self.assertTrue(client.get("/api/auth/status").json()["required"])
                created = client.post("/api/auth/signup", json={
                    "display_name": "Test Manager", "email": "MANAGER@example.com",
                    "password": "local-test-password-123",
                })
                self.assertEqual(created.status_code, 200, created.text)
                session = created.json()
                self.assertEqual(session["user"]["email"], "manager@example.com")
                self.assertNotIn("password", session["user"])
                token_headers = {"Authorization": f"Bearer {session['access_token']}"}
                self.assertEqual(client.get("/api/summary").status_code, 401)
                self.assertEqual(client.get("/api/summary", headers=token_headers).status_code, 200)
                self.assertEqual(client.get("/api/auth/verify", headers=token_headers).json()["user"]["id"],
                                 session["user"]["id"])
                duplicate = client.post("/api/auth/signup", json={
                    "display_name": "Another Manager", "email": "manager@example.com",
                    "password": "local-test-password-123",
                })
                self.assertEqual(duplicate.status_code, 409)
                login = client.post("/api/auth/login", json={
                    "email": "manager@example.com", "password": "local-test-password-123",
                })
                self.assertEqual(login.status_code, 200, login.text)
                denied = client.post("/api/auth/login", json={
                    "email": "manager@example.com", "password": "wrong-password",
                })
                self.assertEqual(denied.status_code, 401)


if __name__ == "__main__":
    unittest.main()
