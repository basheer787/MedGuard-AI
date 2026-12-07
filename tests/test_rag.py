import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.api import app
from backend.database.repository import save
from backend.services.rag import _chunk_text, embed_texts, ingest_document


class RagUnitTests(unittest.TestCase):
    def test_hashing_embeddings_are_fixed_dimension(self):
        vectors = embed_texts(["refund within thirty days", "delivery is late"])
        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 384)

    def test_chunker_preserves_document_text(self):
        text = "Paragraph one. " * 100
        chunks = _chunk_text(text, size=400, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))
        self.assertIn("Paragraph one.", " ".join(chunks))

    def test_rejects_unsupported_file_types(self):
        with self.assertRaises(ValueError):
            ingest_document("policy.pdf", "not a parsed pdf")


class RagApiTests(unittest.TestCase):
    def test_upload_retrieval_and_delete_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {
            "FEEDBACK_DB_PATH": str(Path(temp_dir) / "rag.sqlite3"),
            "DATABASE_URL": "", "RAG_EMBEDDING_PROVIDER": "hashing", "GEMINI_API_KEY": "",
            "AUTH_REQUIRED": "false",
        }):
            client = TestClient(app)
            upload = client.post("/api/documents", json={
                "filename": "../refund-policy.txt",
                "content": "Refund policy: eligible customers receive a full refund within thirty days of purchase."
            })
            self.assertEqual(upload.status_code, 200, upload.text)
            self.assertEqual(upload.json()["filename"], "refund-policy.txt")
            answer = client.post("/api/chat", json={"question": "When can a customer receive a refund?"})
            self.assertEqual(answer.status_code, 200, answer.text)
            body = answer.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["answer_provider"], "retrieval_only")
            self.assertTrue(any(source["kind"] == "document" for source in body["sources"]))
            doc_id = upload.json()["id"]
            self.assertEqual(client.get("/api/documents").json()["total"], 1)
            self.assertEqual(client.delete(f"/api/documents/{doc_id}").status_code, 200)
            self.assertEqual(client.get("/api/documents").json()["total"], 0)

    def test_monitoring_aggregates_metadata_without_returning_feedback(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(os.environ, {
            "FEEDBACK_DB_PATH": str(Path(temp_dir) / "monitor.sqlite3"), "DATABASE_URL": "",
            "AUTH_REQUIRED": "false",
        }):
            save({"feedback_text": "private feedback text", "language": {"code": "en"},
                  "translation": {}, "sentiment": {"status": "ok", "model": "tfidf_logistic_regression"},
                  "analysis_metadata": {"trace_version": "1", "latency_ms": 40.0,
                                        "fallback_used": True,
                                        "statuses": {"sentiment": "ok", "emotion": "not_configured"},
                                        "model_ids": {"sentiment": "tfidf_logistic_regression"}}})
            response = TestClient(app).get("/api/monitoring")
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["traced_records"], 1)
            self.assertEqual(body["latency_ms"]["p95"], 40.0)
            self.assertEqual(body["fallback_records"], 1)
            self.assertNotIn("private feedback text", response.text)


if __name__ == "__main__":
    unittest.main()
