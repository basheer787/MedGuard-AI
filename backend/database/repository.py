"""Persist analyzed feedback in local SQLite or hosted PostgreSQL."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend.database.migrations import apply_migrations


def _database_url() -> str | None:
    value = os.getenv("DATABASE_URL", "").strip()
    if value.startswith("postgres://"):
        value = "postgresql://" + value[len("postgres://"):]
    if value.startswith("postgresql+psycopg://"):
        value = "postgresql://" + value[len("postgresql+psycopg://"):]
    return value or None


def connect():
    url = _database_url()
    if url:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("Install psycopg[binary] to use DATABASE_URL.") from exc
        db = psycopg.connect(url, row_factory=dict_row, connect_timeout=10)
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id BIGSERIAL PRIMARY KEY,
            source_id TEXT,
            feedback_text TEXT NOT NULL,
            product TEXT,
            detected_language TEXT,
            language_confidence DOUBLE PRECISION,
            translated_text TEXT,
            sentiment TEXT,
            sentiment_confidence DOUBLE PRECISION,
            sentiment_probabilities TEXT,
            sentiment_model TEXT,
            sentiment_status TEXT,
            keywords TEXT NOT NULL,
            aspects TEXT NOT NULL,
            emotions TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        apply_migrations(db, dialect="postgres")
        return db

    path = Path(os.getenv("FEEDBACK_DB_PATH", "data/feedback.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT,
        feedback_text TEXT NOT NULL,
        product TEXT,
        detected_language TEXT,
        language_confidence REAL,
        translated_text TEXT,
        sentiment TEXT,
        sentiment_confidence REAL,
        sentiment_probabilities TEXT,
        sentiment_model TEXT,
        sentiment_status TEXT,
        keywords TEXT NOT NULL,
        aspects TEXT NOT NULL,
        emotions TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    existing = {row["name"] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
    if "sentiment_model" not in existing:
        db.execute("ALTER TABLE feedback ADD COLUMN sentiment_model TEXT")
    apply_migrations(db, dialect="sqlite")
    db.commit()
    return db


@contextmanager
def connection():
    db = connect()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _sql(statement: str) -> str:
    return statement.replace("?", "%s") if _database_url() else statement


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def save(result: dict[str, Any]) -> int:
    values = (
        result.get("source_id"), result["feedback_text"], result.get("product"),
        result.get("language", {}).get("code"), result.get("language", {}).get("confidence"),
        result.get("translation", {}).get("text"),
        result.get("sentiment", {}).get("label"), result.get("sentiment", {}).get("confidence"),
        _json(result.get("sentiment", {}).get("probabilities", {})),
        result.get("sentiment", {}).get("model"), result.get("sentiment", {}).get("status", "ok"),
        _json(result.get("keywords", [])), _json(result.get("aspects", [])),
        _json(result.get("emotions", {})),
    )
    original_text = result.get("original_text", result["feedback_text"])
    normalized_text = result.get("normalized_text", result["feedback_text"])
    raw_text_status = result.get("raw_text_status", "exact_input")
    with connection() as db:
        statement = """INSERT INTO feedback
            (source_id, feedback_text, product, detected_language, language_confidence,
             translated_text, sentiment, sentiment_confidence, sentiment_probabilities,
             sentiment_model, sentiment_status, keywords, aspects, emotions,
             original_text, normalized_text, corrected_text, raw_text_status,
             emoji_signals, corrections, correction_status, complaint_analysis, analysis_metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
        insert_values = (*values, original_text, normalized_text,
                         result.get("corrected_text"), raw_text_status,
                         _json(result.get("emoji_signals", {})),
                         _json(result.get("corrections", [])),
                         result.get("correction_status", "not_run"), _json(result.get("complaint_analysis", {})),
                         _json(result.get("analysis_metadata", {})))
        if _database_url():
            row = db.execute(_sql(statement) + " RETURNING id", insert_values).fetchone()
            return int(row["id"])
        return int(db.execute(statement, insert_values).lastrowid)


def update_by_source_id(result: dict[str, Any]) -> int:
    source_id = result.get("source_id")
    if not source_id:
        return 0
    sentiment = result.get("sentiment", {})
    values = (
        sentiment.get("label"), sentiment.get("confidence"), _json(sentiment.get("probabilities", {})),
        sentiment.get("model"), sentiment.get("status", "ok"), _json(result.get("keywords", [])),
        _json(result.get("aspects", [])), _json(result.get("emotions", {})),
        _json(result.get("complaint_analysis", {})), _json(result.get("analysis_metadata", {})), source_id,
    )
    with connection() as db:
        cursor = db.execute(_sql("""UPDATE feedback SET sentiment=?, sentiment_confidence=?,
            sentiment_probabilities=?, sentiment_model=?, sentiment_status=?, keywords=?, aspects=?, emotions=?, complaint_analysis=?, analysis_metadata=?
            WHERE source_id=?"""), values)
        return int(cursor.rowcount)


def list_feedback(limit: int = 1000) -> list[dict[str, Any]]:
    with connection() as db:
        rows = db.execute(_sql("SELECT * FROM feedback ORDER BY id DESC LIMIT ?"), (limit,)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        if item.get("created_at") is not None:
            item["created_at"] = str(item["created_at"])
        for key in ("sentiment_probabilities", "keywords", "aspects", "emotions",
                    "emoji_signals", "corrections", "complaint_analysis", "analysis_metadata"):
            item[key] = json.loads(item[key] or "{}")
        result.append(item)
    return result


def count_feedback() -> int:
    with connection() as db:
        return int(db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])


def create_user(email: str, display_name: str, password_hash: str) -> dict[str, Any] | None:
    statement = _sql("""INSERT INTO app_users (email, display_name, password_hash)
        VALUES (?, ?, ?) ON CONFLICT(email) DO NOTHING RETURNING id, email, display_name, created_at""")
    with connection() as db:
        row = db.execute(statement, (email, display_name, password_hash)).fetchone()
    return dict(row) if row else None


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with connection() as db:
        row = db.execute(_sql("SELECT id, email, display_name, password_hash, created_at FROM app_users WHERE email=?"),
                         (email,)).fetchone()
    return dict(row) if row else None


def save_document(filename: str, sha256: str, chunks: list[dict[str, Any]]) -> int:
    with connection() as db:
        if _database_url():
            row = db.execute(
                "INSERT INTO rag_documents (filename, sha256) VALUES (%s, %s) "
                "ON CONFLICT (sha256) DO UPDATE SET filename=EXCLUDED.filename RETURNING id",
                (filename, sha256),
            ).fetchone()
            document_id = int(row["id"])
        else:
            row = db.execute(
                "INSERT INTO rag_documents (filename, sha256) VALUES (?, ?) "
                "ON CONFLICT(sha256) DO UPDATE SET filename=excluded.filename RETURNING id",
                (filename, sha256),
            ).fetchone()
            document_id = int(row[0])
        db.execute(_sql("DELETE FROM rag_chunks WHERE document_id=?"), (document_id,))
        for chunk in chunks:
            embedding = "[" + ",".join(f"{float(value):.8f}" for value in chunk["embedding"]) + "]"
            if _database_url():
                db.execute(
                    "INSERT INTO rag_chunks (document_id, chunk_index, content, embedding) "
                    "VALUES (%s, %s, %s, %s::vector)",
                    (document_id, chunk["chunk_index"], chunk["content"], embedding),
                )
            else:
                db.execute(_sql("INSERT INTO rag_chunks (document_id, chunk_index, content, embedding) VALUES (?, ?, ?, ?)"),
                           (document_id, chunk["chunk_index"], chunk["content"], _json(chunk["embedding"])))
        return document_id


def list_documents() -> list[dict[str, Any]]:
    with connection() as db:
        rows = db.execute("""SELECT d.id, d.filename, d.sha256, d.created_at,
            COUNT(c.id) AS chunks FROM rag_documents d LEFT JOIN rag_chunks c ON c.document_id=d.id
            GROUP BY d.id ORDER BY d.id DESC""").fetchall()
    return [dict(row) for row in rows]


def delete_document(document_id: int) -> bool:
    with connection() as db:
        cursor = db.execute(_sql("DELETE FROM rag_documents WHERE id=?"), (document_id,))
        return bool(cursor.rowcount)


def search_document_chunks(query_embedding: list[float], limit: int = 8) -> list[dict[str, Any]]:
    if _database_url():
        vector = "[" + ",".join(f"{float(value):.8f}" for value in query_embedding) + "]"
        with connection() as db:
            rows = db.execute("""SELECT c.id, c.document_id, c.chunk_index, c.content, d.filename,
                1 - (c.embedding <=> %s::vector) AS similarity
                FROM rag_chunks c JOIN rag_documents d ON d.id=c.document_id
                ORDER BY c.embedding <=> %s::vector LIMIT %s""", (vector, vector, limit)).fetchall()
        return [dict(row) for row in rows]

    import math
    with connection() as db:
        rows = db.execute("""SELECT c.id, c.document_id, c.chunk_index, c.content, c.embedding, d.filename
            FROM rag_chunks c JOIN rag_documents d ON d.id=c.document_id""").fetchall()
    scored = []
    norm_query = math.sqrt(sum(value * value for value in query_embedding)) or 1.0
    for row in rows:
        embedding = json.loads(row["embedding"])
        norm_embedding = math.sqrt(sum(value * value for value in embedding)) or 1.0
        similarity = sum(a * b for a, b in zip(query_embedding, embedding)) / (norm_query * norm_embedding)
        item = dict(row)
        item.pop("embedding", None)
        item["similarity"] = similarity
        scored.append(item)
    return sorted(scored, key=lambda item: item["similarity"], reverse=True)[:limit]
