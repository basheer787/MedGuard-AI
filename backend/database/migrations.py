"""Small, additive schema migrations shared by SQLite and PostgreSQL."""

from __future__ import annotations


LATEST_SCHEMA_VERSION = 6


def apply_migrations(db, *, dialect: str) -> None:
    """Apply pending migrations without dropping or rewriting existing columns."""
    if dialect not in {"sqlite", "postgres"}:
        raise ValueError(f"Unsupported database dialect: {dialect}")

    db.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)")
    version_rows = db.execute("SELECT version FROM schema_migrations").fetchall()
    applied = {
        int(row["version"] if dialect == "postgres" else row[0])
        for row in version_rows
    }
    if applied and max(applied) > LATEST_SCHEMA_VERSION:
        raise RuntimeError("Database schema is newer than this application version.")

    if 1 not in applied:
        if dialect == "postgres":
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS original_text TEXT")
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS normalized_text TEXT")
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS corrected_text TEXT")
            db.execute(
                "ALTER TABLE feedback ADD COLUMN IF NOT EXISTS "
                "raw_text_status TEXT NOT NULL DEFAULT 'legacy_normalized_only'"
            )
        else:
            existing = {row[1] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
            additions = {
                "original_text": "TEXT",
                "normalized_text": "TEXT",
                "corrected_text": "TEXT",
                "raw_text_status": "TEXT NOT NULL DEFAULT 'legacy_normalized_only'",
            }
            for name, column_type in additions.items():
                if name not in existing:
                    db.execute(f"ALTER TABLE feedback ADD COLUMN {name} {column_type}")

        # Previous versions stored the normalized message in feedback_text.
        # Copy that value, but label it honestly: the exact submitted input is
        # not recoverable for rows created before this migration.
        db.execute(
            "UPDATE feedback SET original_text = COALESCE(original_text, feedback_text), "
            "normalized_text = COALESCE(normalized_text, feedback_text)"
        )
        db.execute("INSERT INTO schema_migrations (version) VALUES (1)")
        applied.add(1)

    if 2 not in applied:
        if dialect == "postgres":
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS emoji_signals TEXT NOT NULL DEFAULT '{}'")
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS corrections TEXT NOT NULL DEFAULT '[]'")
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS correction_status TEXT NOT NULL DEFAULT 'not_run_legacy'")
        else:
            existing = {row[1] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
            additions = {
                "emoji_signals": "TEXT NOT NULL DEFAULT '{}'",
                "corrections": "TEXT NOT NULL DEFAULT '[]'",
                "correction_status": "TEXT NOT NULL DEFAULT 'not_run_legacy'",
            }
            for name, column_type in additions.items():
                if name not in existing:
                    db.execute(f"ALTER TABLE feedback ADD COLUMN {name} {column_type}")
        db.execute("INSERT INTO schema_migrations (version) VALUES (2)")
        applied.add(2)

    if 3 not in applied:
        if dialect == "postgres":
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS complaint_analysis TEXT NOT NULL DEFAULT '{}'")
        else:
            existing = {row[1] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
            if "complaint_analysis" not in existing:
                db.execute("ALTER TABLE feedback ADD COLUMN complaint_analysis TEXT NOT NULL DEFAULT '{}'")
        db.execute("INSERT INTO schema_migrations (version) VALUES (3)")
        applied.add(3)

    if 4 not in applied:
        if dialect == "postgres":
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute("""CREATE TABLE IF NOT EXISTS rag_documents (
                id BIGSERIAL PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("""CREATE TABLE IF NOT EXISTS rag_chunks (
                id BIGSERIAL PRIMARY KEY, document_id BIGINT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL, content TEXT NOT NULL, embedding vector(384) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(document_id, chunk_index))""")
            db.execute("CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops)")
        else:
            db.execute("""CREATE TABLE IF NOT EXISTS rag_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("""CREATE TABLE IF NOT EXISTS rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL, content TEXT NOT NULL, embedding TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(document_id, chunk_index))""")
            db.execute("CREATE INDEX IF NOT EXISTS rag_chunks_document_idx ON rag_chunks(document_id)")
        db.execute("INSERT INTO schema_migrations (version) VALUES (4)")
        applied.add(4)

    if 5 not in applied:
        if dialect == "postgres":
            db.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS analysis_metadata TEXT NOT NULL DEFAULT '{}'")
        else:
            existing = {row[1] for row in db.execute("PRAGMA table_info(feedback)").fetchall()}
            if "analysis_metadata" not in existing:
                db.execute("ALTER TABLE feedback ADD COLUMN analysis_metadata TEXT NOT NULL DEFAULT '{}'")
        db.execute("INSERT INTO schema_migrations (version) VALUES (5)")

    if 6 not in applied:
        if dialect == "postgres":
            db.execute("""CREATE TABLE IF NOT EXISTS app_users (
                id BIGSERIAL PRIMARY KEY, email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL, password_hash TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        else:
            db.execute("""CREATE TABLE IF NOT EXISTS app_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL, password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("INSERT INTO schema_migrations (version) VALUES (6)")

