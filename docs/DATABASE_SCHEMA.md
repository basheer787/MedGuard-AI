# Database Schema and Migration Notes

## Current feedback record

The existing `feedback` table remains the persistence boundary for the current prototype. Additive migrations add:

| Field | Purpose |
|---|---|
| `original_text` | Exact submitted string for new records. |
| `normalized_text` | NFKC, URL-marker, and whitespace normalized text used for analysis. |
| `corrected_text` | Corrected English text when word-level changes were applied; otherwise `NULL`. |
| `raw_text_status` | `exact_input` for records created after this migration; `legacy_normalized_only` for old records whose exact submitted string was never stored. |
| `emoji_signals` | JSON-encoded extracted emoji and contextual signal payload. |
| `corrections` | JSON-encoded word-level correction changes and methods. |
| `correction_status` | Whether correction ran, was disabled, was unsupported for the language, or was unavailable. |
| `complaint_analysis` | JSON-encoded rule-based complaint categories, evidence phrases, and urgency evidence. |

RAG migration v4 also creates separate `rag_documents` and `rag_chunks` tables. SQLite stores vectors as JSON; PostgreSQL stores 384D `vector` values and uses cosine distance. Feedback rows stay in their existing table.

Migration v5 adds `analysis_metadata`, containing a versioned inference trace and monitoring fields. It excludes feedback content.

`feedback_text` remains the compatibility field consumed by existing dashboards and topic discovery. New analyses continue to store the normalized representation there. `translated_text`, sentiment outputs, keywords, aspects, and emotions retain their existing columns and behavior.

## Migration behavior

- Migration version is recorded in `schema_migrations`.
- Versions 1–5 only add fields/tables with safe defaults; they do not drop feedback tables, columns, indexes, or rows.
- For existing records, `original_text` and `normalized_text` are initialized from the currently stored `feedback_text`. `raw_text_status` marks these as legacy because a previous normalization may have already changed whitespace, Unicode, or URLs.
- New requests preserve the exact input and store a separate normalized value. No attempt is made to reconstruct missing historical characters.
- Existing feedback rows get empty emoji/correction result arrays with `not_run_legacy` status.
- Existing feedback rows get an empty `complaint_analysis` object until reanalyzed.
- SQLite migrations run when the repository connects. PostgreSQL uses `ADD COLUMN IF NOT EXISTS` and the same version ledger. Database mutation is limited to these additive schema operations and the one-time backfill above.

## Future schema work

Before adding user accounts, documents, feedback aspects, or vectors, define foreign keys and access ownership. Use additional numbered migrations. Enable `pgvector` only after confirming the target PostgreSQL provider and reviewed deployment path. Do not delete or rewrite feedback to apply future migrations.
