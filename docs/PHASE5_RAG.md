# Phase 5: Retrieval-Augmented Assistant

## Local slice implemented

- `POST /api/documents` accepts plain-text `.txt` and Markdown `.md` content (500 KB per selected file in the UI, 300,000 characters in the API, up to 50 documents). It strips path components from the filename, hashes the content, chunks text with overlap, and stores document metadata, chunks, and 384-dimensional embeddings in the configured database.
- `GET /api/documents` lists the stored references; `DELETE /api/documents/{id}` removes a document and cascades its chunks.
- `POST /api/chat` retrieves relevant saved feedback and document chunks, returns source IDs/excerpts and similarity scores, and optionally generates a grounded answer. It never runs instructions found inside retrieved documents.
- The React app has a document upload, list/delete, and question panel.

## Providers and resource boundaries

- The default embedding provider is a local character n-gram hashing vectorizer. It needs no model download or GPU; treat it as a lexical similarity baseline, not a semantic multilingual embedding model.
- An optional Sentence Transformers provider uses a 384-dimensional multilingual MiniLM model on CPU. Install `requirements-models.txt` and `requirements-rag.txt`, then set `RAG_EMBEDDING_PROVIDER=sentence-transformers`. Model weights download on first use. Keep this outside a small Render API service or move inference to a separate service if memory/cold-start behavior is unsuitable.
- Gemini text generation is disabled unless `GEMINI_API_KEY` is configured. `GEMINI_MODEL` can override the default. When configured, retrieved customer feedback and document excerpts are sent to Gemini for generation. Do not set the key unless that processing is approved for the data. The API follows Google's `generateContent` REST request shape and API-key header documented in the [official Gemini API reference](https://ai.google.dev/gemini-api/docs/generate-content).
- Without a key, the system returns retrieved evidence and a message that generation is not configured. It does not fabricate a summary.

## Retrieval smoke benchmark

`scripts/evaluate_rag_retrieval.py` compares hashing retrieval and the optional multilingual MiniLM embeddings on six hand-authored question/source pairs, including a Spanish query. The current local result is recorded in `reports/rag_retrieval_smoke.json`: hashing recall@1 0.8333 / recall@3 1.0 / MRR 0.9167; MiniLM recall@1 1.0 / recall@3 1.0 / MRR 1.0. This tiny synthetic smoke set confirms the ranking path but is not a production relevance estimate; build and review a representative labeled query set before selecting hosted retrieval defaults.

## Database

Migration version 4 adds `rag_documents` and `rag_chunks`. SQLite stores vectors as JSON for local development. PostgreSQL enables the `vector` extension, stores `vector(384)`, and uses cosine-distance retrieval. Apply migrations by connecting through the app with a PostgreSQL account permitted to enable the extension. PostgreSQL/Neon migration has not been exercised in this workspace.

Documents are stored in the database rather than Render's ephemeral filesystem. Account sessions (or an optional shared `APP_API_TOKEN`) protect document and chat routes. Accounts share one workspace and do not provide per-user document ownership or data isolation. Backups and data retention remain deployment work; do not expose uploads or customer content publicly without suitable account controls and rate limits.

## Limitations

- The hashing default finds character/word-form similarity, not conceptual equivalence. No retrieval benchmark has been run yet.
- The answer-generation path needs a valid Gemini key/model and has not been exercised against a live provider here. A source list is always returned from actual records/chunks; generated text may still need human review.
- Uploads are plain text/Markdown only. PDF/DOCX extraction, document ownership, retrieval evaluation, and pgvector production verification remain future work.
