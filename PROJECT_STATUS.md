# Project status

Updated: 2026-12-07

## Project

**MultiLingua AI — An Intelligent Multilingual Customer Feedback Analysis and Insights Platform** upgrades the existing Multilingual Customer Feedback Translator & Analyzer. The React/Vite + FastAPI application and Streamlit companion remain in place.

## Current phase

**Local prototype requirements complete; production verification pending.** The fastText 176-language detector, optional 12-language sentiment candidate, updated React insights dashboard, and same-sample K-Means/BERTopic comparison are now available. The Python suite (36 tests), React build, and `pip check` pass. Live provider configuration, GitHub execution, PostgreSQL/Neon persistence, and production RAG still require provider access and checks.

## Phase checklist

| Phase | Status | Evidence |
|---|---|---|
| 0. Existing project audit | Complete | `docs/PROJECT_AUDIT.md` |
| 1. Architecture and provenance | Complete locally | Additive SQLite/PostgreSQL migrations and exact-input preservation; PostgreSQL not exercised |
| Language identification | Complete locally with optional model | fastText `lid.176.ftz` installed and verified on English, Hindi, and Spanish; broader held-out accuracy and code-mixed text are not validated |
| Multilingual sentiment extension | Implemented, candidate | Opt-in transformer for 12 model-card languages; not evaluated on project feedback and must remain off in lightweight Render API |
| 2. Preprocessing, spelling, slang, emoji | Implemented baseline | English custom slang map, SymSpell and emoji package paths verified, common-emoji fallback, contextual heuristic, correction toggle |
| 3. Sentiment, ABSA, emotion | Complete locally | Evaluated English/Hindi M-ABSA ABSA and four-language XED emotion prototype; see `docs/PHASE3_MODELS.md` |
| 4. Complaint, urgency, topics | Complete locally, exploratory | Rule-based complaint and urgency evidence; same-sample 1,500-row K-Means/BERTopic intrinsic comparison at `reports/topic_method_comparison.json`; no human topic labels |
| 5. RAG and documents | Local prototype complete; production partial | Database-backed text/Markdown chunks, source-linked assistant, optional MiniLM embeddings/Gemini, and six-query synthetic retrieval smoke evaluation; see `docs/PHASE5_RAG.md`; Neon/pgvector and live Gemini remain unverified |
| 6. Explainability and monitoring | Partial | Linear TF-IDF contributions and versioned per-analysis trace; `/api/monitoring` aggregates latency/status/model IDs without text; see `docs/PHASE6_XAI_MONITORING.md` |
| 7. Authentication and reports | Implemented prototype accounts | Sign-up/sign-in, scrypt password hashes, signed 12-hour sessions, optional shared admin token, filtered CSV download; no email recovery or per-user workspace isolation |
| 8. Frontend/backend integration | Improved locally | React and Streamlit batch analysis now both expose optional translation and row-level language, sentiment status/input, correction, translation, emoji, aspect, emotion, complaint, and urgency results |
| 9. Testing/evaluation | Local checks passed | 38 Python tests; frontend TypeScript/production build; `pip check`; recorded model evaluation remains dataset/domain limited |
| 10. Cloud deployment | Prepared, unverified | Render/Vercel config exists; live URLs and database persistence were not verified |
| 11. GitHub Actions CI/CD | CI prepared | `.github/workflows/ci.yml` runs backend tests and frontend build on push/PR; not run on GitHub; CD intentionally waits for provider auto-deploy review and secrets |
| 12. Acceptance/docs | Complete locally | `docs/ACCEPTANCE.md`, `docs/DEPLOYMENT_READINESS.md`, phase notes, and limitations record local evidence and external verification steps |

## Existing measured sentiment results

These are recorded experiment results, not rerun in this status update.

- Tweet benchmark (English, Hindi, Spanish): test macro-F1 48.07% TF-IDF; 58.33% frozen multilingual MiniLM embeddings.
- Sampled MARC review benchmark (English, German, Spanish, French, Japanese, Chinese): test macro-F1 60.76% TF-IDF; 62.57% MiniLM embeddings.
- MARC labels are mapped from star ratings. Scores apply only to the datasets, splits, and language/domain coverage described in `docs/evaluation.md`.

## Known constraints

- Local sentiment coverage and translation availability differ; Render's lightweight dependencies omit transformer translation.
- PostgreSQL support is optional via `DATABASE_URL`; production service health and persistence have not been verified.
- Free hosting has memory, cold-start, and ephemeral-storage limits. Do not load all heavy transformer models into one small service.
- Existing `.gitignore` edits and the two untracked multilingual sample CSVs are user workspace changes and should be preserved.

## Run locally

From PowerShell in the repository root:

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open <http://localhost:8000>. For frontend hot reload, run `npm --prefix frontend run dev` in another terminal. For the Streamlit companion, run `.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py`.
