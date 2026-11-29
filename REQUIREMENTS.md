# MedGuard AI milestone tracker

Status distinguishes repository implementation from end-to-end validation. “Implemented” does not imply clinical validation or production readiness.

| Milestone | Current status | What exists | Remaining proof or external requirement |
|---|---|---|---|
| 1. Foundation | Implemented; partially verified | React/TypeScript UI, FastAPI, health checks, SQLAlchemy, Alembic, SQLite local setup, PostgreSQL driver/configuration | Run migration and API smoke check against PostgreSQL; production secrets/configuration review |
| 2. Authentication and records | Implemented; tests pass | Password hashing, revocable JWT sessions, roles, admin bootstrap/user management, patients, admissions, assignment-based clinician/radiologist access, audit events | MFA and independent security review are outside current prototype scope |
| 3. Documents | Implemented; tests pass | PDF/PNG/JPEG upload, signature and size checks, local storage, page extraction, optional Tesseract OCR, page citations, archive/download | Install Tesseract for OCR; evaluate extraction quality against a labeled corpus |
| 4. Evidence retrieval | Implemented; tests pass | Patient-scoped BM25/sparse/dense retrieval, persisted chunks/embeddings, citations, no-answer behavior | Validate retrieval quality on a representative synthetic benchmark; cached MiniLM tests may be skipped when model assets are unavailable |
| 5. Model gateway | Manual/automatic paths implemented; live provider checks still required | Central registry/gateway for Ollama, Gemini, OpenRouter and OpenAI; Groq adapter removed. Backend health/model/task/context/structured-output/free-policy validation; automatic ranking uses observed success/latency; execution metadata and eligible fallbacks | The current local `.env` selects Gemini `gemini-3.5-flash-lite` and OpenRouter `openrouter/free`, with both free-tier opt-ins enabled, but credentials were exposed in chat and must be rotated before live use. Configure and test at least three real providers. The synthetic benchmark is not a clinical-quality comparison |
| 6. Summary workflow | Implemented; tests pass | Evidence-only and model-assisted drafts, structured sections, source references, edits, versions, clinician review states | Test model-generated drafts with a configured provider; clinical suitability is not established |
| 7. Safety and verification | Implemented as prototype controls | Untrusted-source prompt framing, schema/source checks, lexical evidence support, optional independent model comparison, approval gating | Lexical matching is not clinical validation; independent model comparison requires two configured model routes and clinician oversight |
| 8. X-ray research | Code implemented; **blocked on data/model** | NIH ChestX-ray14 training script, patient-grouped split, DenseNet121, metrics, checkpoint loading and Grad-CAM endpoint | Obtain/prepare dataset, install optional vision dependencies, train and evaluate checkpoint, then radiologist review. No dataset/checkpoint is included; prediction is unavailable until then |
| 9. Evaluation and observability | 12 fixtures implemented; live checks partially blocked | Ten original scenarios plus dedicated manual and automatic routing tests, persisted run history, audit records, provider/runtime metadata | ET6 and ET7 remain `BLOCKED` until independent live-model comparison and timeout injection; routing tests do not prove clinical quality |
| 10. Hardening and delivery | Non-ByteXL deployment blueprint prepared; not deployed | Windows setup guide, local Docker Compose, Render API/static blueprint, Supabase Postgres and private-storage adapter | Create GitHub, Render and Supabase resources, set private env vars, verify hosted migrations and workflows. CA4 rubric exception may be required because it explicitly names ByteXL Nimbus. No hosted deployment has occurred |

## Current verification record

- Historical backend suite: **30 passed, 2 skipped** before the latest provider cleanup. Re-run the suite after the Groq removal. Live provider calls have not been verified with rotated credentials.
- Frontend production build: `npm.cmd run build` succeeded after the routing and evidence answer UI updates.
- Alembic: migration through `0006_summary_model_telemetry` succeeded against a disposable SQLite database. Hosted PostgreSQL remains unverified.
- User-confirmed local API root and `/docs` were working earlier. Confirm again after restarting the latest code.
- Docker Compose files are newly added and remain unverified against a running Docker daemon.

Commands (backend folder):

```cmd
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m alembic upgrade head
```

Commands (frontend folder):

```cmd
npm.cmd run build
```

## Safety, privacy, and operating limits

- Use synthetic data only. This repository is an academic prototype and is not HIPAA/healthcare-production certified.
- Never use outputs to diagnose, prescribe, or make care/discharge decisions.
- Human review is required. A second model, citation match, confidence score, or passing fixture does not prove clinical correctness.
- Provider credentials are intentionally blank in `.env.example` and the current local `.env`; add only newly rotated keys privately. The NIH dataset, trained X-ray checkpoint, hosted PostgreSQL/Supabase project, and Render deployment credentials are not included.
- Keep `.env`, provider keys, databases, uploaded files, and model weights private; do not commit them or send them in chat.
