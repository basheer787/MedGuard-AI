# Changelog

## Unreleased
- Added explicit manual and automatic model selection across Ollama, Gemini, Groq, OpenRouter and OpenAI, with backend health, task, structured-output, context and free-policy validation.
- Automatic routes use recent task-specific success and latency history; execution metadata includes selection reason, usage, status, and fallback information.
- Added dedicated deterministic manual/automatic routing evaluations and opt-in model-assisted RAG answers with source ID checks.
- Added an explicit synthetic JSON-format/latency benchmark; its recorded operational performance informs automatic selection, but it does not score clinical quality.
- Added a private Supabase Storage adapter and a Render + Supabase non-ByteXL deployment blueprint.

## Unreleased

- Added a model gateway with local Ollama and opt-in Gemini support, guarded separately opt-in paid OpenAI, provider routing, execution metadata, and bounded retries.
- Added structured discharge-summary drafts, source citations, edit/version history, lexical evidence checks, clinician approval/revision workflow, and an optional independent model comparison.
- Added clinician/radiologist patient assignments and access checks across patient, admission, document, evidence, and summary workflows.
- Added ten deterministic evaluation fixtures with persisted results, audit review endpoint, and explicit blocked states for checks requiring live model routes.
- Added the NIH ChestX-ray14 patient-grouped DenseNet121 training pipeline and optional research-only inference/Grad-CAM endpoint. Dataset and trained checkpoint remain external prerequisites.
- Added local Docker Compose development deployment for PostgreSQL, FastAPI, and the built React frontend; deployment configuration is not yet validated against a running Docker daemon or hosted environment.
- Updated setup, API, safety, and requirement documentation to reflect current implementation and outstanding external validation.
- Tightened summary approval so empty/no-claim summaries cannot be approved, reduced default model request timeout, and made provider cost-policy reporting reflect backend configuration.
- Made the X-ray training script's `--help` usable before installing optional vision packages.
- Improved extractive summary section tagging with word-boundary matching, filtered synthetic document boilerplate, and required at least one supported clinical source claim before clinician approval.
- Refined synthetic-note cleanup to omit document headings/identifiers, prioritize medication matches, and avoid treating incidental "test" wording as an investigation.
- Added medication-vs-procedure multi-keyword scoring and converted explicit "not included/provided/recorded" source notes into missing-information flags rather than supported clinical claims.
- Added Milestone 2 authentication: Argon2 password hashing, revocable JWT sessions, role checks, user registration/login/logout, and local administrator bootstrap command.
- Added patient search, update, soft archive/restore, admission management, and privacy-conscious audit events.
- Added Alembic migration configuration and initial schema migration; removed automatic table creation at API startup.
- Added authenticated frontend flow, patient/admission integration, and a responsive clinical dashboard.
- Upgraded sidebar navigation into individual workspaces for overview, patients, admissions, documents, evidence, summary review, model routing, evaluations, and settings; upcoming workflows are clearly labeled with milestone scope.
- Added full patient directory filtering and dedicated patient/admission views, provider inventory, and account/environment details.
- Began Milestone 3 with authenticated PDF/PNG/JPEG uploads, file signature and size limits, patient/admission association, duplicate detection, random local storage names, PDF page text extraction, optional Tesseract OCR, and page-level extraction warnings.
- Added document list/detail/download/archive APIs, document/page database models, Alembic revision `0002_document_intelligence`, and a dedicated upload/extraction/source-inspection UI.
- Added document API coverage; scanned-document OCR requires the optional local Tesseract executable.
- Completed Milestone 4: added persisted page chunks and MiniLM dense embeddings, with hybrid BM25 + TF-IDF + dense vector search, patient/admission isolation, citations, and no-answer behavior.
- Connected the Evidence Workspace to `POST /api/rag/query`; results include source excerpts and navigation to the cited page. This uses a local embedding model, not an LLM answer generator.
- Verified with 20 backend tests, a live MiniLM semantic-search check, a full real-model API smoke test, and a successful frontend production build.
- Recorded the project requirements and milestone status in `REQUIREMENTS.md`.
- Corrected the setup notes to reference the backend environment file from the correct working directory.
- Documented current endpoints and planned API groups in `README.md`.
- Replaced the dark starter screen with a responsive clinical workspace dashboard based on the supplied visual direction.
- Connected the dashboard patient list and synthetic-patient form to the existing API; labeled routing as a preview, not model execution.
- Added isolated SQLite checks for patient create/list, duplicate IDs, request validation, and database health.
- Rewrote setup instructions for Command Prompt and direct use of the Python 3.12 virtual-environment interpreter.
