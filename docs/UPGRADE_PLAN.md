# MultiLingua AI Upgrade Plan

This plan upgrades the existing Multilingual Customer Feedback Translator & Analyzer in place. It does not assume a rewrite. No application changes are authorized by this audit document; begin the implementation phases after the audit and plan are reviewed.

## Phase 0 — Audit (complete)

- Inspect repository, Git state, current frontends, APIs, NLP modules, datasets, artifacts, reports, deployment files, and tests.
- Record verified, partial, missing, and unverifiable features in `docs/PROJECT_AUDIT.md`.
- Preserve existing `.gitignore` edits and untracked sample files.

## Phase 1 — Preserve and improve architecture

- Reconcile README, project status, architecture, and deployment docs against the current code.
- Establish API/schema compatibility and a data migration approach before changing stored data.
- Preserve original submitted text separately from normalized, corrected, and translated variants; do not rewrite existing rows.
- Add versioned database migrations and introduce only additive schema changes.
- Pin documented runtime/model dependencies and set lightweight/heavy inference boundaries.

**Progress:** Documentation was reconciled, the additive provenance migration is implemented, and current SQLite migration/preservation tests pass. PostgreSQL migration execution and provider persistence still need a configured database to verify.

## Phase 2 — Preprocessing, correction, slang, and emoji extraction

- Keep current conservative normalization and original input.
- Add configurable English slang dictionary and spelling correction with change records and a disable option; avoid unverified language correction.
- Extract emoji codepoints, descriptions, and positions independently from text.
- Add contextual interpretation as an explicitly limited baseline until an evaluated model is selected; never decide polarity from one emoji alone.

**Progress:** Baseline modules and UI switches are implemented. English slang mappings are configurable in `data/slang_dictionary.json`; SymSpell and the emoji package are installed and their package-backed paths are verified. Context output is heuristic and cannot override sentiment. The common-emoji fallback remains available if the package is missing.

## Phase 3 — Sentiment, contextual integration, ABSA, and emotion

- Preserve TF-IDF and MiniLM evaluation artifacts and inference fallback.
- Compare candidate multilingual transformer models on the same fixed, leakage-safe splits before selecting one.
- Add text/emoji signal separation and disagreement output.
- Implement aspect extraction/sentiment with a documented labeled evaluation set; label the existing lexicon method as baseline.
- Select a multilingual emotion model only after license, runtime, taxonomy, and evaluation review.

## Phase 4 — Complaints, urgency, and topics

- Add complaint categories with an evaluated classifier or clearly labeled transparent baseline.
- Keep urgency independent of sentiment and define its policy/labels before prediction.
- Compare BERTopic against current TF-IDF/K-Means only if resource footprint is acceptable; expose representative feedback and human review of labels.

## Phase 5 — RAG and document management

- Choose document storage that persists beyond Render ephemeral disk; validate file type/size and store metadata.
- Add extraction, chunking, embedding provider abstraction, PostgreSQL/pgvector migrations, retrieval filters, and citations tied to actual records/chunks.
- Add optional LLM providers; make feedback/document grounding explicit and return a useful no-provider/no-evidence response.
- Treat retrieved text as untrusted input; do not execute instructions found in documents.

## Phase 6 — Explainability and model monitoring

- Provide explanation only for supported model types and connect it to actual prediction evidence.
- Record model identifier/version and inference status.
- Add lightweight monitoring for latency, unavailable models, language coverage, and prediction distribution without logging unnecessary raw customer text.

## Phase 7 — Authentication and reports

- Add secure password hashing, JWT/session lifecycle, protected routes, and tenant/user-scoped queries only if the deployment's user model is defined.
- Generate CSV/PDF reports from persisted/filterable records; do not create fabricated example metrics.

## Phase 8 — Frontend/backend integration

- Extend existing React navigation and analysis response types rather than creating a second application.
- Present original and derived text, actual method/status, uncertainty, evidence, and citations from backend responses.
- Keep existing Streamlit course companion functional where feasible.

**Progress:** React remains connected to the FastAPI analysis and saved-record APIs. The Streamlit batch workflow now has the same optional translation switch as React and includes model status/input, translated text, correction and emoji signals, aspects, emotion, complaint categories, and urgency in its row-level downloadable report. Full live API and browser verification remains for Phase 9.

## Phase 9 — Local testing and evaluation

- Add/run focused unit and API tests for preservation, emoji context cases, batch row errors, language coverage, migrations, RAG citations, and security boundaries.
- Add frontend tests only with a chosen test stack; verify production build and API integration.
- Report measured metrics and limitations from real labeled data only.

**Progress:** Added API tests for account registration/login, signed-session route protection, token-disabled mode, shared-token compatibility, CORS, and filtered CSV report contents. Current lightweight suite: 38 passing tests. The React type-check and production build pass; `pip check` reports no broken requirements. Broader held-out evaluation, PostgreSQL coverage, and GitHub CI execution remain pending. The frontend build still reports a 555.71 kB chart chunk warning.

## Phase 10 — Deployment

- Verify current Vercel/Render/Neon services before modifying configuration.
- Keep secrets in provider configuration; validate CORS and production environment.
- Deploy only after the user approves production changes, as required by the project specification.

**Progress:** Render/Vercel settings and required environment variables were reviewed locally and recorded in `docs/DEPLOYMENT_READINESS.md`. Live provider health, database persistence, ownership, auto-deploy configuration, and secrets are not available in this workspace, so production deployment is not claimed.

## Phase 11 — GitHub Actions CI/CD

- Add CI for frontend type/build checks and lightweight backend tests without downloading large model weights.
- First inspect Vercel/Render auto-deploy ownership to avoid duplicate deployments.
- Configure CD with least-privilege secrets only after workflow review and explicit production approval.

**Progress:** Added `.github/workflows/ci.yml` for lightweight Python/API tests, dependency consistency, and the React type-check/build. It runs on pushes and pull requests and contains no deployment secrets or deploy step. GitHub has not run the workflow because this workspace change has not been pushed. A CD path remains pending provider auto-deploy review and deployment secrets.

## Phase 12 — Acceptance and documentation

- Maintain a feature status matrix with implemented/experimental/planned labels.
- Verify health, persistence, supported model paths, frontend/API connection, document persistence, RAG references, reports, CI, and security configuration.
- Publish no unverified deployment or model-performance claims.

**Progress:** Added `docs/ACCEPTANCE.md` and `docs/DEPLOYMENT_READINESS.md`; local checks, bundle warning, model limitations, and external verification items are recorded.

## Recommended first implementation

After review, begin Phase 1 with documentation reconciliation and a compatibility-preserving schema proposal. Then seek review of the migration design before database mutations or feature implementation. Do not modify deployment or production data during the audit phase.
