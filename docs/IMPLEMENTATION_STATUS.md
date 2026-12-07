# Implementation Status

Audit snapshot recorded 2026-12-05 before implementation began. “Locally present” in the audit does not mean independently run or verified at that point.

## Work completed after the audit

- Added migration version 1 for separate original, normalized, and future corrected text fields. Historical rows are marked `legacy_normalized_only`; no records are deleted.
- New single and batch analyses carry exact input through the service/API/storage path while retaining normalized `feedback_text` for compatibility.
- The single-analysis view displays original and normalized forms.
- Added tests for migration of a legacy SQLite schema and exact text preservation.
- Reconciled project status and deployment notes against the existing Git remote and current PostgreSQL implementation.
- Added an English correction module with configurable JSON slang mappings, optional SymSpell support, per-word change records, protected product terms, and a request-level disable switch.
- Added Unicode emoji extraction/context signals with a built-in fallback for common emojis when the optional `emoji` dependency is unavailable; disagreement never changes text sentiment.
- Exposed correction and emoji results in the single-analysis views and added the correction option to batch analysis.
- Installed the declared `symspellpy==6.10.2` and `emoji==2.16.0` packages in the project environment and verified ordinary typo correction plus package-backed Unicode emoji extraction.
- Trained and evaluated CPU-sized English/Hindi aspect polarity models on M-ABSA restaurant splits; end-to-end strict triplet F1 was 0.4304 (EN) and 0.3588 (HI).
- Trained/evaluated an eight-label XED emotion model on English annotations and German, Spanish, and French projections; held-out overall micro-F1 0.4424 and macro-F1 0.4361. Runtime language coverage and uncalibrated scores are explicit.
- Added source, terms, evaluation, and limitations in `docs/PHASE3_MODELS.md`; surfaced aspect and emotion model outputs in React and Streamlit.
- Added English/Hindi/Spanish/French complaint and urgency phrase rules, evidence output, UI display, additive schema migration v3, and explicit no-ground-truth limitation in `docs/PHASE4_COMPLAINTS_TOPICS.md`.
- Added a seeded optional K-Means/BERTopic comparison script. BERTopic could not be installed locally, so its comparison remains pending; it stays out of hosted dependencies.
- Added a local RAG slice with `.txt`/`.md` document upload, chunk storage, 384D local retrieval, source-linked feedback/doc excerpts, optional Gemini generation, and additive PostgreSQL pgvector/SQLite schema v4.
- Added RAG upload/retrieve/delete round-trip coverage; total lightweight Python suite is 31 passing tests. React production build and RAG/complaint Streamlit/API smoke checks passed.
- Added signed linear-model feature contributions, explicit unavailability for embedding-model token attribution, persisted versioned inference traces, and a privacy-preserving aggregate monitoring endpoint/UI with schema migration v5.
- Added account registration/sign-in with scrypt password hashes, 12-hour HMAC-signed sessions, additive SQLite/PostgreSQL user migration v6, and protected API routes. `APP_API_TOKEN` remains an optional shared admin token. Per-user data isolation, email verification, password reset, and login rate limiting are not implemented.
- Aligned Streamlit batch analysis with React's optional translation path and expanded the row-level downloadable output with language, model status/input, translation, correction, emoji, aspect, emotion, complaint, and urgency signals.

| Capability | Status | Current implementation / evidence | Target work |
|---|---|---|---|
| React + TypeScript frontend | Implemented | Vite app with dashboard, analysis, batch, explorer, evaluation, configuration | Extend existing screens with new real API outputs |
| Streamlit companion | Implemented | `streamlit_app.py` and `app_pages/` call the same analyzer; batch supports translation and exports the main analysis evidence | Keep the Streamlit output fields in sync with API/frontend changes |
| FastAPI backend | Implemented | Health, analyze, batch, summary, feedback, topics, evaluation routes | Add endpoints only for approved feature modules |
| Language identification | Implemented baseline | Script hints + `langdetect` | Test and document actual short-text/mixed-language coverage |
| Text normalization | Implemented baseline | Unicode NFKC, URL marker, whitespace; punctuation/negation retained | Preserve raw text separately and expose normalized value |
| Spelling correction | Implemented baseline | SymSpell 6.10.2 uses its packaged English frequency dictionary; conservative edit-distance cutoff | Evaluate false corrections and expand protected brand vocabulary |
| Slang normalization | Implemented baseline | `data/slang_dictionary.json`, configurable by `NLP_SLANG_DICTIONARY`; request toggle | Expand/review domain vocabulary and validate ambiguous mappings |
| Emoji extraction/context | Implemented baseline | `emoji` 2.16.0 package path verified; common-emoji fallback; contextual ambiguity and disagreement output | Contextual interpretation remains heuristic |
| Sentiment | Implemented and evaluated | TF-IDF + logistic regression; frozen MiniLM embeddings + logistic regression; separate tweet and review reports | Preserve comparisons; evaluate any replacement before routing |
| Translation | Implemented, optional | Local OPUS-MT multilingual-to-English path | Evaluate with human references; keep out of low-memory deploy unless moved |
| Aspect sentiment | Evaluated prototype | Train-vocabulary matching + char TF-IDF logistic polarity; English/Hindi M-ABSA results documented | Improve unseen term extraction and domain coverage |
| Emotion | Evaluated lightweight model | Eight-label XED char TF-IDF + one-vs-rest LinearSVC for EN/DE/ES/FR | Add customer-review labels and evaluate Hindi/other languages |
| Complaint classification | Rule baseline | English/Hindi/Spanish/French phrase matching with evidence; no gold labels available | Build reviewed labels and evaluate before model claims |
| Urgency prediction | Rule baseline | Separate evidence-based high/medium/low cues; no gold labels available | Validate urgency policy on reviewed support data |
| Topic modeling | Exploratory | TF-IDF + K-Means; optional BERTopic comparison script exists but BERTopic is not installed and has no score | Run optional comparison and obtain human topic review |
| PostgreSQL | Implemented as a persistence option | Conditional psycopg path and additive versioned migration support | Production persistence check; PostgreSQL migration not exercised in this environment |
| pgvector / RAG | Partial | SQLite and PostgreSQL vector schema, local hashing retrieval, source list, optional Gemini generation | Verify Neon migration; evaluate retrieval; protect hosted routes |
| Document upload/storage | Partial | `.txt`/`.md` database-backed upload/list/delete with size/type limits | Add auth/ownership, PDF/DOCX extraction, retention/backup |
| Explainability | Partial | Signed TF-IDF coefficient contributions for linear models; embedding model attribution explicitly unavailable; rules retain evidence phrases | Validate explanations with domain experts; add suitable embedding attribution if needed |
| Inference monitoring | Partial | Per-analysis latency/status/model trace and text-free aggregates over latest 1,000 records | Add alerts, retention, auth, and hosted telemetry after deployment review |
| Dashboard metrics | Implemented baseline | API-derived summary/trends/topics | Add metrics only after corresponding data exists |
| Auth | Implemented prototype accounts | Sign-up/sign-in, scrypt password hashes, signed 12-hour sessions, protected API routes, optional shared admin token | Configure stable `AUTH_SECRET_KEY`; add verification/recovery/rate limiting and per-user workspace isolation before sensitive production use |
| Reports | Implemented CSV | Protected server export filters saved rows by date, product, sentiment, and language; includes NLP evidence fields, capped to latest 1,000 | Add PDF only if needed; paginate large exports |
| Automated tests | Partial | 38 Python tests passed, including account sign-up/sign-in, protected routes, shared-token access, and filtered report CSV; React TypeScript/production build passed; `pip check` reports no broken dependencies | Add CI execution on GitHub and broader PostgreSQL/UI coverage |
| GitHub Actions | CI prepared | `.github/workflows/ci.yml` runs Python/API tests and React type-check/build on push/PR; no weights, deploy hooks, or credentials are included | Confirm the workflow runs in GitHub; add CD only after provider auto-deploy review and secret setup |
| Vercel config | Present, live status unverified | `frontend/vercel.json` and README URL | Verify provider project, build, env, and live routes |
| Render config | Present, live status unverified | `render.yaml` and health URL in README | Verify service, env, health, cold start, and persistence |
| Neon database | Configured by environment contract, live status unverified | `DATABASE_URL` supported | Confirm project/extension and persistent round trip |
| Deployment docs | Partial/stale | Setup documented; contradictory stale statements remain | Reconcile against actual Git and provider state |

## Known model results (reported artifacts, not rerun here)

- Multilingual tweet benchmark: test macro-F1 48.07% TF-IDF and 58.33% frozen MiniLM embeddings.
- Sampled six-language MARC customer-review benchmark: test macro-F1 60.76% TF-IDF and 62.57% frozen MiniLM embeddings.
- The review labels are derived from star ratings. These results do not validate languages or domains outside each report's dataset and split.

## Current phase notes

Original and normalized text are stored separately for new records; historical rows are honestly marked `legacy_normalized_only`. Complaint and urgency outputs are currently transparent phrase-rule cues, with no labeled-data evaluation. Existing `.gitignore` work and the user's sample CSVs are preserved.
