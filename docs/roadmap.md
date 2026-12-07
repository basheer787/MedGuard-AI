# Project phases and completion status

## Phase 1 — problem framing and architecture · complete

Defined the target as exploratory multilingual customer-feedback analysis, selected a local-first architecture, documented likely datasets/model constraints, and separated benchmark performance from customer-review claims.

## Phase 2 — data and NLP experiments · complete for selected benchmarks

Implemented Unicode-aware preprocessing, script hints for Hindi and South Indian scripts, language fallback detection, sentiment baselines, optional translation, keywords/aspects, and exploratory topics. Audited and compared models on the English/Hindi/Spanish Cardiff multilingual tweet benchmark, then downloaded and evaluated a sampled six-language MARC customer-review corpus on its original splits. See `docs/evaluation.md` for separate domain results and limitations.

## Phase 3 — persistence and service layer · existing baseline; provenance upgrade in progress

The shared Python analysis service writes results to local SQLite, which is created automatically. Both the Streamlit app and the FastAPI service call it. PostgreSQL is also supported when `DATABASE_URL` is configured. Version 1 adds separate original and normalized text fields without dropping existing data; old records are labeled `legacy_normalized_only` because their original inputs cannot be reconstructed. Hosted database persistence still needs a live deployment check.

## Phase 4 — application interface · complete locally

The React + TypeScript + Vite dashboard is the requested professional web frontend, backed by FastAPI. The Streamlit app remains as the course-rubric companion. Both have dashboard, analysis, batch, feedback explorer, and evaluation flows. The React production build succeeds; the Python suite has 12 passing tests.

## Phase 5 — local end-to-end integration · verified for Streamlit; React/API build verified

Single and batch analysis call the shared NLP service and persist outputs to SQLite. Dashboard and explorer pages read those records; exports are generated from user-selected CSVs and filtered rows. The Streamlit page and NLP tests have passed; the React production bundle compiles. Cloud deployment and production database persistence have not been verified.

## Phase 6 — evaluation and error analysis · complete for selected tweet and review benchmarks

Reports accuracy, macro precision/recall/F1, confusion matrices, per-language metrics, and held-out errors for both models on the tweet benchmark and sampled customer-review data. Official source splits are preserved; fitting uses training rows only. On the six-language MARC sample, test macro F1 is 60.76% for character TF-IDF and 62.57% for frozen MiniLM embeddings. Neutral-class performance remains weak. Hindi, Telugu, and Malayalam are not included in this review benchmark. Translation has no BLEU/chrF result because reference translations are unavailable; aspect and topic results remain exploratory.

## Phase 7 — submission documents · complete

README setup and reproduction steps, a 2–3 page report, architecture/model/data notes, evaluation/error analysis, sample CSV, dependency files, and project phase status are included. Team/student identification fields are intentionally blank until instructor confirmation.

## Phase 8 — customer-review validation and free deployment · in progress

1. **Complete for the sampled languages:** MARC TF-IDF vs. MiniLM comparison and held-out error analysis are generated for English, German, Spanish, French, Japanese, and Chinese. See `reports/review_model_comparison.json`.
2. Obtain a suitably licensed, labeled Hindi and Telugu review dataset or an instructor-approved evaluation sample. Without these rows, do not claim sentiment accuracy for those languages.
3. **Deployment preparation present:** React is configured for Vercel; `render.yaml` prepares the FastAPI service; the API supports PostgreSQL through `DATABASE_URL` while SQLite remains the local default. The free deployment selects TF-IDF inference to fit Render's 512 MB memory limit. Remaining: verify provider configuration, set environment values, and perform a hosted end-to-end check. The repository has a GitHub remote, but live provider state was not verified.
4. Walk through both local interfaces and the synthetic sample CSV on the presentation computer. Enter assigned student/team details only after instructor confirmation.
