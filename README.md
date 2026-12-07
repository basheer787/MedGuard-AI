# MultiLingua AI — Multilingual Customer Feedback Analysis and Insights

An academic NLP prototype that upgrades the existing **Multilingual Customer Feedback Translator & Analyzer** into one workspace for multilingual customer feedback. Users can analyze a single message or upload a CSV, inspect language and sentiment results, optionally translate supported feedback into English, and explore saved messages and recurring themes.

> **Research prototype:** sentiment predictions are estimates. Metrics below apply only to the named datasets and splits. Translation-based sentiment for languages outside the customer-review benchmark has not been evaluated end to end.

## Contents

- [Problem and objectives](#problem-and-objectives)
- [Application workflow](#application-workflow)
- [Technology stack and architecture](#technology-stack-and-architecture)
- [Current NLP workflow](docs/NLP_WORKFLOW.md)
- [Models and language coverage](#models-and-language-coverage)
- [Datasets](#datasets)
- [Training and evaluation](#training-and-evaluation)
- [Run locally](#run-locally)
- [Deploy](#deploy)
- [Repository map](#repository-map)
- [Limitations and future work](#limitations-and-future-work)
- [Sources and usage terms](#sources-and-usage-terms)

## Problem and objectives

Customer-support teams may receive feedback in different languages and need to understand what customers are saying. This project demonstrates a reproducible NLP pipeline that:

1. Validates and normalizes user-submitted feedback.
2. Preserves the exact submitted text separately from normalized analysis text for new records.
3. Estimates the message language.
4. Predicts negative, neutral, or positive sentiment when a suitable classifier is available.
5. Optionally translates supported non-English feedback into English.
6. Extracts keywords and exploratory aspect signals.
7. Saves results for a dashboard, feedback explorer, and topic analysis.

Legacy database rows predate raw-text preservation. The additive migration marks those rows `legacy_normalized_only`; their exact submitted text cannot be recovered from the old normalized value.

The project compares a classical TF-IDF baseline with a modern multilingual embedding approach, evaluates both on held-out splits, and documents error cases and language/domain limitations.

## Application workflow

```text
Text entry or CSV upload
        ↓
Input validation and conservative Unicode cleanup
        ↓
Language estimate (script hints + langdetect; optional fastText 176-language model)
        ↓
Sentiment routing:
  • Review-supported language → customer-review classifier
  • Hindi without translation → tweet-trained classifier (domain caveat)
  • Opted-in language among 12 model-card languages → optional multilingual sentiment candidate
  • Other supported language + translation enabled → English translation → review classifier
  • No usable model/translation → sentiment marked unavailable
        ↓
Emoji context + emotion / complaint / urgency / aspect signals + keywords + topic clusters
        ↓
Save result and display it in the dashboard / explorer
```

See [multilingual coverage, model setup, and resource notes](docs/MULTILINGUAL_COVERAGE.md). Language identification coverage does not imply sentiment-model coverage.

Optional topic-method comparison and RAG retrieval smoke evaluation are described in [Phase 4](docs/PHASE4_COMPLAINTS_TOPICS.md) and [Phase 5](docs/PHASE5_RAG.md). These offline experiments do not run inside the hosted API.

Preprocessing applies Unicode NFKC normalization, replaces URLs with a marker, and collapses whitespace. It preserves punctuation, casing, and negation because they can affect sentiment. Text is rejected if it is blank or exceeds the API limit of 10,000 characters. CSV upload is limited to 5 MB and 1,000 rows in the React interface.

## Technology stack and architecture

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | React 18, TypeScript, Vite | Dashboard, single-message analysis, batch CSV upload, evaluation, and feedback browsing. |
| API | Python, FastAPI, Uvicorn | Receives analysis requests and serves dashboard, feedback, topic, and evaluation endpoints. |
| NLP | scikit-learn, Hugging Face Transformers, PyTorch, langdetect | Preprocessing, language estimation, sentiment, translation, keywords, aspects, and topic discovery. |
| Local database | SQLite | Saves local analyses automatically. |
| Hosted database | Neon PostgreSQL | Persistent storage for the hosted API when `DATABASE_URL` is configured. |
| Hosting | Vercel + Render + Neon | Vercel serves the React build; Render runs FastAPI; Neon stores hosted feedback records. |
| Course companion | Streamlit | Provides a second interactive demo that meets the course guideline's Streamlit/Gradio/Colab application option. |

The React app calls FastAPI through `/api`. Locally, FastAPI can serve the built React app, or Vite can run separately and proxy API requests. Streamlit calls the same Python analysis modules. Vercel serves only the frontend; Python inference happens in the API service, not in the browser. The React workspace requires account sign-in by default. Sign-up accounts are stored in the configured SQLite/PostgreSQL database; passwords are scrypt-hashed and sessions expire after 12 hours. `/api/health` and `/api/auth/status` remain public for service checks. Accounts currently share one workspace and do not provide per-user data isolation, email verification, or password recovery. `APP_API_TOKEN` remains an optional shared administrative bearer token. The Reports page exports filtered saved feedback as CSV (up to the latest 1,000 records).

Database schema changes use additive versioned migrations in `backend/database/migrations.py`; details are in [`docs/DATABASE_SCHEMA.md`](docs/DATABASE_SCHEMA.md). The current migration preserves the existing `feedback_text` compatibility field while adding separate original and normalized text fields.

## Models and language coverage

### Sentiment classifiers

| Classifier | How it works | Use in this project |
|---|---|---|
| TF-IDF + Logistic Regression | Converts text into word/bigram features for the tweet experiment and character n-gram features for the review experiment, then fits a class-balanced Logistic Regression classifier. | Classical baseline; also the lightweight fallback used by the live Render deployment. |
| Frozen multilingual MiniLM embeddings + Logistic Regression | Uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` to create sentence embeddings. The MiniLM weights stay frozen; a Logistic Regression head is fitted on the labeled training split. | Modern model comparison. This is **not** fine-tuning MiniLM. Locally it can be used when the optional transformer runtime and saved embedding classifier are available. |

The app routes customer-review sentiment directly for English, German, Spanish, French, Japanese, and Chinese because those are the MARC review languages evaluated here. Hindi can use the tweet-trained model when translation is off; this does **not** establish Hindi customer-review accuracy. For other languages, the app can estimate sentiment from an English translation when translation is enabled and succeeds. Those translated predictions are not benchmark-validated.

### Language detection is not sentiment coverage

- `langdetect` supports **55 languages**. Unicode script hints add likely identification for several writing systems. The app has names for 65 language codes plus “Other,” but that is not a guarantee that every one is reliably detected.
- Short text, code-mixing, transliteration, and shared scripts can cause wrong language estimates. For example, Hindi, Marathi, and Nepali share Devanagari; Bengali and Assamese share a script; Cyrillic text may be Russian or another language.
- The translation checkpoint `Helsinki-NLP/opus-mt-mul-en` lists 120 source languages. The application currently allowlists 65 language codes (including English) for translation attempts. Its actual translation quality and code mapping still need to be checked by language.
- **Direct customer-review sentiment evaluation covers six languages.** A language appearing in the detector or translation model does not mean the sentiment classifier was evaluated for it.

The detector is in `backend/nlp/language.py`; the translator is in `backend/nlp/translation.py`; sentiment model loading and fallback routing are in `backend/nlp/sentiment.py` and `backend/services/analyzer.py`.

### Other analysis components

- **Keywords:** extracted lexical signals for the message.
- **Aspect signals:** heuristic term matching, not a validated production aspect-based sentiment model.
- **English correction:** a configurable slang dictionary and optional SymSpell suggestions; non-English text is left unchanged, and correction can be disabled per request.
- **Emoji context:** Unicode emoji extraction and conservative context signals. The text sentiment model remains the final sentiment source; sarcasm is not predicted.
- **Topics:** TF-IDF + KMeans clusters across stored messages. Generated topic labels need human review.
- **Emotion:** an evaluated eight-label XED prototype is available for English, German, Spanish, and French; scores and domain limits are documented in `docs/PHASE3_MODELS.md`.

## Datasets

### 1. Multilingual Amazon Reviews Corpus (MARC)

The customer-review experiment samples the English, German, Spanish, French, Japanese, and Chinese splits from a Hugging Face data-file mirror of MARC. The downloader preserves official train, validation, and test partitions and samples by each 1–5 star rating using a fixed seed. After dropping 26 exact duplicate review bodies, the selected dataset contains **35,974 rows**:

| Split | Rows |
|---|---:|
| Train | 14,995 |
| Validation | 5,994 |
| Test | 14,985 |

Star ratings are mapped to sentiment as follows: **1–2 = negative, 3 = neutral, 4–5 = positive**. This is a proxy label: a review body may be mixed or may not match its overall star rating. The sample is not committed to the repository; retrieve it with the downloader. Follow the upstream research/non-commercial data terms.

### 2. Cardiff multilingual tweet sentiment

The separate tweet experiment uses the English, Hindi, and Spanish configurations from `cardiffnlp/tweet_sentiment_multilingual`, with negative, neutral, and positive classes. Its official splits are preserved: **5,517 train, 972 validation, and 2,610 test examples** (9,099 total). This is social-media text, not customer-review data. Do not present its scores as customer-review performance.

## Training and evaluation

Training is an offline, reproducible step. The app loads saved classifier artifacts; it does not retrain on every user request.

### Reproduce the tweet experiment

From the project root in PowerShell, using Python 3.11 or 3.12:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe scripts\download_tweet_sentiment.py --languages english hindi spanish
.\.venv\Scripts\python.exe scripts\audit_dataset.py datasets\processed\tweet_sentiment_multilingual.csv --text-column text --label-column label
.\.venv\Scripts\python.exe scripts\train_evaluate.py datasets\processed\tweet_sentiment_multilingual.csv --text-column text --label-column label --split-column split --language-column language
.\.venv\Scripts\python.exe scripts\compare_models.py datasets\processed\tweet_sentiment_multilingual.csv
```

### Reproduce the customer-review experiment

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe scripts\download_amazon_reviews.py --languages en de es fr ja zh
.\.venv\Scripts\python.exe scripts\compare_review_models.py
```

The training scripts fit only on the train split, compare on validation, and report final metrics on the held-out test split. The model comparison reports accuracy, macro precision/recall/F1, confusion matrices, per-language results, and example errors. Output reports are saved under `reports/`; classifier bundles are saved under `artifacts/`.

## Retrieval assistant (Phase 5)

The React app can index `.txt`/`.md` policy files and answer questions from those chunks and saved customer feedback. The local default uses a CPU-only character n-gram hashing vectorizer and returns retrieved excerpts with source IDs. It does not generate an answer unless an optional Gemini API key is configured. See [`docs/PHASE5_RAG.md`](docs/PHASE5_RAG.md) for storage, provider, data-handling, and deployment details.

For semantic multilingual embeddings, install the optional model dependencies and set `RAG_EMBEDDING_PROVIDER=sentence-transformers`. For Gemini generation, set `GEMINI_API_KEY` and optionally `GEMINI_MODEL`. Retrieved feedback/documents are sent to Gemini when generation is enabled.

### Measured results

| Dataset/domain | Model | Test accuracy | Test macro F1 |
|---|---|---:|---:|
| Tweets: English, Hindi, Spanish | Word/bigram TF-IDF + Logistic Regression | 48.20% | 48.07% |
| Tweets: English, Hindi, Spanish | Frozen MiniLM embeddings + Logistic Regression | 58.62% | 58.33% |
| MARC reviews: six languages | Character TF-IDF + Logistic Regression | 65.30% | 60.76% |
| MARC reviews: six languages | Frozen MiniLM embeddings + Logistic Regression | 65.84% | 62.57% |

The results are specific to each dataset, split, and labeling scheme. On the MARC sample, neutral sentiment was the most difficult class for MiniLM (F1 39.98%). See [`docs/evaluation.md`](docs/evaluation.md), [`reports/model_comparison.json`](reports/model_comparison.json), and [`reports/review_model_comparison.json`](reports/review_model_comparison.json) for more detail and held-out error examples.

## Run locally

### Option A: React dashboard + FastAPI

Prerequisites: Python 3.11 or 3.12 and Node.js/npm. Open PowerShell in this repository.

Install the API and frontend dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
npm --prefix frontend ci
```

For local MiniLM inference and translation, install the optional model runtime too:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
```

For the integrated local page, build React:

```powershell
npm --prefix frontend run build
```

Then start the API in Terminal 1 and open <http://localhost:8000>:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

For frontend development with hot reload, start Vite in Terminal 2 and open the local URL it prints (normally <http://localhost:5173>):

```powershell
npm --prefix frontend run dev
```

The Vite dev server proxies `/api` to FastAPI on port 8000. The first local use of MiniLM or translation may download model weights from Hugging Face, so internet access and extra disk/RAM are needed. No NLP API key is required.

### Option B: Streamlit course demo

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open <http://localhost:8501>. The local SQLite database is created automatically at `data/feedback.sqlite3`. Keep the terminal open while using the app. `start_dashboard.ps1` is also provided as a shortcut.

### Sample CSV files

The repository contains:

- `data/sample_feedback.csv` — synthetic starter records for batch analysis.
- `data/sample_multilingual_language_detection.csv` — sample messages for checking language estimates.
- `data/sample_multilingual_sentiment.csv` — sample messages with expected labels and coverage notes. Languages outside the sentiment benchmark may correctly show sentiment as unavailable unless translation is installed, enabled, and supported.

In the React app, open **Batch analysis**, upload a CSV under 5 MB, and choose the feedback-text column. The app supports up to 1,000 rows per upload. Enable **Translate non-English feedback before sentiment analysis** to request English translation for languages without a direct sentiment model; the result table and downloaded CSV include the translation and any sentiment limitation note. Translation still requires the optional model packages and a supported source language.

## Deploy

The current deployment uses three services:

1. **Vercel** serves the React frontend from the `frontend` root directory using `npm run build` and `dist` output.
2. **Render** runs the FastAPI backend from the repository root using `render.yaml`.
3. **Neon PostgreSQL** stores hosted analysis records through the backend's `DATABASE_URL` environment variable.

Live links (may change if services are renamed):

- Frontend: <https://feedback-intelligence-gules.vercel.app/>
- API health check: <https://feedback-intelligence-api-r84w.onrender.com/api/health>

### Required deployment configuration

Set these in the hosting dashboards; **never commit their values or passwords to Git**:

| Service | Variable | Value |
|---|---|---|
| Vercel | `VITE_API_BASE_URL` | Render API base URL, with no trailing slash. |
| Render | `DATABASE_URL` | Neon PostgreSQL connection string. Keep it secret. |
| Render | `CORS_ORIGINS` | Exact Vercel origin, for example `https://feedback-intelligence-gules.vercel.app` (no trailing slash). |
| Render | `PYTHON_VERSION` | `3.12.8` as configured in `render.yaml`. |
| Render | `SENTIMENT_USE_EMBEDDINGS` | `false` for the current free service configuration, to use the smaller sentiment model. |

After changing Vercel environment variables, redeploy the frontend. After changing Render environment variables or backend code, rebuild/redeploy the Render service. Confirm the API health URL returns JSON with `"status":"ok"`.

### Current free-deployment limitations

- Vercel hosts the frontend, not the Python NLP model.
- Render Free uses the lightweight `requirements-api.txt`; it does not install the optional transformer packages required for OPUS-MT translation. Therefore the deployed app can detect Malayalam, for example, while translation-based sentiment is unavailable.
- Render Free has 512 MB RAM and can sleep when idle. Installing/loading transformer models there may exceed memory or cause cold-start delays. Translation works locally when `requirements-models.txt` and the model weights are available.
- The deployed direct sentiment uses the TF-IDF review classifier because `SENTIMENT_USE_EMBEDDINGS=false`. Translation-based sentiment for the additional languages requires a model-capable backend and still needs language-specific evaluation.
- Hosted records should use Neon/PostgreSQL. Render local disk is ephemeral; SQLite is for local development.
- No NLP provider API key is required. The hosted database connection string is a secret and must be configured privately in Render.

For a deployment walkthrough, see [`docs/deployment.md`](docs/deployment.md) and the [`deployment readiness checklist`](docs/DEPLOYMENT_READINESS.md). For local evidence and remaining external checks, see [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md), [`docs/roadmap.md`](docs/roadmap.md), and [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

## Repository map

```text
backend/
  api.py                    FastAPI routes and static React hosting
  database/                 SQLite/PostgreSQL persistence and additive migrations
  nlp/                      Language, sentiment, translation, keywords, aspects, topics
  services/                 Analysis orchestration and dashboard summaries
frontend/
  src/                      React pages, API client, styles
  vercel.json               Vercel route configuration
app_pages/                  Streamlit companion pages
scripts/                    Dataset download, audit, training, and comparison scripts
datasets/                   Local/generated benchmark data (not all files are committed)
artifacts/                  Trained classifier bundles and generated experiment artifacts
reports/                    Metrics, comparisons, and short project report
docs/                       Architecture, evaluation, deployment, and data documentation
data/                       Synthetic/sample CSVs and local SQLite database
```

Important scripts:

- `scripts/download_tweet_sentiment.py` — retrieve selected Cardiff tweet splits.
- `scripts/audit_dataset.py` — check data quality and label counts.
- `scripts/train_evaluate.py` — fit/evaluate the classical tweet baseline.
- `scripts/compare_models.py` — compare tweet TF-IDF and MiniLM embedding classifiers.
- `scripts/download_amazon_reviews.py` — stream and sample MARC reviews by language, split, and star rating.
- `scripts/compare_review_models.py` — compare customer-review classifiers.

Main API routes: `GET /api/health`, `GET /api/auth/status`, `GET /api/summary`, `GET /api/feedback`, `POST /api/analyze`, `POST /api/batch`, `GET /api/topics`, `GET /api/evaluation` (plus `/api/evaluation/reviews`), protected `GET /api/reports/feedback.csv`, and document/chat routes for the RAG assistant. FastAPI's interactive API documentation is available at `/docs` while the API is running.

Analysis results include feature-contribution explanations for supported linear models and a versioned inference trace. `GET /api/monitoring` summarizes saved latency, model IDs, component statuses, and fallback use without returning message content. See [`docs/PHASE6_XAI_MONITORING.md`](docs/PHASE6_XAI_MONITORING.md) for limits.

## Limitations and future work

- Language detection is an estimate. Shared scripts, short messages, transliteration, and code-mixing can reduce accuracy.
- Sentiment coverage is narrower than language detection. Translation into English can introduce meaning or polarity errors.
- The app has no labeled Telugu or Malayalam customer-review benchmark. Do not report direct sentiment accuracy for those languages.
- MARC star ratings are proxy labels and mixed reviews can disagree with the rating. Neutral sentiment is particularly difficult in this sample.
- Aspect, emotion, complaint, urgency, and topic outputs have limited labeled-domain coverage; review [`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md) before interpreting them.
- RAG uses lexical hashing by default; semantic embeddings and Gemini generation are optional. API authentication is a shared bearer token rather than individual user accounts. GitHub Actions CI is configured but has not run remotely; automated deployment workflows remain pending provider integration review.
- The project has no human reference translations, so it reports no BLEU/chrF translation score.
- The prototype is not production-ready for sensitive customer data. Use synthetic/sample feedback for demos unless consent, privacy, and governance requirements have been addressed.

Recommended next research steps are to collect suitably licensed customer reviews for Hindi, Telugu, Malayalam, and other target languages; run per-language held-out evaluations; compare translation-based and direct multilingual sentiment; validate translation against human references; and annotate aspect sentiment for a small evaluation set.

## Sources and usage terms

- [Multilingual Amazon Reviews Corpus (MARC), Amazon Science](https://www.amazon.science/publications/the-multilingual-amazon-reviews-corpus). The downloaded mirror/sample has research/non-commercial terms; review source terms before use or redistribution.
- [Cardiff NLP multilingual tweet sentiment dataset](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual). The dataset card describes its license and Twitter-related terms; comply with the source terms.
- [Helsinki-NLP OPUS-MT multilingual-to-English](https://huggingface.co/Helsinki-NLP/opus-mt-mul-en) for optional translation.
- [Multilingual MiniLM sentence embeddings](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) for the modern-model experiment.
- Student/team name and roll number should only be entered after instructor confirmation.

