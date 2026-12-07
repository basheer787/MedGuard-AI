# Application architecture

## Interfaces

The project contains two interfaces over the same Python NLP pipeline:

- **React 18 + TypeScript + Vite** is the professional dashboard and deployment frontend.
- **Streamlit** is retained as a companion demo that directly satisfies the course's Streamlit/Gradio/Colab application option.

The React app calls the FastAPI service under `/api`. For local integrated use, build the Vite app and let FastAPI serve `frontend/dist`, or run Vite separately with its `/api` development proxy. When the React site is deployed on another origin, `VITE_API_BASE_URL` points it to FastAPI and `CORS_ORIGINS` lists the exact allowed site origins.

```mermaid
flowchart LR
  U[Evaluator or analyst] --> R[React dashboard]
  U --> S[Streamlit course demo]
  R --> API[FastAPI REST API]
  S --> NLP[Shared Python analysis service]
  API --> NLP
  NLP --> ORIG[Preserve submitted text]
  ORIG --> PRE[Unicode normalization and validation]
  NLP --> LANG[Script hints + langdetect]
  NLP --> SENT[MiniLM embeddings + Logistic Regression, TF-IDF fallback]
  NLP --> TRANS[Optional local OPUS-MT translation]
  NLP --> KEY[Keywords, aspect heuristics, topic clusters]
  NLP --> DB[(SQLite in local prototype)]
  DB --> DASH[Dashboard, explorer, bulk results]
  DATA[English/Hindi/Spanish tweet benchmark] --> EXP[Training and evaluation scripts]
  EXP --> BASE[TF-IDF + Logistic Regression]
  EXP --> MODERN[MiniLM embeddings + Logistic Regression]
  BASE --> METRICS[Metrics, confusion matrices, errors]
  MODERN --> METRICS
  METRICS --> R
  METRICS --> S
```

## API routes

`backend/api.py` exposes health, summary, feedback search, single analysis, batch analysis, topic discovery, and evaluation endpoints. The API validates request size and captures batch row errors. It serves the built React assets from `frontend/dist` when that directory exists.

## NLP and stored analyses

The analyzer preserves the submitted string as `original_text`, normalizes a separate representation while preserving punctuation and negation, identifies a likely language, estimates sentiment, optionally translates supported text into English, extracts keywords/aspect signals, and saves the result. The legacy `feedback_text` field remains the normalized value for compatibility. SQLite storage is at `data/feedback.sqlite3`; it is automatically created and requires no database server. Versioned additive migrations are tracked in `schema_migrations`; legacy rows are marked because their exact pre-normalized input cannot be recovered.

Sentiment model selection follows available evaluation data: English, German, Spanish, French, Japanese, and Chinese use the review-domain classifier; Hindi uses the tweet-domain model when translation is off; other languages are scored only from an English machine translation when translation is enabled. If there is no usable translation, the service withholds the sentiment label rather than applying an out-of-scope classifier directly. Review-domain bundles are trained on the sampled six-language MARC corpus. MiniLM uses frozen `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embeddings with a Logistic Regression head; it is not sentiment-fine-tuned. Translation-based sentiment for other languages has not been separately benchmarked. Topic clusters and aspect signals are exploratory. Emotion prediction is not configured.

Translation uses `Helsinki-NLP/opus-mt-mul-en` with local Hugging Face weights downloaded lazily. No hosted translation API key is needed. Translation quality is not reported because the project has no human reference translations.

## Training and evaluation

The tweet experiment preserves the source train/validation/test partitions and compares word/bigram TF-IDF with balanced Logistic Regression against frozen multilingual MiniLM embeddings plus Logistic Regression. It reports accuracy, macro precision/recall/F1, confusion matrices, per-language metrics, and actual held-out errors. Results apply to English, Hindi, and Spanish tweets only.

The repository includes scripts and measured results for a sampled Multilingual Amazon Reviews Corpus (MARC) comparison across English, German, Spanish, French, Japanese, and Chinese. MARC does not cover Hindi or Telugu. Review labels are derived from star ratings, so the scores are estimates against rating-based sentiment labels.

## Local and hosted runtime limits

Local execution requires no API keys or external database. Model weights are fetched from Hugging Face on first use. For a split Vercel/Render deployment, set `VITE_API_BASE_URL` and `CORS_ORIGINS`, and configure hosted PostgreSQL through `DATABASE_URL`: free web hosts may discard local files on restart or spin-down. Keep secrets such as a database connection string in host environment settings, never in Git.
