# Project acceptance snapshot

Updated 2026-12-07. This snapshot records checks run in the local workspace; it does not claim a live deployment.

## Local acceptance

- [x] fastText `lid.176.ftz` installed and smoke-checked with English, Hindi, and Spanish text; API capability status reports 176-language identification.
- [x] BERTopic and sentence-transformers optional packages installed locally; same-sample K-Means/BERTopic comparison ran on 1,500 English MARC reviews. Intrinsic results are recorded in `reports/topic_method_comparison.json`; this is not a human-labeled accuracy evaluation.
- [x] Account sign-up/sign-in, password hashing, expiry-bound signed sessions, protected dashboard access, duplicate registration, and invalid-password behavior covered by API tests.
- [x] Final local verification: 38 Python tests passed, React TypeScript/Vite production build passed, and `pip check` reported no broken requirements.
- [x] Existing project architecture retained: React + TypeScript, FastAPI, Streamlit, and SQLite/PostgreSQL repository support.
- [x] Lightweight NLP/API test suite: 35 tests passed, including migrations, feedback provenance, emoji/correction behavior, RAG retrieval/storage, monitoring privacy, shared-token access, CORS rejection behavior, and filtered report CSV output.
- [x] Frontend production build: TypeScript check and Vite build passed. Vite warns that the charts chunk is 555.71 kB minified.
- [x] Streamlit batch page: AppTest rendered the entrypoint and bulk-analysis page; after CSV upload, the translation option appeared and the page reported no exceptions.
- [x] Python environment: `pip check` reported no broken installed requirements before adding the CI-only `httpx2` requirement. Installing `httpx2` locally was unavailable because this machine could not resolve PyPI; `requirements-test.txt` and CI are configured to install it.
- [x] CI workflow: backend tests, dependency check, and frontend type-check/build are configured for pushes and pull requests. The workflow has not run on GitHub because no push was performed.
- [x] Deployment configuration: Render blueprint, Vercel SPA rewrite, lightweight inference setting, and secret names are documented and reviewed locally.

## External acceptance still required

- [ ] Run the GitHub Actions workflow on the repository after pushing the branch.
- [ ] Confirm Vercel, Render, and Neon project ownership, URLs, settings, and auto-deploy behavior.
- [ ] Configure production secrets and verify live API health, browser CORS/auth flow, saved-record persistence, report export, and RAG persistence.
- [ ] Review provider auto-deploy ownership before enabling a second CD path.

See [`DEPLOYMENT_READINESS.md`](DEPLOYMENT_READINESS.md) for the hosted setup sequence and required environment values. Avoid entering sensitive customer data into this academic prototype.
