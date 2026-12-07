# Deployment readiness

## Local preparation

| Area | Prepared setting | Before first hosted release |
|---|---|---|
| Frontend | Vite production build and SPA rewrite in `frontend/vercel.json` | Set `VITE_API_BASE_URL` to the Render API origin in Vercel |
| API | Render blueprint in `render.yaml`; FastAPI health route is `/api/health` | Set `DATABASE_URL`, exact `CORS_ORIGINS`, and stable `AUTH_SECRET_KEY` in Render; account sign-in is required by default |
| Inference | `SENTIMENT_USE_EMBEDDINGS=false` keeps the hosted review model lightweight | Confirm `artifacts/sentiment_review_baseline.joblib` is included in the deployed Git revision |
| Persistence | PostgreSQL support is selected when `DATABASE_URL` is set | Verify the Neon schema migration and create/read/delete persistence round trip |
| RAG | API includes local retrieval and optional Gemini generation | Verify hosted RAG storage persistence; set `GEMINI_API_KEY` only if hosted generation is wanted |
| CI | GitHub Actions runs Python/API tests and the frontend type-check/build | Confirm the workflow passes on GitHub before enabling provider auto-deploys |

## Not verified from this workspace

No Vercel, Render, or Neon project URL or provider credential was supplied for this readiness pass. Live service health, `DATABASE_URL`, CORS, secret configuration, database persistence, and provider auto-deploy behavior therefore remain unverified. The local Render/Vercel configurations are prepared, but the app is not represented as deployed.

## Deployment sequence

1. Configure the Vercel frontend root/build settings and deploy to obtain its origin.
2. Set Render's database, CORS, and API-token secrets; deploy the API and check `/api/health`.
3. Set Vercel's `VITE_API_BASE_URL` to the API origin, then deploy the frontend.
4. Sign in with the shared API token, analyze a synthetic review, export a filtered report, and verify the saved record survives a backend restart.
5. Confirm whether provider auto-deploy is enabled before adding any GitHub Actions CD workflow, to avoid duplicate deployments.

Production deploys are not part of the local CI workflow. The shared token is a prototype access gate and is not suitable as an account/role system for sensitive customer data.
