# Free deployment: React + FastAPI + PostgreSQL

For the current local readiness state and explicit unverified items, see [`DEPLOYMENT_READINESS.md`](DEPLOYMENT_READINESS.md) and [`ACCEPTANCE.md`](ACCEPTANCE.md).

This project can be deployed as a personal/academic prototype with a static React site on Vercel, a FastAPI service on Render Free, and PostgreSQL on Neon's Free plan. The API supports both SQLite for local work and PostgreSQL when `DATABASE_URL` is set.

## What the free tier means

- Render Free web services sleep after 15 minutes without traffic; the first request after that can take about a minute. The service has 512 MB RAM and an ephemeral filesystem. Never use SQLite for hosted records.
- Neon Free currently includes 100 CU-hours per project monthly, 1 GB of storage per project, and 5 GB of monthly public transfer. Compute scales to zero after inactivity. Free-tier quotas and terms can change.
- Vercel Hobby is free for personal, non-commercial projects. Do not use it for a commercial product.
- This setup is for a class demo, not a production service. Avoid entering personal or sensitive customer feedback.

## Before deploying

1. Create a GitHub repository and push this project. Review `.gitignore` and do not commit `.env` files, credentials, datasets with restricted use, `.venv`, or generated database files. The small trained review TF-IDF artifact `artifacts/sentiment_review_baseline.joblib` must be committed for hosted sentiment inference.
2. Create a Neon project and copy its pooled or direct PostgreSQL connection string. Keep the password private.
3. Import the repository into Vercel first and set its Root Directory to `frontend`. Set the build command to `npm run build` and output directory to `dist`. You can leave `VITE_API_BASE_URL` unset for this first deployment; the dashboard will not load its API data yet. Deploy once to obtain the exact Vercel site origin.
4. Deploy the backend from the repository to Render. `render.yaml` contains the service settings. Select the free instance and configure:
   - `DATABASE_URL`: the Neon connection string
   - `CORS_ORIGINS`: the exact Vercel site origin (no trailing slash)
   - `AUTH_SECRET_KEY`: a stable random value of at least 32 characters, used to sign account sessions
   - `AUTH_REQUIRED=true`: keep account sign-in enabled
   - `APP_API_TOKEN`: optional legacy shared admin token; normal users create individual accounts in the app
   - `SENTIMENT_USE_EMBEDDINGS=false`: uses the smaller TF-IDF review classifier to fit the free backend's 512 MB RAM
5. Wait for Render to finish, then verify `https://YOUR-RENDER-SERVICE.onrender.com/api/health` returns `{"status":"ok", ...}`. Save the service's public URL.
6. In Vercel, set `VITE_API_BASE_URL` to the Render service URL with no trailing slash and redeploy. The `frontend/vercel.json` rewrite supports React routes.
7. Open the Vercel URL; analyze a message, then check the Feedback Explorer. Sleeping/restarting Render should not erase records because they are in Neon.

No model-provider API key is required for account sign-in. Neon gives a database URL (a secret connection credential), and the browser needs the backend URL. Account registration and session login are implemented, but there is no email verification, password reset, login rate limiting, or per-user data isolation. Optional machine translation is not enabled in this lightweight free deployment. For translation, enable model dependencies only after checking available memory; loading the transformer into Render Free may exceed its RAM limit. Local setup can still use translation as described in the README.

## Repository and provider state

This workspace is already a Git repository with a configured GitHub remote. Confirm the intended branch is pushed and that provider integrations point to it before deploying. Do not publish a database URL or other secret in source control. Live provider status and production persistence must be verified from the provider dashboards and health endpoints.
