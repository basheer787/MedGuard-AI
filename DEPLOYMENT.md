# Free deployment checklist: Render, Supabase, Vercel

This setup uses Render for the FastAPI API, Vercel for the React frontend, and Supabase for Postgres and private document storage. The `render.yaml` file defines the API service. The app is not deployed yet; these external accounts and settings are still needed.

## 1. Create the Supabase resources

1. Create a Supabase project on the Free plan and save the database password privately.
2. In Storage, create a **private** bucket named `medguard-documents`.
3. Copy the project URL and the server-only service-role key. Never put the service-role key in the frontend, GitHub, or chat.
4. Copy the connection string for the session pooler. In Render, set `DATABASE_URL` to that URL with the SQLAlchemy driver prefix `postgresql+psycopg://` and SSL enabled. Keep the username, password, host and port Supabase supplies.

Supabase's current Free allowance and inactivity pause rules are documented at [pricing](https://supabase.com/pricing) and [project pausing](https://supabase.com/docs/guides/platform/free-project-pausing). The database and storage contain synthetic development data only.

## 2. Push the project to a private GitHub repository

From the project root, create an empty **private** repository on GitHub, then run these in PowerShell. Replace the remote URL with the one GitHub shows for your private repository:

```powershell
git init
git add .
git status --short
# Confirm .env files, databases, uploaded records, and API keys are not staged.
git commit -m "Prepare MedGuard AI deployment"
git branch -M main
git remote add origin https://github.com/YOUR-ACCOUNT/YOUR-PRIVATE-REPOSITORY.git
git push -u origin main
```

`.gitignore` excludes `.env`, databases, uploads, model weights, virtual environments and `node_modules`. If this folder already has a Git remote, keep it and use that repository instead of running `git init`/`git remote add` again.

## 3. Deploy the API to Render

1. Connect Render to the private GitHub repository and create a Blueprint from `render.yaml`. It creates the API service only.
2. Set the prompted private values on the API service: `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `FRONTEND_ORIGIN` (set this after Vercel creates the frontend URL). Keep the generated `JWT_SECRET_KEY` private.
3. The API start command runs `alembic upgrade head` before Uvicorn. Confirm `/api/health` responds and `/docs` loads after the first deploy.

## 4. Deploy the frontend to Vercel

1. Import the same private GitHub repository into Vercel.
2. Set **Root Directory** to `frontend` and use the Vite framework preset. The build command is `npm run build` and the output directory is `dist`.
3. Add the environment variable `VITE_API_BASE_URL` with the Render API URL followed by `/api`, for example `https://your-api.onrender.com/api`.
4. Deploy. Copy the exact Vercel site URL and set it as Render's `FRONTEND_ORIGIN`, then redeploy the Render API so browser requests pass CORS.

Vercel's free Hobby plan is intended for personal, non-commercial projects. This course prototype fits a personal demo; check your course rules before using it for a formal submission.

The current Render Free web service sleeps after 15 idle minutes, has ephemeral local files and may take about a minute to wake. This is why this project uses Supabase for durable database and uploaded-document storage. See [Render free limits](https://render.com/docs/free).

## 5. Create the first hosted administrator

Render's free service has no shell session. After the first successful API deploy has applied database migrations, create the administrator from a local terminal using the backend environment and the hosted Supabase `DATABASE_URL`. Do not commit or send that URL. Then use the hosted `/docs` page to log in and create the other role accounts.

## 6. Enable model providers

Provider key fields are private API-service environment variables. Configure at least two distinct providers to demonstrate fallback and three if your CA4 rubric asks for that. Choose each provider's currently available model ID from its account dashboard. Review its data-use terms and free quota before setting its `*_FREE_TIER_ENABLED=true` flag. The blueprint starts all cloud-provider free flags disabled; OpenAI paid calls are not enabled or selected automatically.

Configure any combination of:

- `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FREE_TIER_ENABLED`
- `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `OPENROUTER_FREE_TIER_ENABLED`

The free flags are your explicit policy decision, not a guarantee of provider quota or terms. For hosted use, Ollama on your personal computer is not a reachable hosted provider unless you separately operate a secure public service; do not expose your computer's Ollama port.

## 7. Confirm the independent routing evaluations

Sign in to the app and open **Evaluations**. Run all 12 deterministic cases. ET11 checks manual provider/model validation and paid-provider blocking. ET12 checks backend automatic selection and eligible fallbacks. Then open **Model routing** and run the synthetic format/latency benchmark; it sends a fixed non-clinical JSON marker, never patient data. Preview both modes for `clinical_extraction`, `discharge_summary`, `verification`, and `document_qa`; execute a synthetic prompt only after at least one healthy provider is configured. A live API key is needed for actual model calls. ET6 and ET7 stay `BLOCKED` until live independent-model comparison and timeout/fallback injection are performed.

## Course submission constraint

This app no longer uses a ByteXL integration. The supplied CA4 assignment says ByteXL Nimbus is the required submission host, so using Render instead may require written instructor approval or a rubric exception. Render + Supabase can host the app, but cannot change that course rule.
