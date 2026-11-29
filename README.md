# MedGuard AI

MedGuard AI is a zero-cost-first academic prototype for multimodal clinical-document workflows. It combines a React + TypeScript dashboard, FastAPI, SQLAlchemy/Alembic, evidence retrieval, guarded model adapters, source-linked summary drafts, and a separate research-only chest X-ray workflow.

**This is not a clinically validated medical device or hospital production system. Use synthetic records only. Model output is a draft, not a diagnosis or treatment recommendation, and requires authorized clinician review.**

## Implemented scope

- Authentication, revocable sessions, administrator-managed users and patient assignments, patient/admission records, and audit events.
- PDF/image upload, page text extraction, optional local Tesseract OCR, local document storage, and patient-scoped evidence retrieval with citations.
- One backend model gateway with manual and automatic routing across Ollama, Gemini, OpenRouter, and OpenAI. Free-eligible provider opt-ins are explicit; paid OpenAI is excluded by `free_only`.
- Evidence-only or model-assisted discharge drafts, source references, lexical support checks, revision history, reviewer workflow, and an optional independent model comparison.
- Twelve repeatable evaluation fixtures with honest `PASS`, `FAIL`, and `BLOCKED` outcomes, including separate manual and automatic routing checks. Model routing also offers an opt-in synthetic JSON/latency benchmark; it is not a quality or clinical benchmark.
- Private Supabase Storage adapter for hosted document persistence; local file storage remains the development default.
- DenseNet121 NIH ChestX-ray14 training/inference/Grad-CAM code. The dataset and trained weights are not included; inference reports unavailable until a checkpoint is installed.
- Local Docker Compose configuration for the API, PostgreSQL, and web frontend. This is a development/demo setup, not a secured clinical deployment.

See [REQUIREMENTS.md](REQUIREMENTS.md) for milestone evidence and outstanding prerequisites.

## Windows setup (Command Prompt)

From the project folder:

```cmd
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
copy backend\.env.example backend\.env
cd /d backend
.venv\Scripts\python.exe -m alembic upgrade head
.venv\Scripts\python.exe -m app.cli create-admin
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Keep that terminal open. The administrator command prompts interactively: enter a valid email address and a strong password; do not paste the next command at the email prompt. To launch the frontend in another terminal:

```cmd
cd /d C:\Users\basheer\Downloads\MedGuard-AI-Milestone-1\MedGuard-AI\frontend
npm.cmd install
npm.cmd run dev
```

Open http://localhost:5173. API root and interactive API documentation are at http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. For the Python environment, run pip and Uvicorn via `backend\.venv\Scripts\python.exe` (from project root) or `.venv\Scripts\python.exe` (from `backend`). Do not run commands from the wrong folder; in Command Prompt use `cd /d`, not PowerShell's `Set-Location`.

SQLite is the default local database. Run Alembic migrations before startup. To use PostgreSQL, set `DATABASE_URL` in `backend/.env` to a valid `postgresql+psycopg://...` URL and run the same migration command. PostgreSQL migration execution is still an outstanding verification item.

## Docker Compose development stack

Install and start Docker Desktop. From the project root:

```cmd
copy backend\.env.example backend\.env
docker compose up --build
```

The app is at http://localhost:8080 and API docs at http://localhost:8080/docs. Compose starts PostgreSQL and runs Alembic before starting the API. Its default database password is for local development only; set `POSTGRES_PASSWORD` before startup for a private local environment. Change the development JWT secret in `backend/.env`. Keep the Postgres and backend data volumes private. Do not expose this stack to the public internet.

Create the initial administrator in a second terminal with `docker compose exec backend python -m app.cli create-admin`. Enter the administrator email and password when prompted.

## Optional AI providers

- **Ollama (local)**: install Ollama, run `ollama pull qwen2.5:1.5b`, and ensure its local service is running. Set `OLLAMA_DEFAULT_MODEL` to an installed model. Inference stays local, subject to your computer's memory and speed.
- **Gemini**: configure `GEMINI_API_KEY` and `GEMINI_MODEL` in the backend environment, then explicitly set `GEMINI_FREE_TIER_ENABLED=true` only after checking your current provider terms and quota. Free availability is not guaranteed and data leaves your machine.
- **OpenRouter**: configure `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` (recommended free route: `openrouter/free`), then explicitly opt in with `OPENROUTER_FREE_TIER_ENABLED=true` only after checking the selected route's current pricing, limits and data terms. The router selects among free models that support the request's needed features; its model choice and availability can change.
- **OpenAI (paid)**: calls are disabled by default. Only configure `OPENAI_API_KEY` and set `OPENAI_PAID_CALLS_ENABLED=true` if you explicitly intend to authorize paid API requests. The free-only policy blocks this provider.

The backend checks provider health without generating a response, confirms task/context/structured-output eligibility, enforces free-only policy, then uses recent success and latency history to rank automatic routes. Manual requests go through the same validation. Cloud model use sends supplied prompts and evidence to that provider; use synthetic material only.

Never commit `.env` or share API keys in chat. Provider keys belong only in your local backend environment or private host environment settings.

## Free non-ByteXL hosting

`render.yaml` is a starting blueprint for a free Render Python API. The React frontend can be hosted separately on Vercel, with Supabase Postgres and a private Supabase Storage bucket for durable data and uploads. It does not deploy itself: create a private GitHub repository, push this folder, create the Supabase project and private bucket, connect the repository to Render for the API, and connect its `frontend` directory to Vercel. Set `VITE_API_BASE_URL` in Vercel and `FRONTEND_ORIGIN`, `DATABASE_URL`, `SUPABASE_URL`, and `SUPABASE_SERVICE_ROLE_KEY` in Render. Never expose the Supabase service-role key in the frontend or repository. Set the exact deployed Vercel URL as the API's CORS origin and redeploy the API.

Follow the full [deployment checklist](DEPLOYMENT.md) for the account setup, database URL format, private provider keys, and routing evaluations.

Render free web services spin down after 15 minutes of inactivity and their local files are lost on restart; the next request can wait about a minute. See [Render's free service limits](https://render.com/docs/free). The Supabase Free plan currently includes 500 MB database and 1 GB file storage, and inactive projects may pause after a week; see [Supabase pricing](https://supabase.com/pricing) and [project pausing](https://supabase.com/docs/guides/platform/free-project-pausing). Limits can change. Use the Supabase session pooler connection string with SQLAlchemy's `postgresql+psycopg://` driver prefix for hosted `DATABASE_URL`; use SSL. This is a synthetic-data academic demo, not a clinical system.

The supplied CA4 brief names ByteXL Nimbus as a required submission platform. This codebase no longer depends on ByteXL, but submitting to another host may require instructor approval or a rubric exception. Confirm that before final submission.

## Research X-ray phase

The optional training stack is listed in `backend/requirements-vision.txt`. The training script expects a licensed/local NIH ChestX-ray14 dataset in the format described by `python backend/scripts/train_xray.py --help`. Dataset acquisition, training, independent evaluation, checkpoint review, and radiologist validation are not done by this repository. Do not interpret model scores or Grad-CAM as a diagnosis.

## API groups

All routes are documented by the running OpenAPI page at `/docs`.

- `/api/health`
- `/api/auth`: register, login, current user, logout, administrator user management
- `/api/ai`: provider/model discovery, route preview, guarded text execution, and explicit synthetic provider benchmark
- `/api/patients`: patient CRUD/archive/restore and administrator-managed assignments
- `/api/admissions`: admission CRUD and cancellation
- `/api/documents`: upload, list, inspect, download, archive
- `/api/rag/query`: patient-scoped cited evidence retrieval
- `/api/summaries`: generate, edit, review, verify, and inspect draft versions
- `/api/evaluations`: list/run ten deterministic fixtures and view run history
- `/api/audit`: administrator-only audit history
- `/api/vision`: research checkpoint status and local image inference

## Verification

Run backend checks from the backend folder with `.venv\Scripts\python.exe -m pytest -q`; build the UI from `frontend` with `npm.cmd run build`. These checks confirm code and deterministic fixtures only. They do not validate clinical quality, real provider availability, the X-ray checkpoint, PostgreSQL, or a hosted deployment.
