# Phase 7: API access and reports

## Account sign-in

The React app offers sign-up and sign-in. Users are stored in `app_users` in SQLite/PostgreSQL, passwords are hashed with scrypt, and signed bearer sessions expire after 12 hours. Tokens stay in browser session storage and are removed on sign-out. Set a stable, random `AUTH_SECRET_KEY` (at least 32 characters) in Render; for local SQLite development, a private ignored secret file is generated automatically. `AUTH_REQUIRED=true` is the default and is explicit in `render.yaml`.

This prototype does not yet provide email verification, password reset, role management, login rate limiting, or per-user data isolation; signed-in accounts currently access the same feedback workspace. `APP_API_TOKEN` remains an optional shared administrative bearer token. FastAPI's interactive documentation endpoints are public and should not be treated as protected data interfaces.

## CSV reports

The React Reports page calls `GET /api/reports/feedback.csv` with optional `start_date`, `end_date`, `product`, `sentiment`, and `language` filters. The export contains original/normalized/corrected text, language, sentiment and confidence, aspects, emotion data, complaint cues, and timestamps. It is UTF-8 with a BOM for spreadsheet compatibility and considers at most the latest 1,000 saved feedback rows.

## Deployment notes

Hosted deployment and secret configuration are not performed by these local changes. Configure `AUTH_SECRET_KEY` and `DATABASE_URL` in Render, then set `CORS_ORIGINS` to the exact Vercel origin. Keep secrets out of source control.
