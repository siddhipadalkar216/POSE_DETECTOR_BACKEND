# Pose Coach API — Backend (Flask)

The backend manages accounts, exercise metadata, profiles, workout history, and speech synthesis. Real-time pose detection and coaching run in the browser using MediaPipe Tasks; video frames are not sent to the backend. This keeps the API deployment small enough for Vercel Functions.

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:APP_ENV = 'development'
$env:DATABASE_URL = 'sqlite:///dev.db'
python -m app
```

The lightweight production dependencies are in `requirements.txt`. The old server-side analyzer is kept for local experiments only; install `requirements-pose-analyzer.txt` if you specifically need that module. It is not part of the deployed API.

## Environment variables

- `APP_ENV=production` enables production checks.
- `FLASK_SECRET_KEY` must be a random secret of at least 32 characters in production.
- `DATABASE_URL` must point to PostgreSQL in production. For Neon, copy the pooled connection string from **Neon Console → Connect** and keep `sslmode=require` (and any other supplied query parameters). Use the `-pooler` hostname for Vercel/serverless traffic. Production startup rejects missing URLs and SQLite; local development still defaults to `sqlite:///dev.db`.
- `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, and `DB_POOL_RECYCLE_SECONDS` optionally tune the small SQLAlchemy pool; defaults are `2`, `0`, and `300`.
- `CORS_ORIGINS` is a comma-separated list of exact frontend origins, without trailing slashes.
- `SARVAM_API_KEY` is optional and enables generated speech; keep it on the backend host only.
- `SARVAM_TTS_MODEL` defaults to `bulbul:v4-flash`.
- `SMTP_HOST` defaults to `smtp.gmail.com`; `SMTP_PORT` defaults to `587`.
- `SMTP_USERNAME` is the Gmail address used to send codes. Set `SMTP_PASSWORD` or `GMAIL_APP_PASSWORD` to a Google App Password (not a Google API key). `MAIL_FROM` is optional and defaults to the sender address.
- `TTS_API_URL`, `TTS_HEALTH_URL`, `TTS_API_KEY`, and `TTS_MODEL` are optional for a self-hosted compatible speech service.

## API

- `GET /api/v1/health`
- `GET /api/v1/tts/status`
- `POST /api/v1/tts/speech`
- `POST /api/v1/auth/register`
- `POST /api/v1/auth/register/verify-otp`
- `POST /api/v1/auth/login`
- `POST /api/v1/auth/password/forgot`
- `POST /api/v1/auth/password/reset`
- `GET` and `PUT /api/v1/profile`
- `GET /api/v1/exercises`
- `POST /api/v1/logs`
- `GET /api/v1/logs`
- `DELETE /api/v1/logs` (soft-hide all of the signed-in user's workouts)
- `POST /api/v1/logs/restore` (restore previously hidden workouts)

`POST /api/v1/pose/analyze` now returns `410 Gone` for older clients. Current clients analyze camera frames locally and send only workout summaries to the API.

## Deploying the API to Vercel

Set the Vercel project root to the directory containing `app.py` and `requirements.txt` (`server/` in this repository). Keep the Flask preset and let Vercel install `requirements.txt`. Configure `APP_ENV=production`, `FLASK_SECRET_KEY`, the pooled Neon `DATABASE_URL`, and `CORS_ORIGINS` in the Vercel project environment. Vercel's Flask entry point is the module-level `app` in `app.py`.

For the Render website + Vercel API setup, see [`../DEPLOYMENT.md`](../DEPLOYMENT.md).
