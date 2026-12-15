# Deploying the Finora dashboard

The dashboard is a React app plus a small FastAPI service. The API serves the
pre-computed results (`frontend/public/data/model_outputs.json`) and runs the
rule-based what-if simulator. It does not need PyTorch or the trained models,
so the production image installs only `requirements-server.txt`.

## Local development

```bash
# API (terminal 1)
pip install -r requirements-server.txt
python -m uvicorn server:app --app-dir frontend --host 127.0.0.1 --port 8000 --reload

# Frontend with hot reload (terminal 2): proxies /api to :8000
cd frontend && npm ci && npm run dev        # http://localhost:5173
```

`launch_dev.bat` starts both on Windows.

## Single service with Docker

```bash
docker compose up --build                    # http://localhost:8000
```

The multi-stage `Dockerfile` builds the React app, then copies only the API
code, the results JSON and the price data into a `python:3.12-slim` image that
runs as a non-root user and exposes `GET /api/health` for health checks.

### Render

`render.yaml` deploys the same image (free plan, health check on
`/api/health`). Set `FINORA_CORS_ORIGINS` to your frontend's origin if the
frontend is hosted elsewhere.

## Decoupled hosting (e.g. Vercel + Render)

1. Deploy the API image as above.
2. Deploy `frontend/` as a static Vite site with the build variable
   `VITE_API_URL=https://<your-api-host>`.
3. Set `FINORA_CORS_ORIGINS=https://<your-frontend-host>` on the API.

If the API is asleep or unreachable, the dashboard still loads the bundled
static results; only the simulator needs the API, and it says so instead of
showing invented numbers.

## Environment variables

| Variable | Default | Where | Purpose |
|---|---|---|---|
| `PORT` | `8000` | API | Port to bind |
| `HOST` | `127.0.0.1` | API (`python frontend/server.py`) | Bind address for direct runs |
| `FINORA_CORS_ORIGINS` | `*` | API | Comma-separated allowed origins (credentials are never allowed) |
| `VITE_API_URL` | empty (same origin) | Frontend build | Base URL of a separately hosted API |

## Updating the results

Results are regenerated, never edited by hand:

```bash
python scripts/reproduce.py      # rebuilds graphs, embeddings, PPO runs, report and dashboard JSON
```

Commit `results/` and `frontend/public/data/model_outputs.json`, then redeploy.
