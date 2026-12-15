# ---- Stage 1: build the React dashboard --------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: slim API image (no ML libraries needed to serve results) --------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app

COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt

COPY server.py ./
COPY src/__init__.py src/config.py src/backtest.py ./src/
COPY src/analysis/__init__.py src/analysis/metrics.py ./src/analysis/
COPY frontend/server.py ./frontend/
COPY frontend/public/data/model_outputs.json ./frontend/public/data/
COPY data/clean/full_dataset.parquet ./data/clean/
COPY --from=frontend /app/frontend/dist ./frontend/dist

RUN useradd --create-home finora && chown -R finora /app
USER finora
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health')"
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
