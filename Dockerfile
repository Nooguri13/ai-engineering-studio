# Single-container image for Hugging Face Spaces (Docker SDK): FastAPI serves the API and the built React app on 7860.
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN python -m playwright install --with-deps --only-shell chromium && rm -rf /var/lib/apt/lists/*
ENV DATA_DIR=/app/data HF_HOME=/app/data/hf STATIC_DIR=/app/static PORT=7860 PYTHONUNBUFFERED=1
RUN mkdir -p /app/data && chown user /app/data
USER user
COPY --chown=user scripts/preload_models.py /tmp/preload_models.py
RUN python /tmp/preload_models.py
COPY --chown=user backend/app ./app
COPY --chown=user backend/sample_data ./sample_data
COPY --chown=user extension /extension
COPY --chown=user --from=web /web/dist ./static
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
