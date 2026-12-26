FROM node:24-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web .
RUN npm run build

FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false
COPY scripts/download_models.py ./scripts/
# Weights are baked in at build time so inference needs no network at run time.
RUN python scripts/download_models.py
# The fine-tuned phone model cannot be downloaded. The pattern makes it optional: without it the app still runs.
COPY requirements.txt Models/phone_ft.onn[x] ./Models/
COPY scripts ./scripts
COPY app ./app
COPY --from=web /web/out ./web/out
COPY config ./config
COPY eval ./eval
