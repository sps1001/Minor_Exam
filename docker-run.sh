#!/bin/bash

# ─────────────────────────────────────────
# Docker Build & Run Script — Minor Exam
# ─────────────────────────────────────────

IMAGE_NAME="minor-exam"

echo "🔨 Building Docker image: $IMAGE_NAME"
docker build -t $IMAGE_NAME .

echo ""
echo "▶️  Running container (default: evaluate.py)"
docker run --rm $IMAGE_NAME

# ── Uncomment below to run train.py instead ──
# docker run --rm $IMAGE_NAME python train.py

# ── Uncomment below to mount local volume (save outputs) ──
# docker run --rm -v $(pwd):/app $IMAGE_NAME
