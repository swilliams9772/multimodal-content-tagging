FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    ffmpeg libsm6 libxext6 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app

# --------------- builder stage ---------------
FROM base AS builder

COPY pyproject.toml .
RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install -e ".[dev]" --no-deps 2>/dev/null || true
RUN python3 -m pip install -e "." 2>/dev/null || \
    python3 -m pip install torch torchvision torchaudio transformers timm \
        fastapi uvicorn pyyaml pydantic numpy pandas scikit-learn \
        opencv-python-headless Pillow httpx rich tqdm

COPY . .

# --------------- training stage ---------------
FROM builder AS train

CMD ["python3", "scripts/train.py", "--config", "configs/model.yaml"]

# --------------- serving stage ---------------
FROM base AS serve

COPY --from=builder /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app /app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python3 -c "import httpx; r = httpx.get('http://localhost:8000/health'); r.raise_for_status()"

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
