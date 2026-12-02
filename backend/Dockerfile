# CoastWatch backend image (Phase 1).
# CPU-only inference (SegFormer MiT-B2 ONNX); no CUDA/cuDNN is required.
# Pin the Debian suite: the floating python:3.11-slim tag moved to trixie,
# where the libglib2.0-0 package name used below is not available.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System libraries: libpq for psycopg2, libgl/glib for OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-runtime.txt ./
RUN pip install --upgrade pip && pip install -r requirements-runtime.txt

COPY . .

RUN sed -i 's/\r$//' scripts/entrypoint.sh && chmod +x scripts/entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

ENTRYPOINT ["scripts/entrypoint.sh"]
