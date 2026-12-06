# Imagen del backend de Argo (CPU). Construir desde backend/:
#   docker build -t argo-backend .
#   docker run -p 8000:8000 -v argo-data:/app/data argo-backend
# Compatible con Hugging Face Spaces (usuario 1000, puerto en $PORT).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    PORT=8000

# ffmpeg: respaldo para decodificar m4a/webm/aac/opus
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch CPU (la rueda por defecto en Linux trae CUDA y pesa varios GB)
RUN pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-base.txt requirements.txt ./
RUN pip install -r requirements.txt

# El extractor XLS-R (~1,2 GB) queda dentro de la imagen: arranque sin descargas
RUN python -c "from transformers import Wav2Vec2FeatureExtractor as F, Wav2Vec2Model as M; \
n='facebook/wav2vec2-xls-r-300m'; F.from_pretrained(n); M.from_pretrained(n)"
ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY modelo ./modelo

RUN useradd -m -u 1000 argo && mkdir -p /app/data && chown argo:argo /app/data
USER argo
ENV ARGO_DATA_DIR=/app/data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
