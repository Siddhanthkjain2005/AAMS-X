FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA wheels include their runtime dependencies. Vertex provides the NVIDIA driver.
RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

WORKDIR /app
COPY . /app
RUN python -m pip install ".[tsrd]"

CMD ["python", "-m", "research.tsrd.train_eval", "--help"]
