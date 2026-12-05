# Algo-trading capstone: runs the pipeline (default: fast mode on mounted data/).
FROM python:3.11-slim

# libgomp1: OpenMP runtime needed by xgboost / scikit-learn wheels
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py config_v2.yaml main.py ./
COPY src ./src
COPY scripts ./scripts
COPY dashboard ./dashboard

RUN useradd --create-home --uid 1000 app && mkdir -p data reports logs && chown -R app:app /app
USER app

# data/ is expected as a volume (restore it with scripts/download_snapshot.py)
CMD ["python", "main.py", "--market", "all", "--mode", "fast"]
