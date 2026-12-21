FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/preflight-s4.txt constraints.txt pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r preflight-s4.txt -c constraints.txt && \
    pip install --no-cache-dir -c constraints.txt \
        numpy==2.2.6 \
        pandas==2.3.3 \
        scikit-learn==1.7.2 \
        scipy==1.16.0 \
        pyyaml==6.0.2 \
        joblib \
        "autogluon.tabular[lightgbm,catboost]==1.6.3" && \
    pip install --no-cache-dir --no-deps -e .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn asi_project.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
