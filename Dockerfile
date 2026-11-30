FROM python:3.14.4-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV ARTIFACT_DIR=/app/artifacts

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-production.txt requirements.txt ./

RUN python -m pip install --no-cache-dir \
    -c requirements.txt -r requirements-production.txt

COPY pyproject.toml .
COPY src/ src/
COPY config/ config/

RUN python -m pip install --no-cache-dir --no-deps .

COPY artifacts/customer_value.joblib artifacts/
COPY artifacts/recommendations.joblib artifacts/
COPY artifacts/batch_input.parquet artifacts/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "customer_value.api:app", "--host", "0.0.0.0", "--port", "8000"]
