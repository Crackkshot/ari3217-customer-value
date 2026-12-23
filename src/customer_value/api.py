from importlib.metadata import version
import os
import time
import logging

from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
import psycopg

from fastapi import FastAPI, HTTPException, Response

from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST
)

from customer_value.inference import RecommendationPredictor
from customer_value.database import log_prediction, connect
from customer_value.metrics import (
    REQUESTS,
    LATENCY,
    RECENCY,
    ERRORS,
    ITEMS
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    artifact_dir = Path(
        os.environ.get("ARTIFACT_DIR", "artifacts")
    )

    app.state.predictor = RecommendationPredictor(
        artifact_dir
    )

    features = pd.read_parquet(
        artifact_dir / "batch_input.parquet",
        columns=["customer", "recency_days"]
    )

    app.state.recency = (
        features.set_index("customer")
        .recency_days.to_dict()
    )

    with connect() as conn:
        conn.execute("SELECT 1")

    yield


app = FastAPI(
    title="Customer Value Recommendation Service",
    version=version("customer-value"),
    lifespan=lifespan
)


@app.get("/health")
def health():
    try:
        with connect() as conn:
            conn.execute("SELECT 1")

    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )

    return {
        "status": "ok",
        "database": "connected",
        "model_version": app.state.predictor.version
    }


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/recommendations/{customer}")
def recommendations(customer: str):
    start = time.perf_counter()

    try:
        result = app.state.predictor.predict(customer)

        recency = float(
            app.state.recency[customer]
        )

        prediction_latency = (
            time.perf_counter() - start
        ) * 1000

        log_prediction(
            prediction_type="recommendation",
            customer=customer,
            model_version=result["model_version"],
            input_features={
                "recency_days": recency
            },
            prediction={
                "recommendations":
                    result["recommendations"]
            },
            latency_ms=prediction_latency
        )

        RECENCY.observe(recency)

        ITEMS.observe(
            len(result["recommendations"])
        )

        REQUESTS.labels(status="success").inc()

        return result

    except KeyError:
        REQUESTS.labels(status="not_found").inc()
        ERRORS.labels(reason="unknown_customer").inc()

        raise HTTPException(
            status_code=404,
            detail="Unknown customer"
        )

    except psycopg.Error:
        logger.exception("Prediction logging failed")

        REQUESTS.labels(status="error").inc()
        ERRORS.labels(reason="database").inc()

        raise HTTPException(
            status_code=503,
            detail="Prediction logging unavailable"
        )

    finally:
        LATENCY.observe(
            time.perf_counter() - start
        )
