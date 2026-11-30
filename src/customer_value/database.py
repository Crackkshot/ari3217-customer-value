import os

import psycopg
from psycopg.types.json import Jsonb


INSERT_SQL = """
INSERT INTO prediction_logs (
    prediction_type,
    customer,
    model_version,
    input_features,
    prediction,
    latency_ms
)
VALUES (%s, %s, %s, %s, %s, %s)
"""


def connect():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        connect_timeout=5
    )


def log_prediction(
    prediction_type,
    customer,
    model_version,
    input_features,
    prediction,
    latency_ms=None
):
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                INSERT_SQL,
                (
                    prediction_type,
                    customer,
                    model_version,
                    Jsonb(input_features),
                    Jsonb(prediction),
                    latency_ms
                )
            )


def log_batch_predictions(records):
    rows = [
        (
            record["prediction_type"],
            record["customer"],
            record["model_version"],
            Jsonb(record["input_features"]),
            Jsonb(record["prediction"]),
            record.get("latency_ms")
        )
        for record in records
    ]

    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, rows)

    return len(rows)
