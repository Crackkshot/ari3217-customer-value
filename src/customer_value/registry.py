"""Local trusted registry demonstration, isolated from the recommendation API."""

import hashlib
import json
from datetime import datetime, timezone
from urllib.request import urlopen

import mlflow
import numpy as np
import pandas as pd

from customer_value.features import FEATURES
from customer_value.gate import gate, FLOOR
from customer_value.holdout import load_manifest
from customer_value.study import OUT, git
from customer_value.tracking import URI

NAME = "ARI3217-CustomerValue"


def eligible(client, run_id):
    run = client.get_run(run_id)
    p = run.data.params
    if not (
        run.info.status == "FINISHED"
        and run.data.tags.get("candidate") == "True"
        and run.data.tags.get("gate") == "0"
        and p["clean"] == "True"
        and p["holdout"] == load_manifest()["holdout"]["sha256"]
        and run.data.metrics["auc"] >= FLOOR
        and git("rev-parse", "--verify", p["commit"] + "^{commit}") == p["commit"]
    ):
        raise ValueError("Ineligible model")
    return run.info.run_name


def register(client, run_id):
    name = eligible(client, run_id)
    if gate(OUT / name / "scores.parquet") != 0:
        raise ValueError("Recheck failed")
    for v in client.search_model_versions(f"name='{NAME}'"):
        if v.run_id == run_id:
            return v.version
    return mlflow.register_model(f"runs:/{run_id}/model", NAME).version


def batch(client, alias, batch_input):
    version = client.get_model_version_by_alias(NAME, alias)
    eligible(client, version.run_id)
    model = mlflow.pyfunc.load_model(f"models:/{NAME}/{version.version}")
    if batch_input.empty or batch_input.customer.isna().any() or not batch_input.customer.is_unique:
        raise ValueError("Invalid batch")
    predictions = model.predict(batch_input[FEATURES])
    if (
        len(predictions) != len(batch_input)
        or not np.isfinite(predictions).all().all()
        or not predictions.probability.between(0, 1).all()
        or predictions.revenue.min() < 0
    ):
        raise ValueError("Model not ready")
    predictions["customer"] = batch_input.customer.to_numpy()
    predictions["version"] = version.version
    predictions["run"] = version.run_id
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    predictions.to_parquet(OUT / f"audit-{timestamp}.parquet", index=False)
    print(
        timestamp,
        alias,
        "ready",
        version.version,
        version.run_id,
        len(predictions),
        hashlib.sha256(predictions[["probability", "revenue"]].to_numpy().tobytes()).hexdigest(),
        flush=True,
    )
    return predictions


def demonstrate():
    mlflow.set_tracking_uri(URI)
    client = mlflow.MlflowClient()
    with urlopen(URI + "/health", timeout=5) as response:
        print("tracking health", response.status)
    runs = json.loads((OUT / "runs.json").read_text())
    versions = [register(client, runs[name]["run"]) for name in ("full", "year")]
    first, second = versions
    if first == second:
        raise RuntimeError("Two versions required")
    current = client.get_registered_model(NAME).aliases
    if current.get("champion", first) != first or current.get("challenger", second) != second:
        raise RuntimeError("Unexpected aliases, review manually")

    def move(alias, v):
        eligible(client, client.get_model_version(NAME, v).run_id)
        client.set_registered_model_alias(NAME, alias, v)

    def verify(alias, name, v):
        d = pd.read_parquet(OUT / name / "scores.parquet")
        actual = batch(client, alias, d[["customer"] + FEATURES])
        if not actual.version.eq(v).all():
            raise ValueError("Resolution failed")
        np.testing.assert_array_equal(actual[["probability", "revenue"]].values, d[["p_lgb", "forecast"]].values)
        return actual

    move("challenger", second)
    verify("challenger", "year", second)
    move("champion", first)
    original = verify("champion", "full", first)
    try:
        move("champion", second)
        promoted = verify("champion", "year", second)
        if promoted.probability.equals(original.probability):
            raise RuntimeError("Identical predictions")
    finally:
        move("champion", first)
    restored = verify("champion", "full", first)
    pd.testing.assert_frame_equal(original, restored)
    print("Exact restoration", client.get_registered_model(NAME).aliases)


if __name__ == "__main__":
    demonstrate()
