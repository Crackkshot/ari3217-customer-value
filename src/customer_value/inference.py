from pathlib import Path

import joblib
import pandas as pd

from customer_value.models import score_models
from customer_value.features import FEATURES


class CustomerValuePredictor:

    def __init__(self, artifact_dir="artifacts"):
        path = Path(artifact_dir) / "customer_value.joblib"

        self.bundle = joblib.load(path)
        self.version = self.bundle["version"]

        if self.bundle["features"] != FEATURES:
            raise ValueError("Model feature schema mismatch")

    def predict(self, batch):
        required = ["customer"] + FEATURES

        missing = [
            column for column in required
            if column not in batch.columns
        ]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        if batch.empty:
            raise ValueError("Empty prediction batch")

        if batch.customer.isna().any():
            raise ValueError("Missing customer identifiers")

        if not batch.customer.is_unique:
            raise ValueError("Duplicate customer identifiers")

        scored = score_models(
            batch,
            self.bundle["classifier"],
            self.bundle["regressor"]
        )

        scored["rev_lgb_relevelled"] = (
            scored.rev_lgb * self.bundle["relevel"]
        )

        scored["model_version"] = self.version

        return scored


class RecommendationPredictor:

    def __init__(self, artifact_dir="artifacts"):
        path = Path(artifact_dir) / "recommendations.joblib"

        self.bundle = joblib.load(path)
        self.version = self.bundle["version"]
        self.recommendations = self.bundle["recommendations"]
        self.top_n = self.bundle["top_n"]

    def predict(self, customer):
        if customer not in self.recommendations:
            raise KeyError(f"Unknown customer: {customer}")

        return {
            "customer": customer,
            "model_version": self.version,
            "recommendations": self.recommendations[customer]
        }
