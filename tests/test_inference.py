import pytest
import joblib
import pandas as pd

from customer_value.features import FEATURES
from customer_value.inference import (
    CustomerValuePredictor,
    RecommendationPredictor
)


@pytest.fixture
def recommender(tmp_path):
    joblib.dump({
        "version": "test-version",
        "top_n": 10,
        "recommendations": {
            "c001": [
                {"stock_code": "A", "score": 5.0},
                {"stock_code": "B", "score": 3.0}
            ]
        }
    }, tmp_path / "recommendations.joblib")

    return RecommendationPredictor(tmp_path)


def test_known_customer(recommender):
    result = recommender.predict("c001")

    assert result["customer"] == "c001"
    assert result["model_version"] == "test-version"
    assert len(result["recommendations"]) == 2


def test_unknown_customer(recommender):
    with pytest.raises(KeyError):
        recommender.predict("invalid")


@pytest.fixture
def predictor(tmp_path):
    joblib.dump({
        "version": "test-version",
        "features": FEATURES
    }, tmp_path / "customer_value.joblib")

    return CustomerValuePredictor(tmp_path)


def test_missing_features(predictor):
    batch = pd.DataFrame({"customer": ["c001"]})

    with pytest.raises(ValueError, match="Missing features"):
        predictor.predict(batch)


def test_empty_batch(predictor):
    batch = pd.DataFrame(columns=["customer"] + FEATURES)

    with pytest.raises(ValueError, match="Empty prediction batch"):
        predictor.predict(batch)


def test_duplicate_customers(predictor):
    batch = pd.DataFrame({
        column: [0, 0] for column in FEATURES
    })

    batch["customer"] = ["c001", "c001"]

    with pytest.raises(ValueError, match="Duplicate customer"):
        predictor.predict(batch)
