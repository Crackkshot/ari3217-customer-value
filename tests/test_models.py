import numpy as np
import pandas as pd
import pytest

from customer_value.models import (
    split,
    model_parameters,
    score_models
)
from customer_value.features import FEATURES


def test_temporal_split():
    panel = pd.DataFrame({
        "cutoff": pd.to_datetime([
            "2011-03-01",
            "2011-06-01",
            "2011-09-01",
            "2011-12-01"
        ])
    })

    cutoff = pd.Timestamp("2011-09-01")

    train, test = split(cutoff, panel)

    assert len(train) == 2
    assert len(test) == 1

    assert (
        train.cutoff + pd.DateOffset(months=3)
        <= cutoff
    ).all()

    assert (test.cutoff == cutoff).all()


def test_unmatured_quarter_excluded():
    panel = pd.DataFrame({
        "cutoff": pd.to_datetime([
            "2011-06-01",
            "2011-07-01",
            "2011-09-01"
        ])
    })

    train, test = split("2011-09-01", panel)

    assert len(train) == 1
    assert len(test) == 1


def test_model_parameters():
    clf, reg = model_parameters()

    assert clf["random_state"] == 3217
    assert reg["random_state"] == 3217
    assert clf["n_estimators"] == 300
    assert reg["objective"] == "tweedie"
    assert reg["tweedie_variance_power"] == 1.3


def test_prediction_feature_order():
    class FakeClassifier:
        def predict_proba(self, X):
            assert list(X.columns) == FEATURES
            return np.tile([0.3, 0.7], (len(X), 1))

    class FakeRegressor:
        def predict(self, X):
            assert list(X.columns) == FEATURES
            return np.full(len(X), 150.0)

    data = pd.DataFrame({
        feature: [1, 2]
        for feature in reversed(FEATURES)
    })

    result = score_models(
        data,
        FakeClassifier(),
        FakeRegressor()
    )

    assert np.allclose(result.p_lgb, 0.7)
    assert np.allclose(result.rev_lgb, 150.0)

    assert "p_lgb" not in data.columns
    assert "rev_lgb" not in data.columns


def test_missing_feature_rejected():
    data = pd.DataFrame({
        feature: [1]
        for feature in FEATURES[1:]
    })

    class FakeClassifier:
        def predict_proba(self, X):
            return np.array([[0.3, 0.7]])

    with pytest.raises(KeyError):
        score_models(data, FakeClassifier(), None)
