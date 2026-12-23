import pandas as pd
import pytest

from customer_value.features import FEATURES
from customer_value.holdout import (
    holdout_fingerprint,
    validate_holdout,
)


@pytest.fixture
def frozen_holdout():
    df = pd.DataFrame({
        "customer": ["c001", "c002", "c003"],
        "cutoff": pd.to_datetime(["2011-09-01"] * 3),
        "y_buy": [1, 0, 1],
        "y_rev": [100.0, 0.0, 200.0],
    })

    for feature in FEATURES:
        if feature == "country":
            df[feature] = "United Kingdom"
        elif feature == "season":
            df[feature] = "Sep–Nov"
        else:
            df[feature] = 10.0

    manifest = {
        "holdout": {
            "cutoff": "2011-09-01",
            "rows": 3,
            "unique_customers": 3,
            "feature_count": len(FEATURES),
            "positive_labels": 2,
            "negative_labels": 1,
            "sha256": holdout_fingerprint(df),
        }
    }

    return df, manifest


def test_valid_holdout(frozen_holdout):
    df, manifest = frozen_holdout

    assert validate_holdout(df, manifest) == (
        manifest["holdout"]["sha256"]
    )


def test_row_order_does_not_change_fingerprint(frozen_holdout):
    df, manifest = frozen_holdout

    shuffled = df.sample(frac=1, random_state=3217)

    assert validate_holdout(shuffled, manifest) == (
        manifest["holdout"]["sha256"]
    )


def test_changed_feature_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[0, "rev_365"] += 1.0

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_holdout(df, manifest)


def test_missing_feature_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df = df.drop(columns=["recency_days"])

    with pytest.raises(ValueError, match="Missing holdout columns"):
        validate_holdout(df, manifest)


def test_removed_customer_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df = df.iloc[:-1]

    with pytest.raises(ValueError, match="row count changed"):
        validate_holdout(df, manifest)


def test_duplicate_customer_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[1, "customer"] = df.loc[0, "customer"]

    with pytest.raises(ValueError, match="Duplicate holdout"):
        validate_holdout(df, manifest)


def test_changed_cutoff_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[0, "cutoff"] = pd.Timestamp("2011-06-01")

    with pytest.raises(ValueError, match="cutoff changed"):
        validate_holdout(df, manifest)


def test_invalid_target_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[0, "y_buy"] = 2

    with pytest.raises(ValueError, match="Invalid classification"):
        validate_holdout(df, manifest)


def test_changed_class_distribution_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[0, "y_buy"] = 0

    with pytest.raises(ValueError, match="Positive label count"):
        validate_holdout(df, manifest)


def test_changed_revenue_target_rejected(frozen_holdout):
    df, manifest = frozen_holdout

    df.loc[0, "y_rev"] += 1.0

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_holdout(df, manifest)


def test_permutations_and_mutations(frozen_holdout):
    from hypothesis import given, strategies as st
    d, manifest = frozen_holdout

    @given(st.permutations([0,1,2]),st.integers(1,100000))
    def property_check(order,delta):
        sample = d.iloc[list(order)].copy()
        validate_holdout(sample,manifest)
        sample.loc[order[0],"rev_365"] += delta
        with pytest.raises(ValueError,match="fingerprint"):
            validate_holdout(sample,manifest)
    property_check()


@pytest.mark.parametrize("key,value", [
    ("test_cutoff","2011-06-01"),("horizon_months",2),("validation_cutoff","2011-08-01")
])
def test_protocol_mismatch(key,value):
    from customer_value.config import load_config
    from customer_value.holdout import load_manifest,validate_protocol
    config=load_config()
    config["training"][key]=value
    with pytest.raises(ValueError):
        validate_protocol(config,load_manifest())


def test_rejection_precedes_fit(monkeypatch,tmp_path,frozen_holdout):
    from customer_value import train
    frame,manifest=frozen_holdout
    manifest["holdout"]["horizon_months"]=3
    manifest["holdout"]["sha256"]="0"*64
    monkeypatch.setattr(train,"load_manifest",lambda path:manifest)
    monkeypatch.setattr(train,"load_clean_lines",lambda config:frame)
    monkeypatch.setattr(train,"customer_lines",lambda d:d)
    monkeypatch.setattr(train,"make_panel",lambda d,config:d)
    monkeypatch.setattr(train,"fit_models",lambda *a,**kw:pytest.fail("Unexpected model fit"))
    with pytest.raises(ValueError,match="fingerprint mismatch"):
        train.train("config/default.yaml",tmp_path)
