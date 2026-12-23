import hashlib
from pathlib import Path

import pandas as pd
import yaml

from customer_value.features import FEATURES


def load_manifest(path="config/holdout.yaml"):
    with Path(path).open() as f:
        return yaml.safe_load(f)


def holdout_fingerprint(holdout):
    return hashlib.sha256(
        holdout.sort_values("customer")
        .to_csv(index=False)
        .encode()
    ).hexdigest()


def validate_holdout(holdout, manifest=None):
    if manifest is None:
        manifest = load_manifest()

    expected = manifest["holdout"]

    required = {
        "customer", "cutoff", "y_buy", "y_rev",
        *FEATURES
    }

    missing = required - set(holdout.columns)

    if missing:
        raise ValueError(
            f"Missing holdout columns: {sorted(missing)}"
        )

    if len(holdout) != expected["rows"]:
        raise ValueError("Holdout row count changed")

    if holdout.customer.isna().any():
        raise ValueError("Missing holdout customer")

    if not holdout.customer.is_unique:
        raise ValueError("Duplicate holdout customers")

    if holdout.customer.nunique() != expected["unique_customers"]:
        raise ValueError("Holdout customer count changed")

    cutoff = pd.Timestamp(expected["cutoff"])

    if not (holdout.cutoff == cutoff).all():
        raise ValueError("Holdout cutoff changed")

    if len(FEATURES) != expected["feature_count"]:
        raise ValueError("Feature count changed")

    if not holdout.y_buy.isin([0, 1]).all():
        raise ValueError("Invalid classification targets")

    if int((holdout.y_buy == 1).sum()) != expected["positive_labels"]:
        raise ValueError("Positive label count changed")

    if int((holdout.y_buy == 0).sum()) != expected["negative_labels"]:
        raise ValueError("Negative label count changed")

    actual_hash = holdout_fingerprint(holdout)

    if actual_hash != expected["sha256"]:
        raise ValueError(
            "Holdout fingerprint mismatch: "
            f"expected {expected['sha256']}, "
            f"received {actual_hash}"
        )

    return actual_hash


def validate_protocol(config, manifest):
    training = config["training"]
    for key, field in [("test_cutoff", "cutoff"), ("horizon_months", "horizon_months")]:
        if training[key] != manifest["holdout"][field]:
            raise ValueError(f"Frozen holdout mismatch for {key}")
    mature = pd.Timestamp(training["validation_cutoff"]) + pd.DateOffset(months=training["horizon_months"])
    if mature > pd.Timestamp(training["test_cutoff"]):
        raise ValueError("Validation outcomes unavailable at test cutoff")
