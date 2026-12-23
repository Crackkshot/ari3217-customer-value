import argparse
import json
import logging
import random
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, mean_absolute_error

from customer_value.panel_checks import check
from customer_value.holdout import load_manifest, validate_holdout
from customer_value.config import load_config
from customer_value.data import load_clean_lines
from customer_value.features import customer_lines, make_panel, FEATURES
from customer_value.models import fit_models, split, score_models
from customer_value.recommendations import (
    rec_data,
    knn_scores,
    top_n,
    hit_rate
)

logger = logging.getLogger(__name__)


def get_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train(config_path, output_dir, manifest_path="config/holdout.yaml"):
    start = time.perf_counter()

    config = load_config(config_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    seed = config["training"]["seed"]

    random.seed(seed)
    np.random.seed(seed)

    version = get_version()

    logger.info("Starting training, version=%s", version)

    # Load and validate transactions
    lines = load_clean_lines(config)

    # Feature engineering
    start_features = time.perf_counter()

    panel = make_panel(customer_lines(lines), config)

    feature_time = time.perf_counter() - start_features

    validation_cutoff = pd.Timestamp(
        config["training"]["validation_cutoff"]
    )

    test_cutoff = pd.Timestamp(
        config["training"]["test_cutoff"]
    )

    manifest = load_manifest(manifest_path)
    for key, field in [("test_cutoff", "cutoff"), ("horizon_months", "horizon_months")]:
        if config["training"][key] != manifest["holdout"][field]:
            raise ValueError(f"Frozen holdout mismatch for {key}")
    train_te, test_te = split(test_cutoff, panel, config)
    fingerprint = validate_holdout(test_te, manifest)
    check(panel,train_te,test_te,config)
    logger.info("Validated before fitting %s", fingerprint)

    # Validation model
    train_va, test_va = split(
        validation_cutoff, panel, config
    )

    t = time.perf_counter()

    clf_va, reg_va = fit_models(train_va, config=config)

    validation_time = time.perf_counter() - t

    scored_va = score_models(test_va, clf_va, reg_va)

    relevel = float(
        scored_va.y_rev.sum() / scored_va.rev_lgb.sum()
    )

    # Final model

    t = time.perf_counter()

    clf, reg = fit_models(train_te, config=config)

    training_time = time.perf_counter() - t

    scored = score_models(test_te, clf, reg)

    scored["rev_lgb_relevelled"] = (
        scored.rev_lgb * relevel
    )

    auc = roc_auc_score(scored.y_buy, scored.p_lgb)

    mae = mean_absolute_error(
        scored.y_rev,
        scored.rev_lgb_relevelled
    )


    # Save customer-value models
    joblib.dump({
        "classifier": clf,
        "regressor": reg,
        "relevel": relevel,
        "features": FEATURES,
        "version": version,
        "cutoff": str(test_cutoff.date())
    }, output / "customer_value.joblib")

    # Save evaluation predictions
    scored.to_parquet(
        output / "holdout_predictions.parquet",
        index=False
    )

    # Save feature panel for batch scoring verification
    test_te[["customer"] + FEATURES].to_parquet(
        output / "batch_input.parquet",
        index=False
    )

    # Product recommendation model
    t = time.perf_counter()

    R = rec_data(
        test_cutoff, lines, panel, config=config
    )

    scores = knn_scores(
        R["X"],
        config["recommendation"]["knn_neighbours"]
    )

    n = config["recommendation"]["top_n"]

    recommendation_time = time.perf_counter() - t

    hr_pop, n_eval = hit_rate(
        np.broadcast_to(R["pop"], scores.shape),
        R, n
    )

    hr_knn, _ = hit_rate(scores, R, n)

    # Precompute top-N recommendations
    indices = top_n(scores, R, n)

    items = np.asarray(R["items"])
    recommendations = {}

    for i, customer in enumerate(R["users"]):
        valid = [
            int(j) for j in indices[i]
            if not R["seen"][i, j]
        ]

        valid.sort(
            key=lambda j: float(scores[i, j]),
            reverse=True
        )

        recommendations[str(customer)] = [
            {
                "stock_code": str(items[j]),
                "score": float(scores[i, j])
            }
            for j in valid
        ]

    joblib.dump({
        "recommendations": recommendations,
        "version": version,
        "cutoff": str(test_cutoff.date()),
        "top_n": n
    }, output / "recommendations.joblib")

    # Save evaluation and reproducibility metadata
    metrics = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "test_cutoff": str(test_cutoff.date()),
        "cleaned_rows": len(lines),
        "panel_rows": len(panel),
        "features": len(FEATURES),
        "validation_training_rows": len(train_va),
        "final_training_rows": len(train_te),
        "test_customers": len(test_te),
        "lightgbm_auc": float(auc),
        "revenue_mae": float(mae),
        "relevel_factor": relevel,
        "holdout_sha256": fingerprint,
        "popularity_hit_rate": float(hr_pop),
        "knn_hit_rate": float(hr_knn),
        "recommendation_customers_evaluated": int(n_eval),
        "feature_time_seconds": feature_time,
        "validation_time_seconds": validation_time,
        "training_time_seconds": training_time,
        "recommendation_time_seconds": recommendation_time,
        "total_time_seconds": time.perf_counter() - start
    }

    with (output / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Training completed successfully")

    print(json.dumps(metrics, indent=2))

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train customer-value and recommendation models"
    )

    parser.add_argument(
        "--config",
        default="config/default.yaml"
    )

    parser.add_argument(
        "--output",
        default="artifacts"
    )

    parser.add_argument("--manifest", default="config/holdout.yaml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    train(args.config, args.output, args.manifest)


if __name__ == "__main__":
    main()
