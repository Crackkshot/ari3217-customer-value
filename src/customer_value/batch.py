import argparse
import logging
import time

from pathlib import Path

import pandas as pd

from customer_value.inference import CustomerValuePredictor

logger = logging.getLogger(__name__)


def run_batch(input_path, output_path, artifact_dir):
    start = time.perf_counter()

    predictor = CustomerValuePredictor(artifact_dir)

    batch = pd.read_parquet(input_path)

    inference_start = time.perf_counter()

    scored = predictor.predict(batch)

    inference_time = time.perf_counter() - inference_start

    columns = [
        "customer",
        "p_lgb",
        "rev_lgb",
        "rev_lgb_relevelled",
        "model_version"
    ]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    scored[columns].to_parquet(output, index=False)

    total_time = time.perf_counter() - start

    logger.info("Model version: %s", predictor.version)
    logger.info("Customers scored: %s", len(scored))
    logger.info("Inference time: %.6fs", inference_time)
    logger.info("Total batch time: %.6fs", total_time)
    logger.info(
        "End-to-end throughput: %.2f customers/s",
        len(scored) / total_time
    )
    logger.info("Predictions saved to %s", output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="artifacts/batch_input.parquet"
    )

    parser.add_argument(
        "--output",
        default="artifacts/batch_predictions.parquet"
    )

    parser.add_argument(
        "--artifacts",
        default="artifacts"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    run_batch(args.input, args.output, args.artifacts)


if __name__ == "__main__":
    main()
