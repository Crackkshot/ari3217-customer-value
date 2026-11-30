import logging

import numpy as np

logger = logging.getLogger(__name__)


def validate_lines(lines):
    required = {
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "ts",
        "price",
        "country",
        "dup_sheet",
        "customer",
        "is_cancel",
        "is_product",
        "value"
    }

    missing = required - set(lines.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if lines.empty:
        raise ValueError("Dataset is empty")

    if "customer_no" in lines.columns:
        raise ValueError("Raw customer identifiers retained")

    if lines.dup_sheet.any():
        raise ValueError("Duplicate sheet rows remain")

    expected_cancel = (
        lines.invoice.astype(str)
        .str.upper()
        .str.startswith("C")
    )

    if not (lines.is_cancel == expected_cancel).all():
        raise ValueError("Incorrect cancellation flags")

    expected_value = lines.quantity * lines.price

    if not np.allclose(
        lines.value,
        expected_value,
        rtol=0,
        atol=1e-8
    ):
        raise ValueError("Incorrect line-level revenue")

    customer_counts = (
        lines.groupby("invoice")["customer"].nunique()
    )

    if (customer_counts > 1).any():
        raise ValueError("Invoice contains multiple customers")

    country_counts = (
        lines.groupby("invoice")["country"].nunique()
    )

    if (country_counts > 1).any():
        raise ValueError("Invoice contains multiple countries")

    logger.info(
        "Data validation passed for %s rows",
        len(lines)
    )
