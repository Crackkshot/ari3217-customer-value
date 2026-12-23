import pandas as pd
import pytest

from customer_value.data import clean_lines, pseudonym
from customer_value.validation import validate_lines


@pytest.fixture
def sample_lines():
    return pd.DataFrame({
        "invoice": ["fixture-a", "fixture-a"],
        "stock_code": ["product-x", "product-x"],
        "description": [
            "Example product",
            "Example product"
        ],
        "quantity": [2, 1],
        "ts": pd.to_datetime([
            "2020-01-01 10:00:00",
            "2020-01-01 10:00:00"
        ]),
        "price": [110.0, 50.0],
        "country": ["United Kingdom", "United Kingdom"],
        "dup_sheet": [False, False],
        "customer": ["alpha", "alpha"],
        "is_cancel": [False, False],
        "is_product": [True, True],
        "value": [220.0, 50.0]
    })


def test_duplicate_sheet_removal(sample_lines):
    sample_lines.loc[1, "dup_sheet"] = True

    cleaned = clean_lines(sample_lines)

    assert len(cleaned) == 1
    assert not cleaned.dup_sheet.any()


def test_pseudonym_is_deterministic():
    key = b"test-key"

    assert pseudonym(12345, key) == pseudonym(12345, key)


def test_different_customers_have_different_pseudonyms():
    key = b"test-key"

    assert pseudonym(12345, key) != pseudonym(12346, key)


def test_valid_data_passes(sample_lines):
    validate_lines(sample_lines)


def test_inconsistent_prices_preserve_revenue(sample_lines):
    validate_lines(sample_lines)

    assert sample_lines.value.sum() == 270.0


def test_incorrect_revenue_fails(sample_lines):
    sample_lines["value"] = (
        sample_lines.quantity * sample_lines.price.max()
    )

    with pytest.raises(
        ValueError,
        match="Incorrect line-level revenue"
    ):
        validate_lines(sample_lines)


def test_incorrect_cancellation_flag_fails(sample_lines):
    sample_lines.loc[0, "invoice"] = "Cfixture-a"

    with pytest.raises(
        ValueError,
        match="Incorrect cancellation flags"
    ):
        validate_lines(sample_lines)


def test_multiple_customers_fail(sample_lines):
    sample_lines.loc[1, "customer"] = "beta"

    with pytest.raises(
        ValueError,
        match="Invoice contains multiple customers"
    ):
        validate_lines(sample_lines)


def test_duplicate_rows_fail(sample_lines):
    sample_lines.loc[1, "dup_sheet"] = True

    with pytest.raises(
        ValueError,
        match="Duplicate sheet rows remain"
    ):
        validate_lines(sample_lines)


def test_missing_column_fails(sample_lines):
    sample_lines = sample_lines.drop(columns=["price"])

    with pytest.raises(
        ValueError,
        match="Missing columns"
    ):
        validate_lines(sample_lines)


def test_raw_customer_ids_fail(sample_lines):
    sample_lines["customer_no"] = [12345, 12345]

    with pytest.raises(
        ValueError,
        match="Raw customer identifiers retained"
    ):
        validate_lines(sample_lines)
