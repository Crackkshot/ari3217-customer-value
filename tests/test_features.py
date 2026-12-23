import pandas as pd
import pytest

from customer_value.features import (
    customer_lines,
    customer_table,
    FEATURES
)
from customer_value.config import load_config


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "customer": ["c001", "c001", "c001", None, "c001"],
        "invoice": ["1", "2", "3", "4", "5"],
        "stock_code": ["A", "B", "A", "A", "POST"],
        "ts": pd.to_datetime([
            "2011-07-01",
            "2011-08-01",
            "2011-09-15",
            "2011-08-01",
            "2011-08-01"
        ]),
        "quantity": [2, 1, 3, 1, 1],
        "price": [50.0, 50.0, 100.0, 50.0, 10.0],
        "value": [100.0, 50.0, 300.0, 50.0, 10.0],
        "is_cancel": [False] * 5,
        "is_product": [True, True, True, True, False],
        "country": ["United Kingdom"] * 5
    })


def test_missing_customers_excluded(transactions):
    result = customer_lines(transactions)

    assert result.customer.notna().all()
    assert "4" not in result.invoice.values


def test_non_products_excluded(transactions):
    result = customer_lines(transactions)

    assert "POST" not in result.stock_code.values


def test_future_transactions_do_not_change_features(transactions):
    cutoff = pd.Timestamp("2011-09-01")
    config = load_config()

    full = customer_lines(transactions)
    historical = full[full.ts < cutoff]

    with_future = customer_table(cutoff, full, config)
    without_future = customer_table(cutoff, historical, config)

    pd.testing.assert_frame_equal(
        with_future[FEATURES],
        without_future[FEATURES]
    )


def test_future_targets(transactions):
    cutoff = pd.Timestamp("2011-09-01")

    result = customer_table(
        cutoff,
        customer_lines(transactions),
        load_config()
    )

    assert result.loc["c001", "y_buy"] == 1
    assert result.loc["c001", "y_rev"] == 300.0
    assert result.loc["c001", "rev_all"] == 150.0


def test_future_invariance(transactions):
    from hypothesis import given, settings, strategies as st
    cutoff = pd.Timestamp("2011-09-01")
    src = customer_lines(transactions)
    expected = customer_table(cutoff,src)[FEATURES]

    @settings(max_examples=20,deadline=None)
    @given(st.integers(0,120),st.integers(1,100000))
    def property_check(days,amount):
        changed = src.copy()
        changed.loc[2,"ts"] = cutoff + pd.Timedelta(days=days)
        changed.loc[2,"value"] = amount
        pd.testing.assert_frame_equal(customer_table(cutoff,changed)[FEATURES],expected)
    property_check()
