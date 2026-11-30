import numpy as np
import pandas as pd
from scipy import sparse

from customer_value.recommendations import (
    rec_data,
    knn_scores,
    top_n,
    hit_rate
)


def test_previously_purchased_items_excluded():
    scores = np.array([[100.0, 5.0, 3.0, 1.0]])

    R = {
        "seen": np.array([[True, False, False, False]])
    }

    result = top_n(scores, R, n=2)

    assert set(result[0]) == {1, 2}
    assert 0 not in result[0]


def test_hit_rate():
    scores = np.array([
        [0.0, 10.0, 2.0],
        [0.0, 10.0, 2.0]
    ])

    R = {
        "users": pd.Index(["c001", "c002"]),
        "items": pd.Index(["A", "B", "C"]),
        "seen": np.array([
            [True, False, False],
            [True, False, False]
        ]),
        "new": {
            "c001": {"B"},
            "c002": {"C"}
        }
    }

    rate, count = hit_rate(scores, R, n=1)

    assert count == 2
    assert rate == 0.5


def test_knn_scores():
    X = sparse.csr_matrix(
        np.array([
            [1, 1, 0],
            [1, 1, 1],
            [0, 0, 1]
        ], dtype=np.float32)
    )

    scores = knn_scores(X, k=2)

    assert scores.shape == X.shape
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()


def test_future_purchases_do_not_change_interactions():
    cutoff = pd.Timestamp("2011-09-01")

    lines = pd.DataFrame({
        "customer": ["c001", "c001", "c001", "c001"],
        "stock_code": ["A", "B", "C", "POST"],
        "ts": pd.to_datetime([
            "2011-07-01",
            "2011-08-01",
            "2011-09-15",
            "2011-08-01"
        ]),
        "quantity": [1, 1, 1, 1],
        "price": [10.0, 10.0, 10.0, 10.0],
        "is_cancel": [False] * 4,
        "is_product": [True, True, True, False]
    })

    panel = pd.DataFrame({
        "customer": ["c001"],
        "cutoff": [cutoff]
    })

    full = rec_data(cutoff, lines, panel)

    historical = rec_data(
        cutoff,
        lines[lines.ts < cutoff],
        panel
    )

    assert full["items"].tolist() == ["A", "B"]

    np.testing.assert_array_equal(
        full["X"].toarray(),
        historical["X"].toarray()
    )

    assert full["new"]["c001"] == {"C"}
    assert "POST" not in full["items"]
