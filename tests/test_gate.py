import pandas as pd
import pytest
from customer_value import gate


@pytest.mark.parametrize("p,code", [([0, 1], 0), ([1, 0], 1), ([0, 2], 2)])
def test_scores(tmp_path, monkeypatch, p, code):
    path = tmp_path / "eval"
    assert gate.gate(path) == 3
    pd.DataFrame(dict(y_buy=[0, 1], p_lgb=p, rev_lgb=p, forecast=p)).to_parquet(path)
    assert gate.gate(path) == 2
    monkeypatch.setattr(gate, "validate_holdout", lambda d: "fixture")
    assert gate.gate(path) == code
