import numpy as np
import pandas as pd
import pandera.pandas as pa
from customer_value.features import FEATURES, SEASON


def check(panel, train, test, config):
    t = config["training"]
    cutoff = pd.Timestamp(t["test_cutoff"])
    horizon = pd.DateOffset(months=t["horizon_months"])
    nullable = {"gap_mean_days", "rev_same_q_last_year", "aov_365", "return_share_365"}
    numeric = set(FEATURES) - {"season", "country"}
    columns = {
        k: pa.Column(
            checks=pa.Check(lambda x: pd.api.types.is_numeric_dtype(x) and np.isfinite(x).all()), nullable=k in nullable
        )
        for k in numeric
    }
    columns.update(
        customer=pa.Column(str),
        country=pa.Column("category"),
        season=pa.Column("category"),
        cutoff=pa.Column("datetime64[us]"),
        y_buy=pa.Column(int, pa.Check.isin([0, 1])),
        y_rev=pa.Column(float, [pa.Check.ge(0), pa.Check(lambda x: np.isfinite(x).all())]),
    )
    try:
        pa.DataFrameSchema(columns, unique=["customer", "cutoff"]).validate(panel)
    except pa.errors.SchemaError as error:
        raise ValueError(f"Panel schema failure {error.reason_code}") from None
    expected = pd.date_range(t["first_cutoff"], cutoff, freq="3MS")
    if (
        set(panel.cutoff) != set(expected)
        or not test.cutoff.eq(cutoff).all()
        or test.empty
        or train.empty
        or (train.cutoff + horizon > cutoff).any()
        or cutoff + horizon > pd.Timestamp(config["data"]["window_end"])
        or len(train.merge(test, on=["customer", "cutoff"]))
        or not panel.season.astype(str).eq(panel.cutoff.dt.month.map(SEASON)).all()
        or (panel.recency_days < 0).any()
    ):
        raise ValueError("Invalid quarterly split")
    if (
        not panel.gap_mean_days.isna().eq(panel.orders_all == 1).all()
        or not panel.rev_same_q_last_year.isna()
        .eq(panel.cutoff < pd.Timestamp(config["data"]["window_start"]) + pd.DateOffset(years=1))
        .all()
        or panel.loc[panel.orders_365 > 0, ["aov_365", "return_share_365"]].isna().any().any()
    ):
        raise ValueError("Unexpected missing history")
