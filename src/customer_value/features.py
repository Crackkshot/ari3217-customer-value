"""Quarterly input and outcome construction. Column insertion order is part of the CSV contract."""

import pandas as pd
from .config import load_config

SEASON = dict(zip([12, 3, 6, 9], ["Dec–Feb", "Mar–May", "Jun–Aug", "Sep–Nov"]))
MARKETS = {"France", "United Kingdom", "Germany", "Netherlands", "EIRE"}
FEATURES = (
    "recency_days tenure_days gap_mean_days orders_90 orders_365 orders_all rev_90 rev_365 rev_all "
    "aov_365 items_365 return_share_365 rev_prev_q rev_q_before rev_same_q_last_year run_rate_q country season"
).split()


def customer_lines(src, products_only=True):
    valid = src.customer.notna() & src.price.gt(0) & (src.quantity.gt(0) | src.is_cancel)
    if products_only:
        valid &= src.is_product
    rows = src.loc[valid, "customer invoice ts stock_code value is_cancel country".split()].astype({"customer": str})
    return rows.assign(day=rows.ts.dt.normalize())


def customer_table(T, src, config=None):
    config = config or load_config()
    settings = config["training"]
    origin = pd.Timestamp(config["data"]["window_start"])
    span = pd.DateOffset(months=settings["horizon_months"])
    past = src.loc[src.ts.lt(T)]
    sales = past.loc[~past.is_cancel]
    invoices = sales.groupby(["customer", "invoice"], as_index=False).ts.min()
    active = invoices.ts.ge(T - pd.DateOffset(months=settings["active_months"]))
    times = invoices.groupby("customer").ts.agg(["min", "max", "size"])
    times = times.loc[times.index.isin(invoices.customer[active])]
    accounts = times.index
    result = pd.DataFrame(index=accounts)
    result["recency_days"] = (T - times["max"]).dt.days
    result["tenure_days"] = (T - times["min"]).dt.days
    result["gap_mean_days"] = (times["max"] - times["min"]).dt.days.div(times["size"].sub(1).replace(0, float("nan")))

    def totals(rows):
        return rows.groupby("customer")["value"].sum().reindex(accounts, fill_value=0.0)

    def net(start, end):
        return totals(past.loc[past.ts.between(start, end, inclusive="left")])

    for days in [90, 365]:
        start = T - pd.Timedelta(days, "D")
        counts = invoices.loc[invoices.ts.ge(start)].groupby("customer").size()
        result[f"orders_{days}"] = counts.reindex(accounts).fillna(0)
        result[f"rev_{days}"] = net(start, T)
    result["orders_all"] = times["size"]
    result["rev_all"] = net(origin, T)
    year = sales.loc[sales.ts.ge(start)]
    gross = totals(year).replace(0, float("nan"))
    result["aov_365"] = gross.div(result.orders_365)
    result["items_365"] = year.groupby("customer").stock_code.nunique().reindex(accounts).fillna(0)
    refunds = totals(past.loc[past.is_cancel & past.ts.ge(start)])
    result["return_share_365"] = (-refunds).div(gross).clip(lower=0, upper=1)
    quarter = pd.DateOffset(months=3)
    result["rev_prev_q"] = net(T - quarter, T)
    result["rev_q_before"] = net(T - 2 * quarter, T - quarter)
    anniversary = T - pd.DateOffset(years=1)
    result["rev_same_q_last_year"] = net(anniversary, anniversary + span) if anniversary >= origin else float("nan")
    result["run_rate_q"] = result.rev_365.clip(lower=0).mul(91).div(result.tenure_days.clip(91, 365))
    country = sales.sort_values("ts").groupby("customer")["country"].last().astype(str)
    result["country"] = country.where(country.isin(MARKETS), "Other")
    result["season"] = SEASON[T.month]
    outcome = src.loc[src.ts.between(T, T + span, inclusive="left")]
    result["y_buy"] = accounts.isin(outcome.customer[~outcome.is_cancel]).astype("int64")
    result["y_rev"] = totals(outcome).clip(lower=0)
    return result.assign(cutoff=T)


def make_panel(src, config=None):
    config = config or load_config()
    t = config["training"]
    dates = pd.date_range(t["first_cutoff"], t["last_cutoff"], freq="3MS")
    data = pd.concat(customer_table(dt, src, config) for dt in dates).reset_index()
    return data.astype({"country": "category", "season": pd.CategoricalDtype(list(SEASON.values()))})
