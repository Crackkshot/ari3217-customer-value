"""Binary customer-by-product interactions and cosine neighbours."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .config import load_config


def rec_data(T, lines, panel, products_only=True, config=None):
    settings = (config or load_config())["training"]
    now = pd.Timestamp(T)
    accounts = pd.Index(sorted(panel.customer[panel.cutoff.eq(now)]))
    buy = lines.price.gt(0) & lines.quantity.gt(0) & ~lines.is_cancel
    if products_only:
        buy &= lines.is_product
    transactions = lines.loc[buy & lines.customer.notna(), ["ts", "customer", "stock_code"]].astype(
        {"customer": str, "stock_code": str}
    )
    transactions = transactions.loc[transactions.customer.isin(accounts)]
    history = transactions.loc[transactions.ts.lt(now)]
    recent = history.loc[history.ts.ge(now - pd.DateOffset(months=settings["active_months"]))]
    catalog = pd.Index(sorted(recent.stock_code.unique()))
    shape = len(accounts), len(catalog)

    def matrix(rows):
        distinct = rows.loc[rows.stock_code.isin(catalog)].drop_duplicates(["customer", "stock_code"])
        indices = accounts.get_indexer(distinct.customer), catalog.get_indexer(distinct.stock_code)
        return csr_matrix((np.ones(len(distinct), dtype="float32"), indices), shape=shape)

    limit = now + pd.DateOffset(months=settings["horizon_months"])
    future = transactions.loc[transactions.ts.between(now, limit, inclusive="left")]
    old = history.groupby("customer").stock_code.agg(set).to_dict()
    novel = {}
    for customer, items in future.groupby("customer").stock_code:
        additions = set(items).difference(old.get(customer, ()))
        if additions:
            novel[customer] = additions
    hot = matrix(recent.loc[recent.ts.ge(now - pd.Timedelta(days=90))])
    return dict(
        users=accounts,
        items=catalog,
        X=matrix(recent),
        seen=matrix(history).toarray().astype(bool),
        new=novel,
        pop=hot.toarray().sum(axis=0),
    )


def knn_scores(X, k=None):
    count = k or load_config()["recommendation"]["knn_neighbours"]
    pairs = (X.T @ X).toarray()
    norms = np.sqrt(np.asarray(X.sum(axis=0)).flatten()) + 1e-9
    weights = np.divide(pairs, norms[:, None] * norms[None, :]).astype("float32")
    np.fill_diagonal(weights, 0.0)
    if count < weights.shape[1]:
        rejected = np.argpartition(np.negative(weights), kth=count, axis=-1)[:, count:]
        weights[np.arange(len(weights))[:, None], rejected] = 0
    return X.dot(weights)


def top_n(scores, R, n=None):
    size = n or load_config()["recommendation"]["top_n"]
    order = np.where(R["seen"], np.inf, np.negative(scores))
    return order.argpartition(min(size, order.shape[1] - 1), axis=1)[:, :size]


def hit_rate(scores, R, n=None):
    indices = top_n(scores, R, n)
    hits = 0
    for account, products in R["new"].items():
        proposed = R["items"].take(indices[R["users"].get_loc(account)])
        hits += int(not products.isdisjoint(proposed))
    total = len(R["new"])
    return hits / total if total else np.nan, total
