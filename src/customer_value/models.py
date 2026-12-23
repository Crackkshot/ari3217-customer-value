"""Fixed training recipe for the two customer-value estimators."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .config import load_config
from .features import FEATURES


def model_parameters(config=None):
    spec = (config or load_config())["training"]
    common = {
        "learning_rate": 0.03,
        "num_leaves": 15,
        "n_estimators": 300,
        "reg_lambda": 1.0,
        "min_child_samples": 40,
        "colsample_bytree": 0.8,
        "subsample_freq": 1,
        "subsample": 0.8,
        "verbose": -1,
        "n_jobs": spec["n_jobs"],
        "random_state": spec["seed"],
    }
    return common, common | {"objective": "tweedie", "tweedie_variance_power": 1.3}


def fit_models(train, cols=FEATURES, config=None):
    binary, amount = model_parameters(config)
    x = train.loc[:, cols]
    buyer = lgb.LGBMClassifier(**binary)
    revenue = lgb.LGBMRegressor(**amount)
    return buyer.fit(x, train["y_buy"]), revenue.fit(x, train["y_rev"])


def split(T, data, config=None):
    target = pd.Timestamp(T)
    months = (config or load_config())["training"]["horizon_months"]
    end_dates = data["cutoff"].add(pd.DateOffset(months=months))
    return data.loc[end_dates.le(target)], data.loc[data.cutoff.eq(target)].copy()


def score_models(data, clf, reg):
    x = data.loc[:, FEATURES]
    return data.assign(p_lgb=clf.predict_proba(x).T[1], rev_lgb=reg.predict(x))


def evaluate(name, d, p_buy, rev_hat, risk=None, k=200):
    target = d.y_rev.to_numpy()
    probability = np.asarray(p_buy)
    forecast = np.asarray(rev_hat)
    exposure = d.run_rate_q.to_numpy()
    if risk is None:
        risk = exposure * (1 - probability)

    def share(values, ranking):
        choices = np.argsort(np.negative(ranking), kind="stable")[:k]
        return values[choices].sum() / values.sum()

    return dict(
        model=name,
        auc=roc_auc_score(d.y_buy, probability),
        purchase_ratio=probability.mean() / d.y_buy.mean() if probability.max() <= 1 else np.nan,
        mae=np.mean(np.abs(target - forecast)),
        ratio=forecast.sum() / target.sum(),
        grow=share(target, forecast),
        save=share(exposure * d.y_buy.eq(0).to_numpy(), risk),
    )
