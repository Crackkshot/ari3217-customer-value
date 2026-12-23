"""Reproduce the two protocols and retain private bundles for tracking."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from customer_value.config import load_config
from customer_value.data import get_raw, load_clean_lines
from customer_value.features import customer_lines, make_panel, FEATURES
from customer_value.panel_checks import check
from customer_value.holdout import validate_holdout, load_manifest, validate_protocol
from customer_value.models import fit_models, split, score_models, evaluate, model_parameters

OUT = Path("artifacts/study")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def dataset():
    config = load_config()
    validate_protocol(config, load_manifest())
    digest = hashlib.file_digest(get_raw(config).open("rb"), "sha256").hexdigest()
    if digest != "32569a66f3842a82b0d8c4d63b263c5d98a76bde5d1f65c6c01bf457e541d3a9":
        raise ValueError("Unexpected Kaggle CSV")
    panel = make_panel(customer_lines(load_clean_lines(config)), config)
    train, test = split(config["training"]["test_cutoff"], panel)
    check(panel, train, test, config)
    return (
        panel,
        train,
        test,
        dict(
            data=digest,
            holdout=validate_holdout(test),
            commit=git("rev-parse", "HEAD"),
            clean=not git("status", "--porcelain"),
        ),
    )


def window(frame):
    return [str(x.date()) for x in (frame.cutoff.min(), frame.cutoff.max())]


def experiment(name, train, test, meta, factor=1.0):
    start = time.perf_counter()
    keys = ["customer", "cutoff"]
    if len(train.merge(test, on=keys)):
        raise ValueError("Shared rows")
    clf, reg = fit_models(train)
    d = score_models(test, clf, reg)
    d["forecast"] = d.rev_lgb * factor
    result = evaluate(name, d, d.p_lgb, d.forecast)
    metrics = dict(zip(["auc", "purchase_ratio", "mae", "ratio", "grow", "save"], list(result.values())[1:]))
    shared = set(train.cutoff) & set(test.cutoff)
    params = dict(
        **meta,
        training=len(train),
        evaluation=len(test),
        train_dates=window(train),
        test_dates=window(test),
        customers_shared=len(set(train.customer) & set(test.customer)),
        later_training=bool(train.cutoff.max() > test.cutoff.min()),
        shared_quarters=len(shared),
        factor=factor,
        classifier=model_parameters()[0],
        regressor=model_parameters()[1],
    )
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            classifier=clf,
            regressor=reg,
            features=FEATURES,
            relevel=factor,
            version=meta["commit"],
            cutoff=window(test)[0],
        ),
        path / "bundle.joblib",
    )
    d.to_parquet(path / "scores.parquet")
    metrics["seconds"] = time.perf_counter() - start
    report = dict(params=params, metrics=metrics)
    (path / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    panel, train, test, meta = dataset()
    results = {
        "forward": experiment("forward", train, test, meta),
        "random": experiment("random", *train_test_split(panel, test_size=len(test), random_state=3217), meta),
    }
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2))
    table = pd.DataFrame({k: v["metrics"] for k, v in results.items()})
    print(table)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for ax, key, title in zip(axes, ["auc", "mae"], ["Purchase ROC-AUC", "Raw revenue MAE (£)"]):
        table.loc[key].plot.bar(ax=ax, title=title, rot=0, color=["teal", "slateblue"])
        ax.bar_label(ax.containers[0], fmt="%.3f")
        ax.margins(y=0.16)
    fig.savefig(OUT / "comparison.png")
