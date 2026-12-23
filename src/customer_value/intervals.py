"""Paired percentile bootstrap of fixed predictions."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from customer_value.study import OUT
from customer_value.holdout import validate_holdout


def metrics(d, sheet=False):
    y = d.y_buy.to_numpy()
    r = d.y_rev.to_numpy()
    rr = d.run_rate_q.to_numpy()
    p = (d.rev_365 if sheet else d.p_lgb).to_numpy()
    f = rr if sheet else d.forecast.to_numpy()
    risk = rr * ((d.recency_days.to_numpy() >= 60) if sheet else (1 - p))
    lost = rr * (1 - y)

    def capture(score, value):
        return value[np.argsort(-score, kind="stable")[:200]].sum() / value.sum()

    result = dict(
        auc=roc_auc_score(y, p),
        mae=np.abs(r - f).mean(),
        ratio=f.sum() / r.sum(),
        grow=capture(f, r),
        save=capture(risk, lost),
    )
    if not sheet:
        tn, fp, fn, tp = np.bincount(2 * y + (p >= 0.5), minlength=4).astype(float)
        calibrated = f * 1.3714038906340893  # frozen Entry 1 validation multiplier
        result.update(calibrated_mae=np.abs(r - calibrated).mean(), calibrated_ratio=calibrated.sum() / r.sum())
        result.update(
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            accuracy=(tp + tn) / len(y),
            precision=tp / max(tp + fp, 1),
            recall=tp / (tp + fn),
            f1=2 * tp / (2 * tp + fp + fn),
            always_no_accuracy=1 - y.mean(),
            always_no_auc=0.5,
        )
    return result


def paired(d):
    m = metrics(d)
    s = metrics(d, True)
    return {**m, **{"sheet_" + k: v for k, v in s.items()}, "auc_gain": m["auc"] - s["auc"]}


if __name__ == "__main__":
    d = pd.read_parquet(OUT / "forward/scores.parquet")
    validate_holdout(d.drop(columns=["p_lgb", "rev_lgb", "forecast"]))
    rng = np.random.default_rng(3217)
    rows = []
    attempts = 0
    while len(rows) < 1000:
        sample = d.iloc[rng.integers(len(d), size=len(d))]
        attempts += 1
        if sample.y_buy.nunique() == 2 and sample.y_rev.sum() and sample.run_rate_q[sample.y_buy == 0].sum():
            rows.append(paired(sample))
    table = pd.DataFrame(rows).quantile([0.025, 0.975]).T
    table.columns = ["low", "high"]
    table["estimate"] = paired(d)
    print(table)
    (OUT / "intervals.json").write_text(json.dumps(dict(attempts=attempts, metrics=table.to_dict("index")), indent=2))
    t = table.loc[["auc", "sheet_auc", "accuracy", "always_no_accuracy", "grow", "sheet_grow", "save", "sheet_save"]]
    plt.figure(figsize=(7, 4), layout="constrained")
    plt.errorbar(t.estimate, t.index, xerr=[t.estimate - t.low, t.high - t.estimate], fmt="o", capsize=4, color="teal")
    plt.title("September 2011 • customer bootstrap 95% intervals")
    plt.grid(axis="x", alpha=0.25)
    plt.savefig(OUT / "intervals.png")
