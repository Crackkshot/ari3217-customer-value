"""Expanding-window backtest with adjacent-quarter empirical KS distances."""

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from scipy.stats import ks_2samp

from customer_value.models import split
from customer_value.study import dataset, OUT
from customer_value.tracking import URI, tracked


def main():
    mlflow.set_tracking_uri(URI)
    mlflow.set_experiment("Entry2-drift")
    panel, _, _, meta = dataset()
    if not meta["clean"]:
        raise RuntimeError("Commit before backtesting")
    rows = []
    previous = None
    for date in sorted(panel.cutoff.unique())[1:]:
        a, b = split(date, panel)
        name = "asof-" + str(date.date())
        record = tracked(name, a, b, meta)
        d = pd.read_parquet(OUT / name / "scores.parquet")
        row = dict(
            date=date,
            run=record["run"],
            training=len(a),
            customers=len(d),
            purchase_rate=d.y_buy.mean(),
            revenue=d.y_rev.mean(),
            p95=d.y_rev.quantile(0.95),
            orders=d.orders_90.mean(),
            probability=d.p_lgb.mean(),
            **record["metrics"],
        )
        if previous is not None:
            for column in ["recency_days", "orders_90", "rev_365", "p_lgb", "rev_lgb", "y_rev"]:
                row["ks_" + column] = ks_2samp(previous[column], d[column], method="asymp").statistic
        rows.append(row)
        previous = d
    frame = pd.DataFrame(rows).set_index("date")
    frame.to_csv(OUT / "drift.csv")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    for ax, keys, label in zip(
        axes,
        [["ks_recency_days", "ks_orders_90", "ks_rev_365", "ks_p_lgb"], ["auc"], ["mae"]],
        ["KS vs previous", "Purchase AUC", "Raw MAE (£)"],
    ):
        for key in keys:
            ax.plot(frame.index, frame[key], marker="o", label=key.removeprefix("ks_"))
        ax.set_ylabel(label)
        ax.grid(alpha=0.22)
        ax.axvspan(pd.Timestamp("2010-09-01"), pd.Timestamp("2010-12-01"), alpha=0.09, color="orange")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title("Expanding fits • shading marks autumn 2010 target window")
    axes[-1].set_xticks(frame.index, frame.index.strftime("%b %Y"))
    fig.savefig(OUT / "drift.png", dpi=150)
    with mlflow.start_run(run_name="quarterly-review") as run:
        mlflow.log_params(meta)
        for file in ["drift.csv", "drift.png"]:
            mlflow.log_artifact(str(OUT / file))
        print("summary", run.info.run_id)


if __name__ == "__main__":
    main()
