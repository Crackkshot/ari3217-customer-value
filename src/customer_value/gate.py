import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_value.holdout import validate_holdout

FLOOR = 0.760


def gate(path):
    try:
        d = pd.read_parquet(path)
    except FileNotFoundError:
        print("Evaluation missing")
        return 3
    except (OSError, ValueError):
        return 2
    try:
        digest = validate_holdout(d.drop(columns=["p_lgb", "rev_lgb", "forecast"]))
        if not d.p_lgb.between(0, 1).all() or not np.isfinite(d.p_lgb).all():
            raise ValueError("Invalid probabilities")
        auc = roc_auc_score(d.y_buy, d.p_lgb)
    except (ValueError, KeyError, TypeError):
        print("Invalid benchmark or scores")
        return 2
    print(f"{digest} AUC {auc:.6f} required {FLOOR}")
    return int(auc < FLOOR)


if __name__ == "__main__":
    sys.exit(gate(sys.argv[1]))
