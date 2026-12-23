import os
import json
from pathlib import Path
import tempfile

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from customer_value.study import OUT, dataset, experiment
from customer_value.intervals import metrics
from customer_value.gate import gate

URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5051")
CALIBRATION = 1.3714038906340893


def tracked(name, a, b, meta, candidate=False):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(dict(**meta, model="LightGBM binary + Tweedie", seed=3217))
        report = experiment(name, a, b, meta, CALIBRATION if candidate else 1.0)
        directory = OUT / name
        path = directory / "scores.parquet"
        code = gate(path) if candidate or name == "forward" else None
        values = metrics(pd.read_parquet(path))
        report["metrics"].update({k: v for k, v in values.items() if not k.startswith("calibrated")})
        if name == "forward":
            report["metrics"].update(values)
        report.update(run=run.info.run_id, experiment=run.info.experiment_id, gate=code)
        mlflow.log_params(report["params"])
        mlflow.log_metrics(report["metrics"])
        mlflow.set_tags(dict(gate=str(code), candidate=str(candidate), **{"mlflow.source.git.commit": meta["commit"]}))
        mlflow.log_dict(report, "evaluation.json")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            mlflow.pyfunc.save_model(
                path=str(model),
                python_model="src/customer_value/serving_model.py",
                artifacts={"bundle": str(directory / "bundle.joblib")},
                pip_requirements="requirements-tracking.txt",
            )
            mlflow.log_artifacts(str(model), "model")
        print(name, run.info.run_id, code, report["metrics"]["auc"], flush=True)
        return report


if __name__ == "__main__":
    mlflow.set_tracking_uri(URI)
    mlflow.set_experiment("Entry2")
    panel, train, test, meta = dataset()
    if not meta["clean"]:
        raise RuntimeError("Commit changes before tracking candidates")
    results = {}
    for name in ["forward", "random", "full", "year", "half", "quarter"]:
        a, b = train, test
        if name == "random":
            a, b = train_test_split(panel, test_size=len(test), random_state=3217)
        elif name in ["year", "half", "quarter"]:
            n = {"year": 4, "half": 2, "quarter": 1}[name]
            a = train[train.cutoff.isin(sorted(train.cutoff.unique())[-n:])]
        results[name] = tracked(name, a, b, meta, name not in ["forward", "random"])
        (OUT / "runs.json").write_text(json.dumps(results, indent=2))
