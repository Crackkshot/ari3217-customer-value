"""Standalone MLflow model code. Only load trusted local registry artifacts."""

import joblib
import mlflow
import pandas as pd


class BatchModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input):
        b = self.bundle
        x = model_input[b["features"]]
        return pd.DataFrame(
            dict(probability=b["classifier"].predict_proba(x)[:, 1], revenue=b["regressor"].predict(x) * b["relevel"])
        )


mlflow.models.set_model(BatchModel())
