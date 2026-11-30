import os

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from customer_value.inference import RecommendationPredictor


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = RecommendationPredictor(
        os.environ.get("ARTIFACT_DIR", "artifacts")
    )

    yield


app = FastAPI(
    title="Customer Value Recommendation Service",
    version="0.1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": app.state.predictor.version
    }


@app.get("/recommendations/{customer}")
def recommendations(customer: str):
    try:
        return app.state.predictor.predict(customer)

    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="Unknown customer"
        )
