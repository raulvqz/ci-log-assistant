import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI

from main import LogRequest

import time
import logging
import json

logger = logging.getLogger("uvicorn.error")

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1")
MODEL_PATH = (
    Path(__file__).parent / "artifacts" / f"ci-log-assistant-{MODEL_VERSION}.joblib"
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    alias = os.getenv("MODEL_ALIAS")
    if alias:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
        name = "ci-log-assistant"
        version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
        # Fijar la versión para que coincidan el modelo cargado y los logs.
        uri = f"models:/{name}/{version}"
        app.state.pipeline = mlflow.sklearn.load_model(uri)
        app.state.model_version = f"registry-{version}"
        logger.info("Modelo cargado desde %s (alias %s)", uri, alias)
    else:
        app.state.pipeline = joblib.load(MODEL_PATH)
        app.state.model_version = MODEL_VERSION
    yield


app = FastAPI(title="CI Log Assistant ML", lifespan=lifespan)


@app.post("/predecir")
def predict(request: LogRequest):

    start = time.perf_counter()

    pipeline = app.state.pipeline

    probabilities = pipeline.predict_proba([request.log])[0]

    index = probabilities.argmax()

    category = pipeline.classes_[index]

    confidence = float(probabilities[index])

    latency = (time.perf_counter() - start) * 1000

    result = {
        "category": category,
        "confidence": round(confidence, 4),
        "latency_ms": round(latency, 3),
        "model_version": app.state.model_version
    }

    logger.info(json.dumps({
        "event": "model_prediction",
        **result
    }))

    return result