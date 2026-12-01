# Goal: Create a FastAPI app to serve your trained ML model into a web service that anyone 
# (or any system) can call over HTTP.

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from functools import lru_cache
from pathlib import Path               # For handling file paths cleanly
from pickle import UnpicklingError
from typing import List, Dict, Any     # For type hints (clarity in endpoints)
import pandas as pd                    # To handle incoming JSON as DataFrames
import boto3, os                       # AWS SDK for Python + env variables
from botocore.exceptions import BotoCoreError, ClientError
from joblib import load
from xgboost.core import XGBoostError

# Import inference pipeline
from src.inference_pipeline.inference import (
    DEFAULT_FREQ_ENCODER,
    DEFAULT_MODEL,
    DEFAULT_TARGET_ENCODER,
    predict,
)
from src.batch.run_monthly import HOLDOUT_PATH, run_monthly_predictions

# ----------------------------
# Config
# ----------------------------
S3_BUCKET = os.getenv("S3_BUCKET", "house-price-421-bucket")
REGION = os.getenv("AWS_REGION", "ap-south-1")
MODEL_PATH = DEFAULT_MODEL

@lru_cache(maxsize=1)
def s3_client():
    return boto3.client("s3", region_name=REGION)


def load_from_s3(key, local_path):
    """Download from S3 if not already cached locally."""
    local_path = Path(local_path)
    if not local_path.is_file():
        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            s3_client().download_file(S3_BUCKET, key, str(local_path))
        except (BotoCoreError, ClientError, OSError) as exc:
            raise HTTPException(status_code=503, detail=f"Artifact unavailable: {key}") from exc
    return local_path


def ensure_model_artifacts():
    for path in (MODEL_PATH, DEFAULT_FREQ_ENCODER, DEFAULT_TARGET_ENCODER):
        load_from_s3(f"models/{path.name}", path)

# ----------------------------
# App
# ----------------------------
# Instantiates the FastAPI app.
app = FastAPI(title="Housing Regression API")

# / → simple landing endpoint to confirm API is alive.
@app.get("/")
def root():
    return {"message": "Housing Regression API is running 🚀"}

# /health reports whether the model and encoders are available.
@app.get("/health")
def health():
    status: Dict[str, Any] = {"model_path": str(MODEL_PATH)}
    try:
        ensure_model_artifacts()
        status["n_features_expected"] = load(MODEL_PATH).n_features_in_
    except HTTPException as exc:
        status.update(status="unhealthy", error=exc.detail)
        return JSONResponse(status_code=503, content=status)
    except (OSError, ValueError, EOFError, UnpicklingError):
        status.update(status="unhealthy", error="Model could not be loaded")
        return JSONResponse(status_code=503, content=status)
    status["status"] = "healthy"
    return status

# Prediction Endpoint: This is the core ML serving endpoint.
@app.post("/predict")
def predict_batch(data: List[dict]):
    df = pd.DataFrame(data)
    if df.empty:
        raise HTTPException(status_code=422, detail="No data provided")
    feature_keys = data[0].keys() - {"price"}
    if any(row.keys() - {"price"} != feature_keys for row in data):
        raise HTTPException(status_code=422, detail="Rows must provide the same input features")

    ensure_model_artifacts()
    try:
        preds_df = predict(df, model_path=MODEL_PATH)
        if "actual_price" in preds_df:
            actuals = pd.to_numeric(preds_df["actual_price"])
            actuals = actuals.replace([float("inf"), -float("inf")], None).astype(object)
            actuals = actuals.where(actuals.notna(), None).tolist()
    except (ValueError, TypeError, KeyError, XGBoostError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, EOFError, UnpicklingError) as exc:
        raise HTTPException(status_code=503, detail="Model or encoder unavailable") from exc

    resp = {
        "predictions": preds_df["predicted_price"].astype(float).tolist(),
        "row_positions": preds_df.index.tolist(),
    }
    if "actual_price" in preds_df.columns:
        resp["actuals"] = actuals

    return resp

# Trigger a monthly batch job via API.
@app.post("/run_batch")
def run_batch():
    ensure_model_artifacts()
    holdout = load_from_s3("processed/cleaning_holdout.csv", HOLDOUT_PATH)
    preds = run_monthly_predictions(holdout_path=holdout)
    return {
        "status": "success",
        "rows_predicted": int(len(preds)),
        "output_dir": "data/predictions/"
    }

# Returns a preview of the most recent batch predictions.
@app.get("/latest_predictions")
def latest_predictions(limit: int = 5):
    pred_dir = Path("data/predictions")
    files = sorted(pred_dir.glob("preds_*.csv"))
    if not files:
        return {"error": "No predictions found"}

    latest_file = files[-1]
    df = pd.read_csv(latest_file)
    return {
        "file": latest_file.name,
        "rows": int(len(df)),
        "preview": df.head(limit).to_dict(orient="records")
    }


"""
🔹 Execution Order / Module Flow

1. Imports (FastAPI, pandas, boto3, your inference function).
2. Config setup (env vars → bucket/region).
3. S3 utility (load_from_s3).
4. Create FastAPI app and declare endpoints.
5. Download missing artifacts when a request needs them.
"""
