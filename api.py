from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from model import load_model, predict as lstm_predict

app = FastAPI(title="Retail Demand Forecasting API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
print("Loading model...")
model, scalers = load_model()
print(f"Model ready. Stores available: {list(scalers.keys())}")


class PredictRequest(BaseModel):
    store_id: int
    sequence: list      # (30, 15) nested list


class PredictResponse(BaseModel):
    store_id: int
    forecast: list      # 7 predicted sales values
    days: list          # ["Day 1" ... "Day 7"]


@app.get("/")
def root():
    return {"status": "ok", "model": "LSTM Retail Forecaster"}


@app.get("/stores")
def get_stores():
    return {"store_ids": sorted(scalers.keys())}


@app.post("/predict", response_model=PredictResponse)
def get_forecast(req: PredictRequest):
    if req.store_id not in scalers:
        raise HTTPException(
            status_code=404,
            detail=f"Store {req.store_id} not found. "
                   f"Available: {sorted(scalers.keys())}"
        )
    sequence = np.array(req.sequence)
    if sequence.shape != (30, 15):
        raise HTTPException(
            status_code=400,
            detail=f"Sequence must be shape (30, 15), got {sequence.shape}"
        )
    forecast = lstm_predict(model, scalers, req.store_id, sequence)
    return {
        "store_id": req.store_id,
        "forecast": forecast,
        "days": [f"Day {i+1}" for i in range(7)]
    }