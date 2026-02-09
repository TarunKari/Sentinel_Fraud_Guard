from fastapi import FastAPI, HTTPException
import mlflow
import pandas as pd
import os
from pydantic import BaseModel
from typing import Optional
import mlflow.sklearn
from src.pipelines.tasks import FeatureEngineer

# Settings
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://sentinel-mlflow:5000")
MODEL_NAME = "FraudDetectionXGB"

mlflow.set_tracking_uri(MLFLOW_URI)

app = FastAPI(title="Sentinel Airflow API")

class Transaction(BaseModel):
    amount: float
    distance_from_home: float

model = None

@app.on_event("startup")
def startup_event():
    global model
    try:
        model_uri = f"models:/{MODEL_NAME}/Production"
        model = mlflow.sklearn.load_model(model_uri)
        print("Model loaded successfully from MLflow Registry")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/predict")
def predict(transaction: Transaction):
    if not model:
        raise HTTPException(status_code=503, detail="Model not available")
    
    input_df = pd.DataFrame([transaction.dict()])
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    
    return {"is_fraud": bool(prediction), "probability": float(proba)}