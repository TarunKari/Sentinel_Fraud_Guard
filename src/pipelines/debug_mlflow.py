
import mlflow
import mlflow.sklearn
import os
import requests
import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# Config
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://sentinel-mlflow:5000")
print(f"Tracking URI: {TRACKING_URI}")

mlflow.set_tracking_uri(TRACKING_URI)

def run_step(name, func):
    print(f"\n--- Testing {name} ---")
    try:
        func()
        print(f"{name}: SUCCESS")
    except Exception as e:
        print(f"{name}: FAILED")
        print(e)
        if hasattr(e, 'response'): 
            print("Response Code:", e.response.status_code)
            print("Response Body Snippet:", e.response.text[:200]) # First 200 chars

# 1. Set Experiment
def step_experiment():
    mlflow.set_experiment("Debug Experiment")

# 2. Start Run and Log Metric
def step_run_metric():
    with mlflow.start_run() as run:
        print(f"Run ID: {run.info.run_id}")
        print(f"Artifact URI: {mlflow.get_artifact_uri()}")
        mlflow.log_metric("test_metric", 1.0)
        # Try to log a simple artifact file
        with open("test.txt", "w") as f:
            f.write("hello world")
        mlflow.log_artifact("test.txt")
        print("Logged artifact test.txt")

# 3. Log Model (Simple)
def step_log_model():
    with mlflow.start_run():
        model = LogisticRegression()
        X = np.array([[0,0], [1,1]])
        y = np.array([0, 1])
        model.fit(X, y)
        mlflow.sklearn.log_model(model, "model")

run_step("Set Experiment", step_experiment)
run_step("Log Metric", step_run_metric)
run_step("Log Model", step_log_model)
