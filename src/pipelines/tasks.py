import sys
sys.path.append('/opt/airflow') # Required for Airflow container context
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# Config (Hardcoded for task simplicity, in prod pass via kwargs/XCom)
MODEL_NAME = "FraudDetectionXGB"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://sentinel-mlflow:5000")

mlflow.set_tracking_uri(TRACKING_URI)

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.median_amt = np.median(X['amount'])
        return self
    def transform(self, X):
        df = X.copy()
        df['log_amount'] = np.log1p(df['amount'])
        df['interaction'] = df['amount'] * df['distance_from_home']
        return df

def extract_data_task():
    print("--- Task: Extracting Data ---")
    # Synthetic Data
    n_legit, n_fraud = 100000, 1000
    legit = pd.DataFrame({'amount': np.random.exponential(50, n_legit), 'distance_from_home': np.random.normal(10, 5, n_legit), 'target': 0})
    fraud = pd.DataFrame({'amount': np.random.exponential(800, n_fraud), 'distance_from_home': np.random.normal(150, 30, n_fraud), 'target': 1})
    df = pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to file to pass to next task (Simple XCom alternative for large data)
    filepath = "/opt/airflow/mlruns/raw_data.csv"
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    return filepath

def train_model_task(**kwargs):
    # Retrieve file path from previous task (XCom)
    ti = kwargs['ti']
    data_path = ti.xcom_pull(task_ids='extract_data')
    
    print(f"--- Task: Training Model using {data_path} ---")
    df = pd.read_csv(data_path)
    
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    mlflow.set_experiment("Sentinel Airflow Experiment")
    with mlflow.start_run():
        # Pipeline
        preprocessor = ColumnTransformer([('scaler', StandardScaler(), ['amount', 'distance_from_home', 'log_amount', 'interaction'])])
        scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
        
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, use_label_encoder=False, eval_metric='logloss'
        )

        clf_pipe = ImbPipeline([
            ('eng', FeatureEngineer()),
            ('prep', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('clf', model)
        ])

        clf_pipe.fit(X_train, y_train)
        preds = clf_pipe.predict(X_test)
        f1 = f1_score(y_test, preds)
        
        mlflow.log_metric("f1_score", f1)
        mlflow.sklearn.log_model(clf_pipe, "model", registered_model_name=MODEL_NAME)
        print(f"Model Trained. F1: {f1}")

        # Auto-Promote
        client = MlflowClient()
        latest = client.get_latest_versions(MODEL_NAME, stages=["None"])[0]
        client.transition_model_version_stage(MODEL_NAME, latest.version, "Production")
        print(f"Model Version {latest.version} promoted to Production.")