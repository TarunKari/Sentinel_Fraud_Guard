from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
import os

# Ensure we can import src modules
sys.path.append('/opt/airflow')

# We import the logic defined in src/pipelines/tasks.py
# In a real setup, you might package src as a library and pip install it in the Airflow image
from src.pipelines.tasks import extract_data_task, train_model_task

default_args = {
    'owner': 'sentinel-mlops',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'sentinel_fraud_training_pipeline',
    default_args=default_args,
    description='Retrains Fraud Detection Model weekly',
    schedule_interval=None, # Manual trigger for demo, use '@weekly' for prod
    catchup=False,
) as dag:

    t1 = PythonOperator(
        task_id='extract_data',
        python_callable=extract_data_task
    )

    t2 = PythonOperator(
        task_id='train_model',
        python_callable=train_model_task
    )

    t1 >> t2