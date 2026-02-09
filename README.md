# 🛡️ Sentinel Fraud Guard

Sentinel Fraud Guard is a production-grade, end-to-end MLOps system designed for real-time credit card fraud detection. It integrates automated training pipelines, model versioning, and high-performance serving into a single, cohesive architecture.

---

## 🏗️ Architecture Overview

The system is built on a distributed microservices architecture using **Docker Compose**:

```mermaid
graph TD
    A[User / Simulator] -->|POST /predict| B(FastAPI: sentinel-api)
    B -->|Fetch Model| C(MLflow: sentinel-mlflow)
    D[Airflow: Scheduler] -->|Trigger DAG| E[pipelines/tasks.py]
    E -->|Train & Register| C
    E -->|Read/Write Data| F[(PostgreSQL: sentinel-db)]
    C -->|Metadata| F
    C -->|Artifacts| G[/mlruns volume/]
```

### Key Components:
- **FastAPI (`sentinel-api`)**: Low-latency REST API service that serves the model.
- **MLflow (`sentinel-mlflow`)**: Handles the model lifecycle (Experiment tracking, Registry, and Deployment).
- **Apache Airflow**: Orchestrates the automated retraining pipeline (DAGs).
- **PostgreSQL**: The unified metadata store for both Airflow and MLflow.
- **XGBoost**: The engine behind our fraud detection model, optimized for imbalanced tabular data.

---

## 🚀 Key Features

- **Real-time Serving**: FastAPI provides a `/predict` endpoint returning results in milliseconds.
- **Automated Lifecycle**: Airflow triggers `extract -> train -> register` workflows automatically.
- **Auto-Promotion**: New models are automatically evaluated and promoted to the `Production` stage in MLflow.
- **Handling Imbalance**: Uses **SMOTE** (Synthetic Minority Over-sampling Technique) to handle rare fraud cases effectively.
- **Custom Feature Engineering**: Includes advanced log-scaling and interaction feature creation.

---

## 📁 Project Structure

```text
sentinal-fraud-guard/
├── dags/                   # Apache Airflow Workflows
│   └── fraud_training_dag.py
├── docker/                 # Service-specific Dockerfiles
│   ├── Dockerfile.airflow
│   └── Dockerfile.mlflow
├── src/
│   ├── api/                # FastAPI Application
│   │   ├── main.py
│   │   └── simulate_traffic.py
│   └── pipelines/          # Training Logic & Tasks
│       ├── tasks.py
│       └── manual_train.py # Standalone training trigger
├── docker-compose.yml      # Service orchestration
└── .env                    # System-wide configuration
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Docker & Docker Compose
- Python 3.9+ (for local simulation)

### 2. Environment Setup
Create or update your `.env` file with the following:
```properties
POSTGRES_USER=sentinel_admin
POSTGRES_PASSWORD=secure_password_123
MLFLOW_TRACKING_URI=http://sentinel-mlflow:5000
BACKEND_STORE_URI=postgresql://sentinel_admin:secure_password_123@sentinel-db:5432/sentinel_app
```

### 3. Spin up the infrastructure
```bash
docker-compose up -d --build
```

---

## 📈 Usage Guide

### 🧬 Manual Training & Registration
If you want to train the model immediately without waiting for Airflow:
```bash
docker exec sentinel-api python src/pipelines/manual_train.py
```

### 🔍 Making Predictions
You can hit the API with a simple `curl` request:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"amount": 9999, "distance_from_home": 200}'
```

### 🚦 Traffic Simulation
To see how the model behaves under real-world conditions:
```bash
# Ensure requests is installed locally
pip install requests
python src/api/simulate_traffic.py
```

---

## 📊 Monitoring

- **MLflow UI**: Visit [http://localhost:5000](http://localhost:5000) to view experiments, compare models, and manage the Registry.
- **Airflow UI**: Visit [http://localhost:8080](http://localhost:8080) (Default: `admin`/`admin`) to monitor pipeline execution.
- **API Logs**: Check real-time prediction logs: `docker-compose logs -f sentinel-api`.

---

## 🔐 Security & Operations
- **Data Persistence**: All database records and MLflow artifacts are stored in named Docker volumes, ensuring data persists between restarts.
- **Service Healing**: Every service is configured with health checks to ensure dependencies (like the DB) are ready before startup.
