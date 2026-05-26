# Credit Risk Medallion Pipeline

Production-style end-to-end Credit Risk Data Engineering Pipeline built using Medallion Architecture principles.

This project simulates a fintech-grade data platform that ingests raw customer loan data, performs structured transformations across Bronze/Silver/Gold layers, validates data quality using Great Expectations, orchestrates workflows with Apache Airflow, and generates credit risk predictions using XGBoost.

---

# Architecture

```text
Raw CSV Data
      ↓
Bronze Layer (Raw Parquet)
      ↓
Silver Layer (Cleaned & Validated Data)
      ↓
Gold Layer (Feature Store)
      ↓
Great Expectations DQ Checks
      ↓
XGBoost Risk Scoring
      ↓
PostgreSQL Warehouse
      ↓
Streamlit Dashboard
```

---

# Tech Stack

| Layer | Technology |
|---|---|
| Data Processing | Python, Pandas |
| Storage | Parquet |
| Warehouse | PostgreSQL |
| Orchestration | Apache Airflow |
| Data Quality | Great Expectations |
| ML Model | XGBoost |
| Dashboard | Streamlit |
| Containerization | Docker |
| Metadata & Governance | Audit Logging |

---

# Key Features

## Bronze Layer
- Raw immutable ingestion layer
- Schema validation
- Metadata lineage tracking
- Partitioned parquet storage
- Row fingerprinting

## Silver Layer
- Missing value handling
- Outlier detection
- Type standardization
- PII masking
- Clean analytical dataset generation

## Gold Layer
- Feature engineering
- Credit risk ratio calculations
- Employment segmentation
- Delinquency indicators
- Business-ready feature store

## Data Quality
- Great Expectations validations
- Null checks
- Domain checks
- Categorical consistency validation

## ML Risk Scoring
- XGBoost probability of default prediction
- Risk band segmentation
- Metrics registry logging
- PostgreSQL persistence

## Governance & Compliance
- Audit trail generation
- Pipeline lineage tracking
- Compliance sealing logs
- Execution monitoring

---

# Project Structure

```text
credit-risk-pipeline/
│
├── data/
│   ├── raw/
│   ├── bronze/
│   ├── silver/
│   └── gold/
│
├── dags/
│   └── credit_pipeline_dag.py
│
├── pipeline/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── dq_checks.py
│   ├── model.py
│   └── compliance.py
│
├── dashboard/
│   └── app.py
│
├── audit_logs/
├── models/
├── requirements.txt
├── docker-compose.yml
└── README.md
```

---

# Pipeline Workflow

## Step 1 — Bronze Ingestion
- Loads raw CSV dataset
- Validates required schema
- Adds pipeline metadata
- Saves partitioned parquet

## Step 2 — Silver Cleaning
- Handles missing values
- Detects anomalies
- Applies PII masking
- Standardizes datatypes

## Step 3 — Gold Feature Engineering
- Creates credit risk features
- Builds debt-income ratios
- Generates employment tenure buckets

## Step 4 — Data Quality Validation
- Executes Great Expectations checks
- Validates Gold feature store integrity

## Step 5 — Risk Scoring
- Trains XGBoost classifier
- Predicts probability of default
- Assigns customer risk bands

## Step 6 — Compliance & Audit
- Generates execution audit trail
- Validates lineage consistency
- Produces compliance report

---

# Setup Instructions

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/credit-risk-medallion-pipeline.git
cd credit-risk-medallion-pipeline
```

---

## 2. Create Virtual Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Generate Dataset

```bash
python generate_data.py
```

---

## 5. Run Pipeline Components

### Bronze Ingestion
```bash
python pipeline/ingest.py --source data/raw/application_train.csv
```

### Silver Cleaning
```bash
python pipeline/clean.py
```

### Gold Features
```bash
python pipeline/features.py
```

### Data Quality Checks
```bash
python pipeline/dq_checks.py
```

### Risk Scoring
```bash
python pipeline/model.py
```

### Compliance Layer
```bash
python pipeline/compliance.py
```

---

# Running Airflow

## Initialize Airflow

```bash
airflow db init
```

## Start Scheduler

```bash
airflow scheduler
```

## Start Webserver

```bash
airflow webserver --port 8080
```

Open:
```text
http://localhost:8080
```

Trigger DAG:
```text
credit_risk_medallion_orchestrator
```

---

# Dashboard

Run Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

---

# Sample Outputs

## Risk Band Distribution
- HIGH RISK
- MEDIUM RISK
- LOW RISK

## Generated Artifacts
- Bronze parquet
- Silver parquet
- Gold feature store
- Scored predictions
- Audit logs
- Model registry

---

# Future Improvements

- MLflow model tracking
- dbt transformation layer
- AWS S3 integration
- Kafka streaming ingestion
- CI/CD deployment
- Real-time scoring APIs

---

# Learning Outcomes

This project helped demonstrate:
- Medallion Architecture
- ETL pipeline development
- Data orchestration
- Data quality engineering
- Feature engineering
- Model scoring workflows
- Governance & lineage tracking
- Analytics engineering concepts

---

# Author

Suhrid Behari Paul
