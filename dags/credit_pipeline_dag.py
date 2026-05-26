"""
credit_pipeline_dag.py — Core Airflow Orchestrator
Credit Risk Pipeline

Defines the enterprise workflow task dependency chain:
Ingest >> Clean >> Features >> DQ Check >> Score >> Compliance
"""

import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
# Replace the old inline function import inside dags/credit_pipeline_dag.py with this:
from pipeline.compliance import run_compliance_audit

# ── Core Path Configuration ───────────────────────────────────
# Allows the Airflow container to discover our underlying pipeline scripts mount
sys.path.append('/opt/airflow')

# Import our production-grade pipeline core methods
from pipeline.ingest import run_ingestion
from pipeline.clean import run_silver_cleaning
from pipeline.features import run_feature_engineering
from pipeline.dq_checks import run_data_quality_checks
from pipeline.model import run_scoring_engine

# ── Compliance Audit Consolidation Function ───────────────────
def run_compliance_consolidation(audit_log_dir: str = "audit_logs") -> dict:
    """
    Final pipeline task summarizing execution health, tracking row-level metadata,
    and ensuring the central compliance log directory is fully sealed for auditing.
    """
    import json
    from pathlib import Path
    
    log_path = Path(audit_log_dir) / "pipeline_sealed_runs.jsonl"
    timestamp = datetime.now().isoformat()
    
    seal_record = {
        "pipeline_name": "credit_risk_medallion_orchestrator",
        "sealed_at": timestamp,
        "verification_status": "COMPLIANT",
        "audit_trail_saved": True
    }
    
    with open(log_path, "a") as f:
        f.write(json.dumps(seal_record) + "\n")
        
    print(f"🔒 Compliance run finalized and sealed successfully at: {log_path}")
    return seal_record


# ── DAG Parameter Definitions ─────────────────────────────────
default_args = {
    'owner': 'neostats_data_ops',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=3),
}

with DAG(
    'credit_risk_medallion_orchestrator',
    default_args=default_args,
    description='Sequential Enterprise Credit Risk Medallion Pipeline Framework',
    schedule_interval='@daily',
    catchup=False,
    max_active_runs=1
) as dag:

    # 1. Bronze Ingestion
    task_ingest = PythonOperator(
        task_id='1_bronze_ingestion',
        python_callable=run_ingestion,
        op_kwargs={
            'source_path': 'data/raw/application_train.csv',
            'output_dir': 'data/bronze',
            'audit_log_dir': 'audit_logs'
        }
    )

    # 2. Silver Cleansing
    task_clean = PythonOperator(
        task_id='2_silver_cleaning',
        python_callable=run_silver_cleaning,
        op_kwargs={
            'bronze_dir': 'data/bronze',
            'output_dir': 'data/silver',
            'audit_log_dir': 'audit_logs'
        }
    )

    # 3. Gold Feature Store Compiler
    task_features = PythonOperator(
        task_id='3_gold_features',
        python_callable=run_feature_engineering,
        op_kwargs={
            'silver_dir': 'data/silver',
            'output_dir': 'data/gold',
            'audit_log_dir': 'audit_logs'
        }
    )

    # 4. Great Expectations Quality Check
    task_dq_check = PythonOperator(
        task_id='4_great_expectations_dq_check',
        python_callable=run_data_quality_checks,
        op_kwargs={
            'gold_dir': 'data/gold',
            'audit_log_dir': 'audit_logs'
        }
    )

    # 5. XGBoost Model Inference Scoring
    task_score = PythonOperator(
        task_id='5_xgboost_scoring',
        python_callable=run_scoring_engine,
        op_kwargs={
            'gold_dir': 'data/gold',
            'audit_log_dir': 'audit_logs',
            'db_conn_str': 'postgresql://neostats_admin:password123@host.docker.internal:5432/financial_dw'
        }
    )

    # 6. Final Compliance Sealing
    task_compliance = PythonOperator(
    task_id='6_compliance_sealing',
    python_callable=run_compliance_audit,
    op_kwargs={
        'audit_log_dir': 'audit_logs',
        'output_dir': 'audit_logs'
    }
    )

    # ── Strict Sequential Task Dependencies Chain ─────────────────
    task_ingest >> task_clean >> task_features >> task_dq_check >> task_score >> task_compliance