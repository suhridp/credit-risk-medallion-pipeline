"""
model.py — Machine Learning Scoring Engine
Credit Risk Pipeline

Executes production-grade ML operations:
1. Loads Gold Feature Parquet data.
2. Conducts a Stratified Train/Test split on the TARGET class label.
3. Trains an XGBoost Classifier on structural underwriting metrics.
4. Predicts out-of-sample Probability of Default and assigns Risk Bands.
5. Persists the final scored portfolios back into the PostgreSQL Warehouse layer.
"""

import os
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import json

def register_model_metrics(y_true, y_pred, y_prob, run_id: str, registry_dir: str = "audit_logs"):
    """Evaluates classification metrics and updates the central MLOps json registry."""
    
    # Calculate key credit risk metrics
    auc = float(roc_auc_score(y_true, y_prob))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    
    metrics_payload = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "algorithm": "XGBoost Classifier",
        "metrics": {
            "roc_auc": round(auc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4)
        }
    }
    
    registry_path = Path(registry_dir) / "model_registry.json"
    
    # Read existing history if available
    if registry_path.exists():
        with open(registry_path, "r") as f:
            try:
                registry_history = json.load(f)
            except json.JSONDecodeError:
                registry_history = []
    else:
        registry_history = []
        
    # Append the fresh run payload
    registry_history.append(metrics_payload)
    
    with open(registry_path, "w") as f:
        json.dump(registry_history, f, indent=4)
        
    log.info(f"📊 MLOps Registry updated with metrics: ROC-AUC={auc:.4f}")
# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("xgboost_model")


def run_scoring_engine(
    gold_dir: str = "data/gold",
    audit_log_dir: str = "audit_logs",
    db_conn_str: str = "postgresql://neostats_admin:password123@host.docker.internal:5432/financial_dw"
) -> dict:
    
    started_at = datetime.now(timezone.utc).isoformat()
    log.info("=" * 60)
    log.info("🤖 XGBOOST RISK MODEL TRAINING & INFERENCE ENGINE STARTING")
    log.info("=" * 60)

    # ── Step 1: Load Gold Feature Store Data
    gold_path = Path(gold_dir) / "gold_feature_store.parquet"
    if not gold_path.exists():
        log.error(f"❌ Gold Feature Store file not found at {gold_path}")
        raise FileNotFoundError("Run Gold feature engineering script first.")
        
    df = pd.read_parquet(gold_path)
    rows_total = len(df)
    log.info(f"Loaded {rows_total:,} records from Gold Layer feature store.")

    # ── Step 2: Feature Matrix Preparation & Stratified Split
    log.info("📊 Separating feature arrays and preparing stratified split...")
    
    # Define features to feed into the model matrix (dropping identifiers and metadata)
    feature_cols = [
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "flag_past_due_alert"
    ]
    
    # Isolate X (features) and y (target variable label)
    X = df[feature_cols].copy()
    y = df["TARGET"].copy()

    # Execute a proper Stratified Train/Test Split (80/20) to maintain credit default class ratios
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        random_state=42, 
        stratify=y
    )
    log.info(f"   ▶ Training Matrix Shape : {X_train.shape} (Defaults: {int(y_train.sum())})")
    log.info(f"   ▶ Evaluation Matrix Shape: {X_test.shape} (Defaults: {int(y_test.sum())})")

    # ── Step 3: Train XGBoost Classifier Engine
    log.info("⚙️ Training scale-invariant XGBoost binary classifier...")
    
    # Compute scale_pos_weight to balance positive default classes natively
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = num_neg / (num_pos if num_pos > 0 else 1)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False
    )
    
    model.fit(X_train, y_train)
    log.info("✅ XGBoost model training complete.")

    # ── Step 4: Inference Scoring & Risk Band Segregation
    log.info("🏷️ Computing Probability of Default profiles across entire portfolio...")
    
    # Generate predictive default probability score metrics [0.0, 1.0]
    df["probability_of_default"] = model.predict_proba(X)[:, 1].round(4)

    # Assign Standard Enterprise Credit Risk Bands based on probability thresholds
    conditions = [
        (df["probability_of_default"] >= 0.65),
        (df["probability_of_default"] >= 0.35) & (df["probability_of_default"] < 0.65),
        (df["probability_of_default"] < 0.35)
    ]
    choices = ["HIGH RISK", "MEDIUM RISK", "LOW RISK"]
    df["risk_band"] = np.select(conditions, choices, default="LOW RISK")

    # Save local copy to Parquet layer for backup durability
    local_output_path = Path(gold_dir) / "scored_predictions.parquet"
    df.to_parquet(local_output_path, index=False, compression="snappy")

    # ── Step 5: Save Scored Portfolio Back to Postgres Layer
    log.info("🗄️ Persisting analytics insights to Central Postgres Warehouse...")
    
    # Establish connection via SQLAlchemy engine
    engine = create_engine(db_conn_str)
    
    # Convert categorical variables to raw strings before SQL write to avoid database driver conflicts
    if "employment_length_bucket" in df.columns:
        df["employment_length_bucket"] = df["employment_length_bucket"].astype(str)
        
    # Overwrite the table with the fresh predictions run batch
    df.to_sql(
        name="fct_credit_risk_predictions", 
        con=engine, 
        if_exists="replace", 
        index=False,
        chunksize=10000
    )
    log.info("✅ Postgres target write operationalized successfully.")

    # Extract risk cluster metrics tracking for reporting
    risk_distribution = df["risk_band"].value_counts().to_dict()
    for band, count in risk_distribution.items():
        log.info(f"   📈 Allocation -> {band}: {count:,} applicants ({(count/rows_total)*100:.1f}%)")

    # ── Step 6: Finalize System Audit Record
    finished_at = datetime.now(timezone.utc).isoformat()
    audit_record = {
        "run_id": df["_pipeline_run_id"].iloc[0] if "_pipeline_run_id" in df.columns else "unknown",
        "step": "xgboost_scoring_engine",
        "rows_processed": rows_total,
        "features_utilized": feature_cols,
        "risk_allocation_split": risk_distribution,
        "postgres_target_table": "fct_credit_risk_predictions",
        "started_at": started_at,
        "finished_at": finished_at,
        "status": "success"
    }
    
    import json
    path = Path(audit_log_dir) / "scoring_model_audit.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(audit_record) + "\n")

    return audit_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost Credit Risk Inference Modeling Engine")
    parser.add_argument("--gold-dir", default="data/gold")
    parser.add_argument("--audit-dir", default="audit_logs")
    parser.add_argument("--db-conn", default="postgresql://neostats_admin:password123@host.docker.internal:5432/financial_dw")
    
    args = parser.parse_args()
    run_scoring_engine(args.gold_dir, args.audit_dir, args.db_conn)
    y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
register_model_metrics(y_test, y_pred, y_prob, run_id=df["_pipeline_run_id"].iloc[0])
Path("models").mkdir(exist_ok=True)
model.save_model(f"models/xgb_{run_id[:8]}.json")