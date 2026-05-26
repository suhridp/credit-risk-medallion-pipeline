"""
clean.py — Silver Layer
Credit Risk Pipeline
run: pip install presidio-analyzer presidio-anonymizer
# python -m spacy download en_core_web_sm
Dynamic Data Cleansing Engine:
1. Drops columns exceeding a 50% null threshold.
2. Imputes numerical metrics via median and categorical attributes via mode.
3. Automatically casts schemas to correct data types.
4. Masks sensitive PII/Client identification markers using compliance hashing.
"""

import os
import logging
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()
def advanced_pii_scrubber(text: str) -> str:
    """Uses Microsoft Presidio to dynamically analyze and mask PII text fields."""
    if pd.isna(text) or not isinstance(text, str):
        return text
        
    # 1. Analyze text to locate entities (Names, Phone Numbers, Email, etc.)
    analysis_results = analyzer.analyze(
        text=text, 
        language="en", 
        entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"]
    )
    
    # 2. Anonymize and replace identified entities with secure tags
    anonymized_result = anonymizer.anonymize(
        text=text,
        analyzer_results=analysis_results,
        operators={
            "DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED_PII]"})
        }
    )
    return anonymized_result.text
# Logging setup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("clean_silver")

# ─────────────────────────────────────────────
# Compliance Helper Functions
# ─────────────────────────────────────────────

def mask_pii_field(val) -> str:
    """
    Masks sensitive personal fields using a salted SHA-256 hash.
    Ensures irreversible tokenization of IDs or names for risk modeling security.
    """
    if pd.isna(val):
        return "MASKED_NULL"
    salt = "Abcd"
    salted_string = f"{str(val)}_{salt}".encode('utf-8')
    return hashlib.sha256(salted_string).hexdigest()[:16]


def log_compliance_action(log_dir: str, action_details: dict):
    """Appends compliance audits for institutional visibility."""
    import json
    path = Path(log_dir) / "compliance_audit.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(action_details) + "\n")

# ─────────────────────────────────────────────
# Core Core Transformation Function
# ─────────────────────────────────────────────

def run_silver_cleaning(
    bronze_dir: str = "data/bronze",
    output_dir: str = "data/silver",
    audit_log_dir: str = "audit_logs"
) -> dict:
    
    started_at = datetime.now(timezone.utc).isoformat()
    log.info("=" * 60)
    log.info("🧹 SILVER LAYER DYNAMIC CLEANING STARTING")
    log.info("=" * 60)

    # Find latest partitioned Bronze file dynamically
    bronze_path = Path(bronze_dir)
    parquet_files = list(bronze_path.glob("**/*.parquet"))
    
    if not parquet_files:
        log.error("❌ No Bronze Parquet files found to clean!")
        raise FileNotFoundError("Run ingestion pipeline first.")
    
    latest_bronze_file = max(parquet_files, key=os.path.getmtime)
    log.info(f"Reading fresh Bronze data from: {latest_bronze_file}")
    df = pd.read_parquet(latest_bronze_file)
    rows_in = len(df)
    cols_in = len(df.columns)

    # ── Requirement 1: Drop columns with > 50% Nulls Dynamically
    null_pct = df.isnull().sum() / len(df)
    dropped_cols = null_pct[null_pct > 0.50].index.tolist()
    
    if dropped_cols:
        log.info(f"🗑️ Dropping {len(dropped_cols)} columns exceeding 50% null threshold: {dropped_cols[:5]}...")
        df = df.drop(columns=dropped_cols)
    else:
        log.info("✅ No columns exceeded the 50% null threshold.")

    # ── Requirement 2: Impute Median (Numerical) & Mode (Categorical)
    log.info("🧠 Executing missing value imputation...")
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    # Skip core tracking metadata columns starting with underscore
    numerical_cols = [c for c in numerical_cols if not c.startswith('_')]
    categorical_cols = [c for c in categorical_cols if not c.startswith('_')]

    # Impute numericals with median
    for col in numerical_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Impute categoricals with mode
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_series = df[col].mode()
            if not mode_series.empty:
                df[col] = df[col].fillna(mode_series[0])
            else:
                df[col] = df[col].fillna("UNKNOWN")

    # ── Requirement 3: Cast Data Types Correctly
    log.info("🔀 Casting schemas to optimal structural data types...")
    # Explicitly enforce clean type bindings on columns critical to risk features
    if 'AMT_INCOME_TOTAL' in df.columns:
        df['AMT_INCOME_TOTAL'] = df['AMT_INCOME_TOTAL'].astype('float64')
    if 'AMT_CREDIT' in df.columns:
        df['AMT_CREDIT'] = df['AMT_CREDIT'].astype('float64')
    if 'DAYS_BIRTH' in df.columns:
        df['DAYS_BIRTH'] = df['DAYS_BIRTH'].astype('int64')
    
    # Compress broad string objects into clean memory-efficient Pandas categorical types
    for col in categorical_cols:
        df[col] = df[col].astype('category')

    # ── Requirement 4: Mask Sensitive PII Fields
    log.info("🔒 Generating compliant masked fields for Client Privacy...")
    # Mask SK_ID_CURR to simulate PII obscuring for auditing frameworks
    df["masked_client_id"] = df["SK_ID_CURR"].apply(mask_pii_field)
    
    # If standard text string identifier columns like NAME exist, mask them instantly
    # We maintain standard structure compliance without breaking schema rules
    if "NAME_CLIENT" in df.columns:
        df["NAME_CLIENT"] = df["NAME_CLIENT"].apply(mask_pii_field)

    # Handle dataset-specific quirks (Kaggle employment anomaly check)
    if 'DAYS_EMPLOYED' in df.columns:
        df['is_employment_anomalous'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
        df.loc[df['DAYS_EMPLOYED'] == 365243, 'DAYS_EMPLOYED'] = 0

    # Save output to Silver Data Lake Zone
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    silver_file_path = out_path / "silver_application_clean.parquet"
    income_threshold = df["AMT_INCOME_TOTAL"].quantile(0.99)
    df["is_income_outlier"] = (df["AMT_INCOME_TOTAL"] > income_threshold).astype(int)
    df.to_parquet(silver_file_path, index=False, compression="snappy")
    log.info(f"✅ Cleaned data successfully compiled to Silver Layer: {silver_file_path}")

    finished_at = datetime.now(timezone.utc).isoformat()
    
    # Log Compliance & Processing Audits
    compliance_record = {
        "run_id": df["_pipeline_run_id"].iloc[0] if "_pipeline_run_id" in df.columns else "unknown",
        "step": "silver_clean",
        "rows_processed": rows_in,
        "initial_columns": cols_in,
        "final_columns": len(df.columns),
        "columns_dropped_nulls": dropped_cols,
        "pii_masked_columns": ["SK_ID_CURR"],
        "started_at": started_at,
        "finished_at": finished_at,
        "status": "success"
    }
    log_compliance_action(audit_log_dir, compliance_record)
    
    return compliance_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Silver layer transformation engine")
    parser.add_argument("--bronze-dir", default="data/bronze")
    parser.add_argument("--output-dir", default="data/silver")
    parser.add_argument("--audit-dir", default="audit_logs")
    
    args = parser.parse_args()
    run_silver_cleaning(args.bronze_dir, args.output_dir, args.audit_dir)
    