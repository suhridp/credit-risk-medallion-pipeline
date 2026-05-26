"""
dq_checks.py — Data Quality & Observability
Credit Risk Pipeline

Executes formal data quality assertions via Great Expectations:
1. Assures no null cells exist in primary keys (SK_ID_CURR, TARGET).
2. Verifies CREDIT_INCOME_RATIO sits within a valid bounds domain [0.0, 20.0].
3. Confirms CODE_GENDER records adhere strictly to authorized categorical sets.
"""

import os
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import great_expectations as gx

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("data_quality")


def run_data_quality_checks(
    gold_dir: str = "data/gold",
    audit_log_dir: str = "audit_logs"
) -> dict:
    
    started_at = datetime.now(timezone.utc).isoformat()
    log.info("=" * 60)
    log.info("🔍 EXECUTING TARGETED GREAT EXPECTATIONS VALIDATIONS")
    log.info("=" * 60)

    # ── Step 1: Load Target Dataset
    # We validate the Gold layer output before it is exposed to downstream scoring or visualization UI
    gold_path = Path(gold_dir) / "gold_feature_store.parquet"
    if not gold_path.exists():
        log.error(f"❌ Gold Feature Store file not found at {gold_path}")
        raise FileNotFoundError("Run Gold feature engineering script first.")
        
    df = pd.read_parquet(gold_path)
    log.info(f"Loaded {len(df):,} records into the validation runner engine.")

    # ── Step 2: Initialize Ephemeral Great Expectations Context
    # Using an ephemeral runtime context keeps deployment lightweight and free of local system state files
    context = gx.get_context(mode="ephemeral")
    
    # Establish standard Pandas DataFrame data connection profiles
    data_source = context.data_sources.add_pandas(name="gold_features_source")
    data_asset = data_source.add_dataframe_asset(name="gold_data_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe(name="production_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    # ── Step 3: Define Assertions Suite
    suite_name = "gold_layer_compliance_suite"
    suite = context.suites.add(gx.ExpectationSuite(name=suite_name))

    # Requirement 1: No Nulls in primary key tracking columns
    log.info("🎯 Injecting Assertions: Null validations on core identification targets...")
    suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="SK_ID_CURR"))
    suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="TARGET"))
    
    # Requirement 2: CREDIT_INCOME_RATIO bounds domain testing [0, 20]
    log.info("🎯 Injecting Assertions: Verifying CREDIT_INCOME_RATIO limits...")
    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(
        column="CREDIT_INCOME_RATIO", 
        min_value=0.0, 
        max_value=20.0
    ))
    
    # Requirement 3: Categorical verification for gender records
    log.info("🎯 Injecting Assertions: Enforcing authorized CODE_GENDER categoricals...")
    # The Home Credit dataset encodes gender as M, F, or XNA (unspecified)
    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(
        column="CODE_GENDER", 
        value_set=["M", "F", "XNA"]
    ))

    # ── Step 4: Execute Suite Run
    validation_definition = context.validation_definitions.add(
        gx.ValidationDefinition(
            name="credit_risk_validation_run",
            batch=batch,
            suite=suite
        )
    )
    
    validation_result = validation_definition.run()
    results_summary = validation_result.to_json_dict()
    statistics = results_summary.get("results", [])
    
    # Track metrics data structures
    success = results_summary.get("success", False)
    evaluated_expectations = len(statistics)
    successful_expectations = sum(1 for res in statistics if res.get("success", False))

    if success:
        log.info(f"✅ DATA QUALITY CHECK PASSED: {successful_expectations}/{evaluated_expectations} metrics validated successfully.")
    else:
        log.error(f"🚨 DATA QUALITY CHECK FAILED: Validation anomalies found! Only {successful_expectations}/{evaluated_expectations} passed.")
        # In a strict production system, you would raise a ValueError(f"DQ failed") here to halt execution

    # ── Step 5: Log Quality Checks Audit Profile
    finished_at = datetime.now(timezone.utc).isoformat()
    audit_record = {
        "run_id": df["_pipeline_run_id"].iloc[0] if "_pipeline_run_id" in df.columns else "unknown",
        "step": "data_quality_validation",
        "expectations_evaluated": evaluated_expectations,
        "expectations_passed": successful_expectations,
        "started_at": started_at,
        "finished_at": finished_at,
        "status": "success" if success else "failed"
    }
    
    import json
    path = Path(audit_log_dir) / "data_quality_audit.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(audit_record) + "\n")

    return audit_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Great Expectations Validation Core Engine")
    parser.add_argument("--gold-dir", default="data/gold")
    parser.add_argument("--audit-dir", default="audit_logs")
    
    args = parser.parse_args()
    run_data_quality_checks(args.gold_dir, args.audit_dir)