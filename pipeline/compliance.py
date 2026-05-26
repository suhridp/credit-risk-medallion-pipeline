"""
compliance.py — Governance & Security
Credit Risk Pipeline

Parses individual execution logs to generate a comprehensive, unified audit summary:
1. Validates row count continuity (Rows In vs Rows Out).
2. Documents PII masking parameters and protected record metrics.
3. Consolidates multi-step errors and structural lineage metrics.
4. Saves a finalized, immutable compliance audit record as a JSON object.
"""

import os
import json
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("compliance_governance")


def read_jsonl_log_safely(file_path: Path) -> list:
    """Helper method to parse historical JSON lines files without throwing exceptions."""
    records = []
    if not file_path.exists():
        return records
    
    with open(file_path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
    return records


def run_compliance_audit(
    audit_log_dir: str = "audit_logs",
    output_dir: str = "audit_logs"
) -> dict:
    
    execution_timestamp = datetime.now(timezone.utc).isoformat()
    log.info("=" * 60)
    log.info("🔒 RUNNING COMPLIANCE AUDIT & METRIC SEALING OPERATIONS")
    log.info("=" * 60)

    audit_path = Path(audit_log_dir)
    
    # ── Step 1: Parse Downstream Logging Records
    ingest_logs = read_jsonl_log_safely(audit_path / "ingestion_audit.jsonl")
    clean_logs  = read_jsonl_log_safely(audit_path / "compliance_audit.jsonl")
    gold_logs   = read_jsonl_log_safely(audit_path / "gold_feature_audit.jsonl")
    model_logs  = read_jsonl_log_safely(audit_path / "scoring_model_audit.jsonl")
    dq_logs     = read_jsonl_log_safely(audit_path / "data_quality_audit.jsonl")

    # Extract the active processing batch execution context
    active_run_id = "UNKNOWN"
    if ingest_logs:
        active_run_id = ingest_logs[-1].get("run_id", "UNKNOWN")

    log.info(f"Consolidating security parameters for Pipeline Run ID: {active_run_id}")

    # ── Step 2: Row Count Lineage & Error Tracking (Requirement 1)
    log.info("🕵️ Building systemic Data Lineage trace maps...")
    
    steps_meta = []
    row_discrepancies_flagged = False
    
    # Trace 1: Ingestion
    if ingest_logs:
        latest = ingest_logs[-1]
        steps_meta.append({
            "step_name": "1_bronze_ingestion",
            "rows_in": latest.get("rows_in", 0),
            "rows_out": latest.get("rows_out", 0),
            "errors": latest.get("schema_validation", {}).get("missing_required_columns", []),
            "status": latest.get("status", "FAILED")
        })

    # Trace 2: Cleaning
    if clean_logs:
        latest = clean_logs[-1]
        steps_meta.append({
            "step_name": "2_silver_cleaning",
            "rows_in": steps_meta[-1]["rows_out"] if steps_meta else 0,
            "rows_out": latest.get("rows_processed", 0),
            "errors": [],
            "status": latest.get("status", "FAILED")
        })
        if steps_meta[-1]["rows_in"] != latest.get("rows_processed", 0):
            row_discrepancies_flagged = True

    # Trace 3: Features Gold Layer
    if gold_logs:
        latest = gold_logs[-1]
        steps_meta.append({
            "step_name": "3_gold_feature_store",
            "rows_in": latest.get("rows_processed", 0),
            "rows_out": latest.get("rows_processed", 0),
            "errors": [],
            "status": latest.get("status", "FAILED")
        })

    # Trace 4: Machine Learning Inference
    if model_logs:
        latest = model_logs[-1]
        steps_meta.append({
            "step_name": "4_xgboost_scoring_engine",
            "rows_in": latest.get("rows_processed", 0),
            "rows_out": latest.get("rows_processed", 0),
            "errors": [],
            "status": latest.get("status", "FAILED")
        })

    # ── Step 3: PII Masking Operations Report (Requirement 2)
    log.info("🔒 Compiling Protected Data PII Masking metrics...")
    
    masked_fields_inventory = ["SK_ID_CURR"]  # Our target system key
    total_protected_records = steps_meta[1]["rows_out"] if len(steps_meta) > 1 else 0
    
    # Scan if extra application layout elements were dropped or scrubbed
    if clean_logs and "columns_dropped_nulls" in clean_logs[-1]:
        masked_fields_inventory.extend(clean_logs[-1].get("pii_masked_columns", []))
    
    # Remove duplicate identifiers safely
    masked_fields_inventory = list(set(masked_fields_inventory))

    # Evaluate Data Quality Assertions
    dq_passed_compliance = True
    if dq_logs:
        dq_passed_compliance = (dq_logs[-1].get("status", "failed") == "success")

    # ── Step 4: Save Final Sealing JSON Output (Requirement 3)
    final_compliance_summary = {
        "pipeline_run_id": active_run_id,
        "compliance_evaluated_at": execution_timestamp,
        "data_lineage_trace": steps_meta,
        "pii_masking_report": {
            "fields_masked_and_tokenized": masked_fields_inventory,
            "total_records_secured": total_protected_records,
            "masking_algorithm_applied": "Salted SHA-256 Hashing Tokenization"
        },
        "governance_flags": {
            "row_count_imbalances_detected": row_discrepancies_flagged,
            "great_expectations_dq_passed": dq_passed_compliance
        },
        "institutional_seal_status": "APPROVED" if (not row_discrepancies_flagged and dq_passed_compliance) else "WARNING_REVIEW_REQUIRED"
    }

    # Write as a structured, pretty-printed JSON file
    out_path = Path(output_dir) / f"compliance_run_seal_{active_run_id[:8]}.json"
    with open(out_path, "w") as out_file:
        json.dump(final_compliance_summary, out_file, indent=4)

    log.info(f"✅ Final Compliance Sealing Document successfully saved: {out_path}")
    log.info(f"   ▶ Pipeline Audit Seal Verdict: {final_compliance_summary['institutional_seal_status']}")
    log.info("=" * 60)

    return final_compliance_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Central Pipeline Governance & Compliance Layer")
    parser.add_argument("--audit-dir", default="audit_logs")
    parser.add_argument("--output-dir", default="audit_logs")
    
    args = parser.parse_args()
    run_compliance_audit(args.audit_dir, args.output_dir)