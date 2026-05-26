"""
ingest.py — Bronze Layer
Credit Risk Pipeline

Reads raw Home Credit CSV files, validates structure,
attaches pipeline metadata, and saves as Parquet to the Bronze layer.

Usage:
    python ingest.py --source data/raw/application_train.csv
    python ingest.py --source data/raw/application_train.csv --output data/bronze
"""

import os
import uuid
import hashlib
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ingest")


# ─────────────────────────────────────────────
# Config — expected columns and dtypes
# ─────────────────────────────────────────────

# Minimum required columns (pipeline will fail fast if missing)
REQUIRED_COLUMNS = [
    "SK_ID_CURR",
    "TARGET",
    "AMT_CREDIT",
    "AMT_INCOME_TOTAL",
    "AMT_ANNUITY",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_FAM_MEMBERS",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "REGION_POPULATION_RELATIVE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

# Expected dtype categories (used in validation report, not hard enforcement)
EXPECTED_DTYPES = {
    "SK_ID_CURR": "int",
    "TARGET": "int",
    "AMT_CREDIT": "float",
    "AMT_INCOME_TOTAL": "float",
    "AMT_ANNUITY": "float",
    "DAYS_BIRTH": "int",
    "DAYS_EMPLOYED": "int",
}

# Fields to hash for a lightweight row fingerprint (dedup use case)
FINGERPRINT_FIELDS = ["SK_ID_CURR", "AMT_CREDIT", "AMT_INCOME_TOTAL", "DAYS_BIRTH"]


# ─────────────────────────────────────────────
# Core functions
# ─────────────────────────────────────────────

def generate_run_id() -> str:
    """Generate a unique pipeline run ID for lineage tracking."""
    return str(uuid.uuid4())


def compute_file_checksum(filepath: str) -> str:
    """MD5 checksum of the source file — detects re-ingestion of same file."""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def load_csv(filepath: str, nrows: int = None) -> pd.DataFrame:
    """
    Load raw CSV with safe dtypes.
    nrows is useful for quick local testing without full dataset.
    """
    log.info(f"Loading CSV: {filepath}")
    df = pd.read_csv(
        filepath,
        nrows=nrows,
        low_memory=False,       # avoids mixed-type warnings on large files
        encoding="utf-8",
    )
    log.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def validate_schema(df: pd.DataFrame) -> dict:
    """
    Check required columns are present.
    Returns a validation report dict (logged and saved to metadata).
    """
    present = set(df.columns)
    required = set(REQUIRED_COLUMNS)
    missing = sorted(required - present)
    extra = sorted(present - required)

    report = {
        "total_columns": len(df.columns),
        "required_columns_present": len(required - set(missing)),
        "missing_required_columns": missing,
        "extra_columns": extra,
        "passed": len(missing) == 0,
    }

    if missing:
        log.error(f"Schema validation FAILED — missing columns: {missing}")
        raise ValueError(f"Missing required columns: {missing}")

    log.info(f"Schema validation PASSED — {len(df.columns)} columns present")
    if extra:
        log.info(f"Extra columns (will be retained in Bronze): {extra[:10]}{'...' if len(extra)>10 else ''}")

    return report


def profile_nulls(df: pd.DataFrame) -> dict:
    """
    Compute null counts per column. Stored in metadata for downstream awareness.
    No data is dropped here — Bronze keeps everything raw.
    """
    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df) * 100).round(2)

    high_null_cols = null_pct[null_pct > 50].to_dict()
    if high_null_cols:
        log.warning(f"High-null columns (>50%) — will be flagged: {list(high_null_cols.keys())[:5]}")

    return {
        "total_null_cells": int(null_counts.sum()),
        "columns_with_any_null": int((null_counts > 0).sum()),
        "high_null_columns_gt50pct": high_null_cols,
    }


def attach_metadata(df: pd.DataFrame, run_id: str, source_file: str) -> pd.DataFrame:
    """
    Attach pipeline metadata columns to every row.
    These columns enable lineage tracing across Bronze → Silver → Gold.
    """
    now = datetime.now(timezone.utc).isoformat()

    df = df.copy()
    df["_pipeline_run_id"]   = run_id          # ties this batch to one DAG run
    df["_ingested_at"]       = now             # UTC timestamp of ingestion
    df["_source_file"]       = Path(source_file).name  # original filename
    df["_bronze_layer"]      = True            # flag for layer identification

    # Lightweight row fingerprint for dedup detection in later runs
    df["_row_fingerprint"] = (
        df[FINGERPRINT_FIELDS]
        .astype(str)
        .apply(lambda row: hashlib.md5("".join(row).encode()).hexdigest(), axis=1)
    )

    log.info("Metadata columns attached: _pipeline_run_id, _ingested_at, _source_file, _row_fingerprint")
    return df


def save_parquet(df: pd.DataFrame, output_dir: str, run_id: str) -> str:
    """
    Save DataFrame as partitioned Parquet to the Bronze output directory.
    Partitioned by ingestion date for efficient downstream querying.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    partition_dir = Path(output_dir) / f"ingestion_date={today}"
    partition_dir.mkdir(parents=True, exist_ok=True)

    # Filename includes run_id for uniqueness across multiple daily runs
    output_path = partition_dir / f"application_train_{run_id[:8]}.parquet"

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        str(output_path),
        compression="snappy",        # fast read, good compression ratio
        row_group_size=100_000,      # optimised for typical credit dataset size
    )

    size_mb = output_path.stat().st_size / (1024 ** 2)
    log.info(f"Parquet written: {output_path} ({size_mb:.2f} MB)")
    return str(output_path)


def write_audit_log(log_dir: str, metadata: dict) -> None:
    """
    Append a JSON audit record to the pipeline audit log.
    One record per ingestion run — consumed by the compliance layer.
    """
    import json

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "ingestion_audit.jsonl"

    with open(log_path, "a") as f:
        f.write(json.dumps(metadata) + "\n")

    log.info(f"Audit record written: {log_path}")


# ─────────────────────────────────────────────
# Main orchestrator
# ─────────────────────────────────────────────

def run_ingestion(
    source_path: str,
    output_dir: str = "data/bronze",
    audit_log_dir: str = "audit_logs",
    nrows: int = None,
) -> dict:
    """
    Full Bronze ingestion flow.
    Returns a summary dict (used by Airflow XCom or next step).
    """
    run_id = generate_run_id()
    started_at = datetime.now(timezone.utc).isoformat()

    log.info("=" * 60)
    log.info(f"INGESTION START  run_id={run_id}")
    log.info(f"Source          : {source_path}")
    log.info(f"Output dir      : {output_dir}")
    log.info("=" * 60)

    # ── Step 1: Checksum source file
    checksum = compute_file_checksum(source_path)
    log.info(f"Source checksum (MD5): {checksum}")

    # ── Step 2: Load raw CSV
    df = load_csv(source_path, nrows=nrows)

    # ── Step 3: Schema validation (fails fast on missing required cols)
    schema_report = validate_schema(df)

    # ── Step 4: Null profiling (Bronze keeps all data — just records nulls)
    null_report = profile_nulls(df)

    # ── Step 5: Attach pipeline metadata columns
    df = attach_metadata(df, run_id, source_path)

    # ── Step 6: Save as Parquet (partitioned by date)
    output_path = save_parquet(df, output_dir, run_id)

    finished_at = datetime.now(timezone.utc).isoformat()

    # ── Step 7: Build audit record
    audit_record = {
        "run_id": run_id,
        "step": "ingest",
        "source_file": source_path,
        "source_checksum_md5": checksum,
        "output_path": output_path,
        "rows_in": len(df),
        "rows_out": len(df),
        "columns_total": len(df.columns),
        "started_at": started_at,
        "finished_at": finished_at,
        "schema_validation": schema_report,
        "null_profile": null_report,
        "status": "success",
    }

    write_audit_log(audit_log_dir, audit_record)

    log.info("=" * 60)
    log.info(f"INGESTION COMPLETE  rows={len(df):,}  output={output_path}")
    log.info("=" * 60)

    return audit_record


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bronze layer ingestion — Credit Risk Pipeline")
    parser.add_argument(
        "--source",
        required=True,
        help="Path to raw CSV (e.g. data/raw/application_train.csv)",
    )
    parser.add_argument(
        "--output",
        default="data/bronze",
        help="Bronze output directory (default: data/bronze)",
    )
    parser.add_argument(
        "--audit-log-dir",
        default="audit_logs",
        help="Directory for audit JSONL logs (default: audit_logs)",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Limit rows loaded (useful for testing, e.g. --nrows 10000)",
    )

    args = parser.parse_args()

    result = run_ingestion(
        source_path=args.source,
        output_dir=args.output,
        audit_log_dir=args.audit_log_dir,
        nrows=args.nrows,
    )

    # Print summary to stdout for Airflow XCom pickup
    import json
    print(json.dumps(result, indent=2))
