"""
app.py — Streamlit UI Monitoring Dashboard
Credit Risk Pipeline

Renders a live executive interface for portfolio governance:
1. Data Quality validation status check badges.
2. Dynamic Risk Score probability distribution histograms.
3. Interactive, filterable High-Risk Applicant Audit Tables.
4. Integrated line-by-line Pipeline Audit Log file viewer.
"""

import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from sqlalchemy import create_engine

# ─────────────────────────────────────────────
# 🏢 Page Configuration & Styling
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeoStats Credit Risk Portal",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Credit Risk Production Governance & Portal")
st.markdown("### Underwriting Risk Analytics & Medallion Pipeline Observability")
st.hr()

# ─────────────────────────────────────────────
# 🗄️ Database Connection & Data Loader
# ─────────────────────────────────────────────
@st.cache_data
def load_scored_data_from_postgres():
    """Dynamically reads the latest XGBoost model scoring outputs from the warehouse."""
    db_conn_str = "postgresql://neostats_admin:password123@host.docker.internal:5432/financial_dw"
    try:
        engine = create_engine(db_conn_str)
        # Pull the complete scored core analytics table
        query = "SELECT * FROM fct_credit_risk_predictions"
        df = pd.read_sql(query, con=engine)
        return df
    except Exception as e:
        # Fallback to local Parquet backup if database container is unreachable during standalone testing
        backup_path = Path("data/gold/scored_predictions.parquet")
        if backup_path.exists():
            return pd.read_parquet(backup_path)
        return None

df = load_scored_data_from_postgres()

if df is None:
    st.error("❌ Critical Error: Unable to locate scored pipeline results. Ensure your Airflow DAG or 'model.py' scoring engine has run and committed records to Postgres.")
    st.stop()

# ─────────────────────────────────────────────
# 🔍 Helper Functions: Audit Logs Parser
# ─────────────────────────────────────────────
def get_latest_audit_record(log_name: str) -> dict:
    """Reads the final row from a JSONL log tracking file."""
    log_path = Path("audit_logs") / log_name
    if not log_path.exists():
        return {}
    with open(log_path, "r") as f:
        lines = f.readlines()
        if lines:
            return json.loads(lines[-1].strip())
    return {}

# Pull current execution metrics summaries
dq_log_summary = get_latest_audit_record("data_quality_audit.jsonl")
compliance_log_summary = get_latest_audit_record("compliance_audit.jsonl")

# ─────────────────────────────────────────────
# 🥇 Header Badges & Operational Metrics
# ─────────────────────────────────────────────
col_badge1, col_badge2, col_badge3, col_badge4 = st.columns([1.5, 1, 1, 1.5])

with col_badge1:
    # Requirement: Data Quality Pass/Fail Badges via Great Expectations
    dq_status = dq_log_summary.get("status", "UNKNOWN").upper()
    if dq_status == "SUCCESS":
        st.success(f"● DATA QUALITY: PASSED ({dq_log_summary.get('expectations_passed', 0)}/{dq_log_summary.get('expectations_evaluated', 0)} checks)")
    elif dq_status == "FAILED":
        st.error("🚨 DATA QUALITY: FAILED ANOMALY ALERT")
    else:
        st.warning("⚠️ DATA QUALITY: NO ACTIVE RUN TRACKS FOUND")

with col_badge2:
    active_run_id = df["_pipeline_run_id"].iloc[0][:8] if "_pipeline_run_id" in df.columns else "N/A"
    st.metric(label="Pipeline Batch ID", value=active_run_id)

with col_badge3:
    st.metric(label="Total Scored Portfolio Size", value=f"{len(df):,}")

with col_badge4:
    high_risk_volume = len(df[df["risk_band"] == "HIGH RISK"])
    high_risk_ratio = (high_risk_volume / len(df) * 100) if len(df) > 0 else 0.0
    st.metric(label="High Risk Breach Ratio", value=f"{high_risk_ratio:.2f}%", delta=f"{high_risk_volume:,} Accts", delta_color="inverse")

st.hr()

# ─────────────────────────────────────────────
# 📊 Risk Score Distribution Histogram Section
# ─────────────────────────────────────────────
st.subheader("📈 XGBoost Predicted Probability of Default Distribution")
st.markdown("This histogram tracks default concentrations. Spikes near 0.0 signify highly solvent applicants; shifts to the right denote systemic baseline credit risk degradation.")

# Construct an optimized numpy frequency mapping histogram array for Streamlit native charts
counts, bins = np.histogram(df["probability_of_default"], bins=20, range=(0.0, 1.0))
hist_df = pd.DataFrame({
    "Probability Score Range": [f"{bins[i]:.2f} - {bins[i+1]:.2f}" for i in range(len(bins)-1)],
    "Total Applicant Volume": counts
})

st.bar_chart(data=hist_df, x="Probability Score Range", y="Total Applicant Volume", use_container_width=True)

st.hr()

# ─────────────────────────────────────────────
# 🕵️ Filterable High-Risk Applicant Data Table
# ─────────────────────────────────────────────
st.subheader("🔍 High-Risk Underwriting Audit Queue")
st.markdown("Displays records flagged as **HIGH RISK** ($\ge 65\%$ Default Probability). Use the sidebar or inline controls to slice the queue by contract metadata types.")

# Isolate the core high risk subset array
high_risk_master = df[df["risk_band"] == "HIGH RISK"].copy()

# Add inline selector sorting capabilities
col_f1, col_f2 = st.columns(2)
with col_f1:
    selected_contracts = st.multiselect(
        "Filter Queue by Loan Contract Type:",
        options=high_risk_master["NAME_CONTRACT_TYPE"].unique(),
        default=high_risk_master["NAME_CONTRACT_TYPE"].unique()
    )
with col_f2:
    selected_genders = st.multiselect(
        "Filter Queue by Gender Profile ID:",
        options=high_risk_master["CODE_GENDER"].unique(),
        default=high_risk_master["CODE_GENDER"].unique()
    )

# Apply runtime dataframe filtration logic
filtered_high_risk = high_risk_master[
    (high_risk_master["NAME_CONTRACT_TYPE"].isin(selected_contracts)) &
    (high_risk_master["CODE_GENDER"].isin(selected_genders))
]

# Display Columns Inventory
display_schema = [
    "masked_client_id", "NAME_CONTRACT_TYPE", "CODE_GENDER", 
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "CREDIT_INCOME_RATIO", 
    "employment_length_bucket", "probability_of_default"
]

st.dataframe(
    filtered_high_risk[display_schema].sort_values(by="probability_of_default", ascending=False),
    use_container_width=True,
    hide_index=True
)

st.hr()

# ─────────────────────────────────────────────
# 📑 Centralized Audit Log File Viewer
# ─────────────────────────────────────────────
st.subheader("📁 Central Pipeline Audit Logs Monitor")
st.markdown("Allows operators to select and view raw log tracks across the entire data engineering ingestion lifecycle:")

log_selection = st.selectbox(
    "Select Target Pipeline Audit Trail component to examine:",
    options=[
        "ingestion_audit.jsonl (Bronze Ingestion logs)",
        "compliance_audit.jsonl (Silver Cleansing logs)",
        "gold_feature_audit.jsonl (Gold Feature Store logs)",
        "scoring_model_audit.jsonl (XGBoost Prediction logs)",
        "data_quality_audit.jsonl (Great Expectations logs)"
    ]
)

target_file_name = log_selection.split(" ")[0]
target_log_path = Path("audit_logs") / target_file_name

if target_log_path.exists():
    with open(target_log_path, "r") as f:
        log_lines = f.readlines()
    
    # Reverse order to display the newest runs at the top of the viewport
    log_lines.reverse()
    
    # Render inside an isolated text box layout wrapper to simulate terminal scroll outputs
    st.text_area(
        label=f"Viewing logs inside: {target_file_name} (Newest executions listed first)",
        value="".join(log_lines),
        height=250
    )
else:
    st.info(f"Log file '{target_file_name}' is currently empty or waiting for initial pipeline executions.")