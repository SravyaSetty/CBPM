import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import json

st.set_page_config(page_title="KPI Dashboard", layout="wide")

st.title("📊 CBPM KPI Dashboard")

# Load prediction log
log_path = Path("logs/prediction_log.jsonl")
if not log_path.exists():
    st.error("No prediction log found. Run predictions first.")
    st.stop()

# Parse log
records = []
with open(log_path, "r") as f:
    for line in f:
        try:
            records.append(json.loads(line))
        except:
            continue

if not records:
    st.warning("No valid predictions in log.")
    st.stop()

df = pd.DataFrame(records)

# ===== KPI 1: Health Indicator Gauge =====
st.subheader("🩺 Health Indicator")

latest = df.iloc[-1]
health_kpi = latest.get("kpis", {}).get("health_indicator", {})
health_value = health_kpi.get("health_index", 0)
health_state = health_kpi.get("state", "Unknown")
health_color = health_kpi.get("color", "gray")

# Gauge chart
fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number+delta",
    value=health_value,
    title={"text": f"Health Index<br><sub>{health_state}</sub>"},
    delta={"reference": 80},
    gauge={
        "axis": {"range": [0, 100]},
        "bar": {"color": health_color},
        "steps": [
            {"range": [0, 50], "color": "rgba(255,0,0,0.2)"},
            {"range": [50, 80], "color": "rgba(255,165,0,0.2)"},
            {"range": [80, 100], "color": "rgba(0,255,0,0.2)"}
        ],
        "threshold": {
            "line": {"color": "red", "width": 4},
            "thickness": 0.75,
            "value": 50
        }
    }
))

st.plotly_chart(fig_gauge, use_container_width=True)

# ===== KPI 4: Rolling Anomaly Rate =====
st.subheader("📈 Rolling Anomaly Rate")

if "kpis" in df.columns and df["kpis"].apply(lambda x: "rolling_anomaly_rate" in x if isinstance(x, dict) else False).any():
    df["anomaly_rate"] = df["kpis"].apply(lambda x: x.get("rolling_anomaly_rate", {}).get("anomaly_rate_pct", 0) if isinstance(x, dict) else 0)
    
    fig_rate = go.Figure()
    fig_rate.add_trace(go.Scatter(
        y=df["anomaly_rate"],
        mode="lines",
        name="Anomaly Rate %",
        line=dict(color="orange", width=2)
    ))
    
    fig_rate.update_layout(
        xaxis_title="Prediction Index",
        yaxis_title="Anomaly Rate (%)",
        hovermode="x unified"
    )
    
    st.plotly_chart(fig_rate, use_container_width=True)

# ===== Add more KPI panels as needed =====
# - Degradation slope
# - Feature drift
# - Fault classification stability
# - etc.

st.caption("KPI Dashboard updated in real-time from prediction_log.jsonl")
