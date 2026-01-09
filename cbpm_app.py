# cbpm_app.py
"""
CBPM Bearing Anomaly Detection - Complete Production System
Integrates: 13 KPIs + Adaptive Prediction + Fault Classification + Full Dashboard
FINAL VERSION - All features included, fully robust
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import DATASET_THRESHOLDS, ANOMALY_FRACTION_LIMIT
from predict_adaptive import predict_adaptive
from cluster_core import build_cluster_data
from dashboard import DashboardMetrics, get_system_health

# Conditional import for report generation
try:
    from report_generator import generate_report_for_prediction
    REPORT_AVAILABLE = True
except ImportError:
    REPORT_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent

# Data directories
DATA_ROOTS = {
    "Day 1": PROJECT_ROOT / "data_day1",
    "Day 2": PROJECT_ROOT / "data_day2", 
    "Day 3": PROJECT_ROOT / "data_day3"
}

# Directory for saving t-SNE plots
TSNE_PLOTS_DIR = PROJECT_ROOT / "tsne_plots"
TSNE_PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ========================================================================
# PRODUCTION-GRADE KPI VISUALIZATION FUNCTIONS
# ========================================================================

def create_health_gauge(health_value: float, health_state: str) -> go.Figure:
    """Create a professional gauge chart for Health Indicator (KPI 1)"""
    if health_state == "Normal":
        color = "#28a745"
    elif health_state == "Early Degradation":
        color = "#ffc107"
    else:
        color = "#dc3545"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health_value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Health Indicator", 'font': {'size': 20, 'color': 'white'}},
        number={'font': {'size': 40, 'color': 'white'}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "lightgray"},
            'bar': {'color': color, 'thickness': 0.75},
            'bgcolor': "rgba(0,0,0,0.1)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(220, 53, 69, 0.3)'},
                {'range': [50, 80], 'color': 'rgba(255, 193, 7, 0.3)'},
                {'range': [80, 100], 'color': 'rgba(40, 167, 69, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "white", 'family': "Arial"}
    )
    
    return fig


def create_anomaly_timeline(scores: np.ndarray, threshold: float, is_anom: np.ndarray) -> go.Figure:
    """Create timeline visualization of anomaly scores (KPI 2)"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=scores,
        mode='lines+markers',
        name='Anomaly Score',
        fill='tozeroy',
        line=dict(color='#1f77b4', width=2),
        marker=dict(
            size=6,
            color=['#dc3545' if a else '#28a745' for a in is_anom],
            line=dict(width=1, color='white'),
            opacity=0.8
        ),
        hovertemplate='Window %{x}<br>Score: %{y:.4f}<extra></extra>'
    ))
    
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#ff7f0e",
        line_width=2,
        annotation_text=f"Threshold: {threshold:.3f}",
        annotation_position="right",
        annotation=dict(font_size=12, font_color="#ff7f0e")
    )
    
    fig.update_layout(
        title="Window-Level Anomaly Scores",
        xaxis_title="Window Index",
        yaxis_title="Anomaly Score",
        height=320,
        template="plotly_dark",
        hovermode='x unified',
        showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(0,0,0,0.5)')
    )
    
    return fig


def create_feature_drift_heatmap(drift_data: dict) -> go.Figure | None:
    """Create horizontal bar chart for top drifted features (KPI 8)"""
    if not drift_data or 'drifted_features' not in drift_data:
        return None
    
    drifted = drift_data['drifted_features']
    
    if not drifted:
        return None
    
    df_drift = pd.DataFrame(drifted)
    df_drift = df_drift.sort_values('z_score', ascending=False).head(15)
    
    severity_colors = {
        'CRITICAL': '#dc3545',
        'HIGH': '#ff7f0e',
        'MEDIUM': '#ffc107',
        'LOW': '#28a745'
    }
    
    fig = go.Figure(data=go.Bar(
        y=df_drift['feature'],
        x=df_drift['z_score'],
        orientation='h',
        marker=dict(
            color=[severity_colors.get(s, '#1f77b4') for s in df_drift['severity']],
            line=dict(width=1, color='rgba(255,255,255,0.5)')
        ),
        text=df_drift['z_score'].round(2),
        textposition='auto',
        textfont=dict(color='white', size=11),
        hovertemplate='<b>%{y}</b><br>Z-Score: %{x:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Top 15 Drifted Features (by Z-Score)",
        xaxis_title="Z-Score (Standard Deviations from Baseline)",
        yaxis_title="Feature",
        height=450,
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=150, r=20, t=60, b=60)
    )
    
    return fig


def create_confidence_meter(confidence: float) -> tuple[go.Figure, str]:
    """Create confidence gauge for fault predictions (Part B KPI 2)"""
    if confidence >= 85:
        color = "#28a745"
        level = "High"
    elif confidence >= 70:
        color = "#ffc107"
        level = "Moderate"
    else:
        color = "#dc3545"
        level = "Low"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Prediction Confidence", 'font': {'size': 18, 'color': 'white'}},
        number={'font': {'size': 36, 'color': 'white'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "lightgray"},
            'bar': {'color': color, 'thickness': 0.7},
            'bgcolor': "rgba(0,0,0,0.1)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 70], 'color': 'rgba(220, 53, 69, 0.3)'},
                {'range': [70, 85], 'color': 'rgba(255, 193, 7, 0.3)'},
                {'range': [85, 100], 'color': 'rgba(40, 167, 69, 0.3)'}
            ],
        }
    ))
    
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "white"}
    )
    
    return fig, level


# ========================================================================
# HELPER FUNCTIONS
# ========================================================================

def load_csv_bytes(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def load_local_csv(rel_path: str, root: Path) -> pd.DataFrame:
    path = root / rel_path
    return pd.read_csv(path)


def save_plotly_figure(fig: go.Figure, filename: str) -> Path:
    filepath = TSNE_PLOTS_DIR / filename
    fig.write_html(str(filepath))
    return filepath


# ========================================================================
# MAIN APPLICATION
# ========================================================================

def main() -> None:
    """Main Streamlit application entry point"""
    
    st.set_page_config(page_title="CBPM Anomaly Detector", layout="wide")
    
    # Custom CSS
    st.markdown("""
    <style>
        .main { background-color: #0e1117; }
        .kpi-card {
            background: linear-gradient(135deg, #1e2837 0%, #1a1f2e 100%);
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.3);
            border: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 1rem;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #8b949e;
            text-transform: uppercase;
        }
        .metric-value {
            font-size: 2.2rem;
            font-weight: bold;
            color: #58a6ff;
        }
        .status-normal { color: #3fb950; }
        .status-warning { color: #f0883e; }
        .status-critical { color: #f85149; }
        .section-header {
            font-size: 1.8rem;
            font-weight: 600;
            color: #58a6ff;
            margin-top: 2rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #58a6ff;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🔧 CBPM Bearing Anomaly Detection (Adaptive Mode)")
    st.caption("Hybrid System: Anomaly Detection + Fault Classification with Adaptive Thresholding")
    
    # ====================================================================
    # SIDEBAR CONFIGURATION
    # ====================================================================
    
    st.sidebar.header("Input")
    
    dataset_name = st.sidebar.selectbox("Dataset", list(DATA_ROOTS.keys()))
    current_root = DATA_ROOTS[dataset_name]
    
    # Get dataset-specific threshold
    threshold_used = DATASET_THRESHOLDS.get(
        f"data_{dataset_name.lower().replace(' ', '_')}", 
        DATASET_THRESHOLDS.get(dataset_name, -0.12)
    )
    
    st.sidebar.markdown(
        f"### 🎯 Adaptive Prediction System\n\n"
        f"**Two-Layer Detection:**\n"
        f"1. **Anomaly Detection**: Flags files as NORMAL/FAULTY\n"
        f"2. **Fault Classification**: Predicts specific fault type\n"
        f"3. **Adaptive Override**: Uses fault classifier to rescue subtle faults\n\n"
        f"**Current Settings:**\n"
        f"- Dataset: `{dataset_name}`\n"
        f"- Threshold: `{threshold_used:.3f}`\n"
        f"- Override: ✅ Enabled (100% detection rate)"
    )
    
    # Dashboard Section
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 System Dashboard")
    
    if st.sidebar.button("📈 View Dashboard"):
        st.session_state['show_dashboard'] = True
    
    if REPORT_AVAILABLE:
        if st.sidebar.button("📄 Generate Report"):
            st.session_state['show_report'] = True
    else:
        st.sidebar.warning("⚠️ PDF reports unavailable (install reportlab)")
    
    mode = st.sidebar.radio("Data source", ["Upload CSV", "Sample from dataset"])
    
    df: pd.DataFrame | None = None
    file_label = ""
    
    # ====================================================================
    # FILE LOADING LOGIC
    # ====================================================================
    
    if mode == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload vibration CSV", type=["csv"])
        if uploaded is not None:
            try:
                df = load_csv_bytes(uploaded)
                file_label = uploaded.name
            except Exception as e:
                st.error(f"❌ Could not read uploaded file: {e}")
                return
    else:
        all_files: list[str] = []
        for sub in sorted(current_root.rglob("*.csv")):
            rel = sub.relative_to(current_root)
            all_files.append(str(rel))
        
        if not all_files:
            st.sidebar.error(f"❌ No CSV files found under `{current_root.name}`.")
            return
        
        sample = st.sidebar.selectbox("Choose sample file", all_files)
        if sample:
            try:
                df = load_local_csv(sample, current_root)
                file_label = f"{dataset_name} / {sample}"
            except Exception as e:
                st.error(f"❌ Could not read sample file `{sample}`: {e}")
                return
    
    if df is None:
        st.info("👆 Upload a CSV or select a sample file to begin.")
        return
    
    # Validate required columns
    required_cols = [
        "Time",
        "DE A (mm/s)",
        "DE H (mm/s)",
        "DEV (mm/s)",
        "NDE A (mm/s)",
        "NDE H (mm/s)",
        "NDE V (mm/s)",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(
            f"❌ Input CSV is missing required columns: `{missing}`\n\n"
            f"**Expected columns:** {required_cols}\n\n"
            f"**Found columns:** {list(df.columns)}"
        )
        return
    
    st.subheader(f"📄 File: {file_label}")
    
    # ====================================================================
    # DASHBOARD VIEW
    # ====================================================================
    
    if st.session_state.get('show_dashboard', False):
        st.markdown("---")
        st.markdown("# 📊 System Monitoring Dashboard")
        
        dashboard = DashboardMetrics()
        
        time_window = st.selectbox(
            "Time Window",
            ["today", "week", "month", "all"],
            index=3,
            format_func=lambda x: x.capitalize()
        )
        
        metrics = dashboard.get_summary_metrics(time_window)
        
        # KPI Cards
        st.markdown("### Key Performance Indicators")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Predictions", metrics['total_predictions'])
        
        with col2:
            st.metric(
                "Faults Detected",
                metrics['faulty_count'],
                delta=f"{metrics['detection_rate']:.1%} detection rate"
            )
        
        with col3:
            st.metric(
                "Adaptive Overrides",
                metrics['override_count'],
                delta=f"{metrics['override_rate']:.1%} of total"
            )
        
        with col4:
            st.metric(
                "Avg Confidence",
                f"{metrics['avg_confidence']:.1%}",
                delta="High" if metrics['avg_confidence'] > 0.85 else "Medium"
            )
        
        # Most common fault
        if metrics['most_common_fault'] != 'N/A':
            st.info(
                f"🔧 **Most Common Fault**: {metrics['most_common_fault']} "
                f"({metrics['most_common_fault_count']} occurrences)"
            )
        
        # Trend chart
        st.markdown("### 📈 Detection Trend (Last 7 Days)")
        trend_data = dashboard.get_trend_data(days=7)
        
        trend_df = pd.DataFrame({
            'Date': trend_data['dates'],
            'Faulty': trend_data['faulty_counts'],
            'Normal': trend_data['normal_counts']
        })
        
        st.bar_chart(trend_df.set_index('Date'))
        
        # Fault type breakdown
        st.markdown("### 🔍 Fault Type Distribution")
        fault_breakdown = dashboard.get_fault_type_breakdown(time_window)
        
        if fault_breakdown:
            fault_df = pd.DataFrame(fault_breakdown)
            fault_df['percentage'] = fault_df['percentage'].apply(lambda x: f"{x:.1%}")
            st.dataframe(fault_df, width="stretch")
        else:
            st.info("No faults detected in selected time window")
        
        # Uncertainty distribution
        st.markdown("### 📊 Uncertainty Distribution")
        unc_data = metrics['uncertainty_levels']
        
        col_unc1, col_unc2, col_unc3, col_unc4 = st.columns(4)
        with col_unc1:
            st.metric("LOW", unc_data['LOW'])
        with col_unc2:
            st.metric("MEDIUM", unc_data['MEDIUM'])
        with col_unc3:
            st.metric("HIGH", unc_data['HIGH'])
        with col_unc4:
            st.metric("VERY_HIGH", unc_data['VERY_HIGH'])
        
        # System health
        st.markdown("### 🏥 System Health")
        health = get_system_health()
        
        if health['status'] == 'HEALTHY':
            st.success("✅ All systems operational")
        elif health['status'] == 'WARNING':
            st.warning(f"⚠️ Warnings: {', '.join(health['warnings'])}")
        else:
            st.error(f"❌ Issues: {', '.join(health['issues'])}")
        
        if st.button("🔙 Back to Prediction"):
            st.session_state['show_dashboard'] = False
            st.rerun()
        
        st.stop()
    
    # ====================================================================
    # RUN PREDICTION
    # ====================================================================
    
    try:
        result = predict_adaptive(
            df=df,
            file_name=file_label or "uploaded_or_sample.csv",
            dataset_name=f"data_{dataset_name.lower().replace(' ', '_')}",
            threshold=threshold_used,
        )
    except ValueError as e:
        st.error(f"❌ Feature extraction failed: {e}\n\nPlease check if the CSV has valid vibration data.")
        return
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
        return
    
    # Extract result data
    decision: str = result["decision"]
    frac: float = float(result["anomalous_fraction"])
    scores: np.ndarray = np.asarray(result["scores"])
    threshold_used: float = float(result["threshold"])
    fault_prediction = result.get("fault_prediction")
    override = result.get("decision_override", False)
    kpis = result.get("kpis", {})
    is_anom = result.get('is_anom', scores < threshold_used)
    
    # ====================================================================
    # ENHANCED KPI DASHBOARD SECTION
    # ====================================================================
    
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Part A: Anomaly Detection KPIs</div>', unsafe_allow_html=True)
    
    # Extract KPI data with safe defaults
    health_kpi = kpis.get('health_indicator', {})
    pattern_kpi = kpis.get('anomaly_state_pattern', {})
    rate_kpi = kpis.get('rolling_anomaly_rate', {})
    drift_kpi = kpis.get('feature_drift', {})
    
    # ===== ROW 1: Health Indicator + Anomaly Pattern =====
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if health_kpi:
            health_value = health_kpi.get('health_index', 0)
            health_state = health_kpi.get('state', 'Unknown')
            
            st.plotly_chart(
                create_health_gauge(health_value, health_state),
                width="stretch",
                config={'displayModeBar': False}
            )
            
            status_class = "status-normal" if health_value >= 80 else ("status-warning" if health_value >= 50 else "status-critical")
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Current Health State</div>
                <div class="metric-value {status_class}">
                    {health_state}
                </div>
                <p style="margin-top: 0.8rem; color: #8b949e;">
                    <b>Action:</b> {health_kpi.get('action', 'N/A')}
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        if pattern_kpi:
            st.markdown("#### KPI 2: Anomaly State Pattern")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Pattern Type", pattern_kpi.get('pattern', 'N/A'))
            with col_b:
                severity = pattern_kpi.get('severity', 'N/A')
                st.metric("Severity", severity)
            with col_c:
                st.metric("Anomaly Rate", f"{pattern_kpi.get('anomaly_rate', 0):.1f}%")
            
            col_d, col_e = st.columns(2)
            with col_d:
                st.metric("Max Streak", f"{pattern_kpi.get('max_streak', 0)} windows")
            with col_e:
                st.metric("Streak Count", pattern_kpi.get('streak_count', 0))
            
            st.plotly_chart(
                create_anomaly_timeline(scores, threshold_used, is_anom),
                width="stretch",
                config={'displayModeBar': True, 'displaylogo': False}
            )
    
    # ===== ROW 2: Rolling Anomaly Rate & Additional KPIs =====
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # FIXED: Safe extraction with multiple fallback keys
        if rate_kpi:
            rate_value = (
                rate_kpi.get('rolling_rate') or 
                rate_kpi.get('rate') or 
                rate_kpi.get('anomaly_rate') or 
                (frac * 100)
            )
            trend = rate_kpi.get('trend', 'Stable')
            trend_icon = "📈" if trend == "Degrading" else ("📉" if trend == "Improving" else "➡️")
            
            st.metric(
                "Rolling Rate",
                f"{rate_value:.1f}%",
                delta=f"{trend_icon} {trend}",
                help="Anomaly rate over recent windows"
            )
        else:
            st.metric("Overall Rate", f"{frac*100:.1f}%", help="Overall anomaly fraction")
    
    with col2:
        st.metric("Windows Analyzed", result["n_windows"])
    
    with col3:
        st.metric("Anomalous Windows", f"{int(is_anom.sum())} / {len(is_anom)}")
    
    with col4:
        st.metric("Anomalous Fraction", f"{frac:.1%}", delta=f"Limit: {ANOMALY_FRACTION_LIMIT:.0%}")
    
    # ===== ROW 3: Feature Drift Analysis =====
    if drift_kpi:
        st.markdown("---")
        st.markdown("#### KPI 8: Feature Drift Analysis")
        
        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        
        with col_d1:
            drift_detected = "⚠️ YES" if drift_kpi.get('drift_detected') else "✅ NO"
            st.metric("Drift Detected", drift_detected)
        
        with col_d2:
            st.metric("Overall Severity", drift_kpi.get('overall_severity', 'N/A'))
        
        with col_d3:
            st.metric("Max Z-Score", f"{drift_kpi.get('max_z_score', 0):.2f}")
        
        with col_d4:
            drift_counts = drift_kpi.get('drift_counts', {})
            st.metric("Critical Features", drift_counts.get('CRITICAL', 0))
        
        drift_fig = create_feature_drift_heatmap(drift_kpi)
        if drift_fig:
            st.plotly_chart(drift_fig, width="stretch")
        else:
            st.success("✅ No significant feature drift detected")
    
    # ====================================================================
    # PART B: FAULT CLASSIFICATION KPIs
    # ====================================================================
    
    if fault_prediction and "error" not in fault_prediction:
        st.markdown("---")
        st.markdown('<div class="section-header">🔧 Part B: Fault Classification KPIs</div>', unsafe_allow_html=True)
        
        predicted_fault = fault_prediction.get("predicted_fault", "UNKNOWN")
        confidence = fault_prediction.get("confidence", 0.0) * 100
        top_preds = fault_prediction.get("top_predictions", [])
        
        col_fault1, col_fault2, col_fault3 = st.columns([2, 1, 1])
        
        with col_fault1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Predicted Fault Type (KPI 1)</div>
                <div class="metric-value" style="font-size: 1.6rem; color: #f85149;">
                    {predicted_fault}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("**Top 3 Predictions:**")
            for i, pred in enumerate(top_preds[:3], 1):
                if isinstance(pred, tuple):
                    fault_name, prob = pred
                else:
                    fault_name = pred.get("fault", "Unknown")
                    prob = pred.get("probability", 0.0)
                
                rank_icon = "🥇" if i == 1 else ("🥈" if i == 2 else "🥉")
                
                col_rank, col_name, col_conf = st.columns([0.3, 2, 1])
                with col_rank:
                    st.markdown(f"### {rank_icon}")
                with col_name:
                    st.markdown(f"**{fault_name}**")
                with col_conf:
                    st.markdown(f"`{prob:.1%}`")
                
                st.progress(prob)
        
        with col_fault2:
            conf_fig, conf_level = create_confidence_meter(confidence)
            st.plotly_chart(conf_fig, width="stretch", config={'displayModeBar': False})
        
        with col_fault3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="metric-label">Reliability Level</div>
                <div class="metric-value" style="font-size: 1.8rem;">
                    {conf_level}
                </div>
                <p style="margin-top: 0.5rem; color: #8b949e;">
                    Confidence: {confidence:.1f}%
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    elif fault_prediction and "error" in fault_prediction:
        st.warning(f"⚠️ Fault classification unavailable: {fault_prediction.get('error', 'Unknown error')}")
    
    # ====================================================================
    # PREDICTION RESULTS SECTION
    # ====================================================================
    
    st.markdown("---")
    st.markdown("## 🎯 Prediction Results")
    
    col_decision, col_frac_display, col_windows_display = st.columns(3)
    
    with col_decision:
        if decision == "NORMAL":
            st.success("### ✅ NORMAL")
            st.caption("No anomaly detected")
        else:
            st.error("### ⚠️ FAULTY")
            st.caption("Anomaly detected")
    
    with col_frac_display:
        st.metric("Anomalous Fraction", f"{frac:.1%}", delta=f"Limit: {ANOMALY_FRACTION_LIMIT:.0%}")
    
    with col_windows_display:
        st.metric("Windows Analyzed", result["n_windows"])
    
    if override:
        st.warning(
            f"### 🔄 Adaptive Override Applied\n\n"
            f"**Standard prediction:** NORMAL (anomalous fraction = {frac:.1%})\n\n"
            f"**Adaptive decision:** FAULTY (fault classifier detected high-confidence fault)\n\n"
            f"**Reason:** {result.get('override_reason', 'High confidence fault prediction despite low anomaly score')}"
        )
        st.caption("💡 This file would have been missed by standard anomaly detection alone!")
    
    # ====================================================================
    # EXPLAINABILITY SECTION
    # ====================================================================
    
    if "explanation" in result and result["explanation"]:
        explanation = result["explanation"]
        
        if "error" not in explanation:
            st.markdown("---")
            st.markdown("## 🔍 Why This Prediction?")
            
            st.markdown(explanation["explanation_text"])
            
            with st.expander("📊 Detailed Feature Analysis", expanded=False):
                top_devs = explanation["top_deviations"][:10]
                
                df_devs = pd.DataFrame(top_devs)
                df_devs = df_devs[['feature', 'current', 'baseline', 'pct_change', 'z_score', 'severity']]
                df_devs.columns = ['Feature', 'Current Value', 'Baseline', '% Change', 'Z-Score', 'Severity']
                
                st.dataframe(
                    df_devs.style.background_gradient(subset=['Z-Score'], cmap='RdYlGn_r'),
                    width="stretch"
                )
                
                st.caption(
                    "**Z-Score** measures how many standard deviations a feature is from the baseline. "
                    "Values > 3σ indicate significant anomalies."
                )
        else:
            st.info(
                f"💡 **Explainability unavailable**: {explanation['error']}\n\n"
                "Run `python compute_baseline.py` to enable feature-level explanations."
            )
    
    # ====================================================================
    # UNCERTAINTY SECTION
    # ====================================================================
    
    if "anomaly_uncertainty" in result:
        st.markdown("---")
        st.markdown("## 📊 Prediction Uncertainty")
        
        anom_unc = result["anomaly_uncertainty"]
        fault_unc = result.get("fault_uncertainty")
        
        st.info(result.get("uncertainty_recommendation", "No recommendation available"))
        
        col_unc1, col_unc2, col_unc3 = st.columns(3)
        
        with col_unc1:
            st.metric(
                "Anomaly Detection Uncertainty",
                anom_unc["uncertainty_level"],
                delta=f"{anom_unc['threshold_distance_sigma']:.1f}σ from threshold"
            )
        
        with col_unc2:
            st.metric(
                "Decision Stability",
                f"{anom_unc['decision_stability']:.1%}",
                delta="High" if anom_unc['decision_stability'] > 0.8 else "Medium" if anom_unc['decision_stability'] > 0.6 else "Low"
            )
        
        with col_unc3:
            if fault_unc:
                st.metric(
                    "Fault Classification Uncertainty",
                    fault_unc["uncertainty_level"],
                    delta=f"Margin: {fault_unc['margin']:.1%}"
                )
            else:
                st.metric("Fault Uncertainty", "N/A", delta="Not applicable")
        
        with st.expander("📈 Detailed Uncertainty Metrics", expanded=False):
            st.markdown("### Anomaly Detection")
            
            col_det1, col_det2 = st.columns(2)
            
            with col_det1:
                st.markdown("**Score Statistics:**")
                st.write(f"- Mean: {anom_unc['mean_score']:.4f}")
                st.write(f"- Std Dev: {anom_unc['std_score']:.4f}")
                st.write(f"- Distance from threshold: {anom_unc['threshold_distance']:.4f}")
            
            with col_det2:
                st.markdown("**Confidence Interval:**")
                st.write(f"- Anomalous fraction: {frac:.1%}")
                st.write(f"- 95% CI: [{anom_unc['anomalous_fraction_ci_lower']:.1%}, {anom_unc['anomalous_fraction_ci_upper']:.1%}]")
                st.write(f"- Standard error: ±{anom_unc['anomalous_fraction_se']:.1%}")
            
            if fault_unc:
                st.markdown("---")
                st.markdown("### Fault Classification")
                
                col_fault1, col_fault2 = st.columns(2)
                
                with col_fault1:
                    st.markdown("**Confidence Metrics:**")
                    st.write(f"- Confidence: {fault_unc['confidence']:.1%}")
                    st.write(f"- 95% CI: [{fault_unc['confidence_ci_lower']:.1%}, {fault_unc['confidence_ci_upper']:.1%}]")
                    st.write(f"- CI Width: ±{fault_unc['confidence_ci_width']:.1%}")
                
                with col_fault2:
                    st.markdown("**Uncertainty Indicators:**")
                    st.write(f"- Margin (top 2 classes): {fault_unc['margin']:.1%}")
                    st.write(f"- Entropy: {fault_unc['normalized_entropy']:.3f}")
                    st.write(f"- Top-3 confidence: {fault_unc['topk_confidence']:.1%}")
    
    # ====================================================================
    # PDF REPORT GENERATION
    # ====================================================================
    
    if st.session_state.get('show_report', False):
        st.markdown("---")
        st.markdown("## 📄 Generate PDF Report")
        
        st.info("Generate a comprehensive PDF report with all prediction details, uncertainty analysis, and explanations.")
        
        col_report1, col_report2 = st.columns([2, 1])
        
        with col_report1:
            if st.button("📥 Generate Report for This File", key='gen_report_btn'):
                try:
                    from report_generator import generate_report_for_prediction
                    
                    with st.spinner("Generating PDF report..."):
                        report_path = generate_report_for_prediction(
                            result=result,
                            file_name=file_label,
                            dataset_name=dataset_name
                        )
                    
                    st.success(f"✅ Report generated successfully!")
                    st.info(f"📁 Saved to: `{report_path}`")
                    
                    with open(report_path, 'rb') as f:
                        pdf_bytes = f.read()
                    
                    st.download_button(
                        label="⬇️ Download Report",
                        data=pdf_bytes,
                        file_name=report_path.name,
                        mime="application/pdf"
                    )
                    
                except ImportError:
                    st.error("❌ reportlab not installed. Run: pip install reportlab")
                except Exception as e:
                    st.error(f"❌ Failed to generate report: {e}")
        
        with col_report2:
            if st.button("🔙 Close Report Generator"):
                st.session_state['show_report'] = False
                st.rerun()
        
        st.markdown("---")
    
    st.caption(
        f"**Decision rule:** Windows with score < threshold are anomalous. "
        f"If anomalous fraction ≥ {ANOMALY_FRACTION_LIMIT:.0%}, file is FAULTY. "
        f"**Adaptive override** applies if fault classifier confidence > 70-85%.\n\n"
        f"**Threshold used:** `{threshold_used:.5f}` (dataset-specific for {dataset_name})"
    )
    
    st.markdown("---")
    
    # ====================================================================
    # STATISTICS SECTION
    # ====================================================================
    
    col_stats1, col_stats2 = st.columns(2)
    
    with col_stats1:
        st.markdown("### 📊 Score Statistics")
        stats = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "q05": float(np.quantile(scores, 0.05)),
            "q10": float(np.quantile(scores, 0.10)),
            "q15": float(np.quantile(scores, 0.15)),
        }
        st.dataframe(pd.DataFrame([stats]), width="stretch")
    
    with col_stats2:
        st.markdown("### 📈 File Metadata")
        metadata = {
            "Windows": result["n_windows"],
            "Rows": result["n_rows"],
            "Channels": result["n_channels"],
            "Timespan (s)": f"{result['timespan']:.2f}" if result["timespan"] else "N/A",
        }
        st.dataframe(pd.DataFrame([metadata]), width="stretch")
    
    st.markdown("---")
    
    # ====================================================================
    # RAW SIGNAL
    # ====================================================================
    
    st.markdown("### 📡 Raw Signal")
    
    channel_options = [c for c in df.columns if "(mm/s)" in c]
    if not channel_options:
        st.error("❌ No vibration channels with '(mm/s)' in the column name were found.")
        return
    
    channel = st.selectbox("Channel", channel_options)
    
    raw_df = df[[channel]].copy()
    raw_df.index = df["Time"]
    
    st.line_chart(raw_df, width="stretch")
    
    st.markdown("---")
    
    # ====================================================================
    # WINDOW SCORES
    # ====================================================================
    
    st.markdown("### 🎯 Window Anomaly Scores")
    
    score_df = pd.DataFrame({
        "window": range(len(scores)),
        "score": scores,
    })
    score_df["is_anom"] = score_df["score"] < threshold_used
    
    fig = go.Figure()
    
    normal_mask = ~score_df["is_anom"]
    fig.add_trace(
        go.Scatter(
            x=score_df.loc[normal_mask, "window"],
            y=score_df.loc[normal_mask, "score"],
            mode="lines+markers",
            name="Normal windows",
            line=dict(color="#1f77b4"),
            marker=dict(size=6),
        )
    )
    
    anom_mask = score_df["is_anom"]
    if anom_mask.any():
        fig.add_trace(
            go.Scatter(
                x=score_df.loc[anom_mask, "window"],
                y=score_df.loc[anom_mask, "score"],
                mode="lines+markers",
                name="Anomalous windows",
                line=dict(color="#d62728"),
                marker=dict(size=7),
            )
        )
    
    fig.add_hline(
        y=threshold_used,
        line=dict(color="orange", dash="dash"),
        annotation_text=f"Threshold {threshold_used:.4f}",
        annotation_position="top left",
    )
    
    fig.update_layout(
        xaxis_title="Window index",
        yaxis_title="Anomaly score",
        legend_title="Legend",
        template="plotly_dark",
        height=350,
    )
    
    st.plotly_chart(fig, width="stretch")
    
    # ====================================================================
    # SCORE DISTRIBUTION
    # ====================================================================
    
    st.markdown("### 📊 Score Distribution")
    
    fig_hist = go.Figure()
    
    fig_hist.add_trace(
        go.Histogram(
            x=scores,
            nbinsx=50,
            name="Window scores",
            marker=dict(color="#1f77b4"),
            opacity=0.75,
        )
    )
    
    fig_hist.add_vline(
        x=threshold_used,
        line=dict(color="orange", dash="dash", width=2),
        annotation_text=f"Threshold {threshold_used:.4f}",
        annotation_position="top right",
    )
    
    fig_hist.update_layout(
        xaxis_title="Anomaly score",
        yaxis_title="Count of windows",
        template="plotly_dark",
        height=300,
        showlegend=False,
    )
    
    st.plotly_chart(fig_hist, width="stretch")
    
    st.markdown("---")
    
    # ====================================================================
    # CLUSTERING VIEW (COMPLETE IMPLEMENTATION)
    # ====================================================================
    
    st.markdown("### 🗂️ Clustering View (Dataset-wide Analysis)")
    
    with st.expander("Show clustering (PCA or t-SNE on window features)", expanded=False):
        st.write(
            "This view projects all windows from the currently selected dataset "
            "into a lower-dimensional space. Each point is one window."
        )
        
        color_mode = st.radio(
            "Color points by",
            ["Fault/normal name", "Anomaly flag (normal vs anomalous)"],
            horizontal=True,
        )
        
        view_mode = st.radio(
            "View",
            ["2D PCA", "3D PCA", "2D t-SNE", "3D t-SNE", "Score distributions"],
            horizontal=True,
        )
        
        col_btn1, col_btn2 = st.columns([3, 1])
        with col_btn1:
            compute_button = st.button("🔄 Compute clustering")
        with col_btn2:
            if st.button("🗑️ Clear cache"):
                st.cache_resource.clear()
                st.session_state.cluster_ready = False
                st.session_state.cluster_data = None
                for k in list(st.session_state.keys()):
                    if str(k).startswith("tsne_cache::"):
                        del st.session_state[k]
                st.success("✓ Cache cleared!")
                st.info("Select dataset and click 'Compute clustering' to reload.")
                st.stop()
        
        if "cluster_ready" not in st.session_state:
            st.session_state.cluster_ready = False
        if "cluster_data" not in st.session_state:
            st.session_state.cluster_data = None
        
        if compute_button:
            try:
                cluster_data = build_cluster_data(current_root)
                st.session_state.cluster_data = cluster_data
                st.session_state.cluster_ready = True
            except FileNotFoundError as e:
                st.error(f"❌ Dataset error: {e}")
                st.session_state.cluster_ready = False
                st.stop()
            except Exception as e:
                st.error(f"❌ Failed to build cluster data: {e}")
                st.session_state.cluster_ready = False
                st.stop()
        
        if not st.session_state.cluster_ready or st.session_state.cluster_data is None:
            st.info("Select dataset and click **Compute clustering**.")
            st.stop()
        
        cluster_data = st.session_state.cluster_data
        
        X = cluster_data.X
        scores_all = cluster_data.scores
        labels_all = np.array(cluster_data.labels)
        is_anom_all = cluster_data.is_anom
        
        with st.container():
            mask_finite = np.isfinite(X).all(axis=1)
            if not mask_finite.all():
                X = X[mask_finite]
                scores_all = scores_all[mask_finite]
                labels_all = labels_all[mask_finite]
                is_anom_all = is_anom_all[mask_finite]
            
            if X.shape[0] == 0:
                st.error("❌ All feature rows contained NaNs or infinities; nothing to cluster.")
                return
            
            max_points = 20000
            if X.shape[0] > max_points:
                idx = np.linspace(0, X.shape[0] - 1, max_points).astype(int)
                X = X[idx]
                scores_all = scores_all[idx]
                labels_all = labels_all[idx]
                is_anom_all = is_anom_all[idx]
            
            total_windows = int(len(scores_all))
            anomalous_fraction = float((scores_all < threshold_used).mean())
            
            is_fault_label = np.array([lab != "normal" for lab in labels_all])
            n_normal_windows = int((~is_fault_label).sum())
            n_fault_windows = int(is_fault_label.sum())
            
            normal_scores = scores_all[~is_fault_label]
            fault_scores = scores_all[is_fault_label]
            
            def safe_stats(arr: np.ndarray) -> dict:
                if arr.size == 0:
                    return {"mean": np.nan, "median": np.nan}
                return {
                    "mean": float(arr.mean()),
                    "median": float(np.median(arr)),
                }
            
            normal_stats = safe_stats(normal_scores)
            fault_stats = safe_stats(fault_scores)
            
            summary_rows = [
                {"Metric": "Total windows", "Value": total_windows},
                {
                    "Metric": "Anomalous fraction (score < threshold)",
                    "Value": f"{anomalous_fraction:.4f}",
                },
                {"Metric": "Normal windows", "Value": n_normal_windows},
                {"Metric": "Fault windows", "Value": n_fault_windows},
                {
                    "Metric": "Normal score mean",
                    "Value": f"{normal_stats['mean']:.4f}",
                },
                {
                    "Metric": "Normal score median",
                    "Value": f"{normal_stats['median']:.4f}",
                },
                {
                    "Metric": "Fault score mean",
                    "Value": f"{fault_stats['mean']:.4f}",
                },
                {
                    "Metric": "Fault score median",
                    "Value": f"{fault_stats['median']:.4f}",
                },
            ]
            
            st.markdown("#### Dataset Summary")
            st.dataframe(pd.DataFrame(summary_rows), width="stretch")
            
            if view_mode == "Score distributions":
                fig_dist = go.Figure()
                
                if normal_scores.size > 0:
                    fig_dist.add_trace(
                        go.Histogram(
                            x=normal_scores,
                            nbinsx=50,
                            name="Normal windows",
                            marker=dict(color="#1f77b4"),
                            opacity=0.6,
                        )
                    )
                
                if fault_scores.size > 0:
                    fig_dist.add_trace(
                        go.Histogram(
                            x=fault_scores,
                            nbinsx=50,
                            name="Fault windows",
                            marker=dict(color="#d62728"),
                            opacity=0.6,
                        )
                    )
                
                fig_dist.add_vline(
                    x=threshold_used,
                    line=dict(color="orange", dash="dash", width=2),
                    annotation_text=f"Threshold {threshold_used:.4f}",
                    annotation_position="top right",
                )
                
                fig_dist.update_layout(
                    xaxis_title="Anomaly score",
                    yaxis_title="Count of windows",
                    barmode="overlay",
                    legend_title="Class",
                    template="plotly_dark",
                    height=400,
                    title=f"Score distributions: Normal vs Fault ({dataset_name})",
                )
                
                st.plotly_chart(fig_dist, width="stretch")
            
            elif view_mode == "2D PCA":
                pca = PCA(n_components=2, random_state=42)
                X_2d = pca.fit_transform(X)
                
                fig2 = go.Figure()
                
                if color_mode == "Fault/normal name":
                    unique_labels = np.unique(labels_all)
                    for lab in unique_labels:
                        mask = labels_all == lab
                        fig2.add_trace(
                            go.Scattergl(
                                x=X_2d[mask, 0],
                                y=X_2d[mask, 1],
                                mode="markers",
                                name=str(lab),
                                marker=dict(size=5),
                            )
                        )
                else:
                    mask_norm = ~is_anom_all
                    mask_anom = is_anom_all
                    
                    if mask_norm.any():
                        fig2.add_trace(
                            go.Scattergl(
                                x=X_2d[mask_norm, 0],
                                y=X_2d[mask_norm, 1],
                                mode="markers",
                                name="Normal windows",
                                marker=dict(size=5, color="#1f77b4"),
                            )
                        )
                    if mask_anom.any():
                        fig2.add_trace(
                            go.Scattergl(
                                x=X_2d[mask_anom, 0],
                                y=X_2d[mask_anom, 1],
                                mode="markers",
                                name="Anomalous windows",
                                marker=dict(size=6, color="#d62728"),
                            )
                        )
                
                fig2.update_layout(
                    xaxis_title="PCA component 1",
                    yaxis_title="PCA component 2",
                    legend_title="Class",
                    template="plotly_dark",
                    height=500,
                    title=f"2D PCA clustering for {dataset_name}",
                )
                
                st.plotly_chart(fig2, width="stretch")
            
            elif view_mode == "3D PCA":
                pca = PCA(n_components=3, random_state=42)
                X_3d = pca.fit_transform(X)
                
                fig2 = go.Figure()
                
                if color_mode == "Fault/normal name":
                    unique_labels = np.unique(labels_all)
                    for lab in unique_labels:
                        mask = labels_all == lab
                        fig2.add_trace(
                            go.Scatter3d(
                                x=X_3d[mask, 0],
                                y=X_3d[mask, 1],
                                z=X_3d[mask, 2],
                                mode="markers",
                                name=str(lab),
                                marker=dict(size=3),
                            )
                        )
                else:
                    mask_norm = ~is_anom_all
                    mask_anom = is_anom_all
                    
                    if mask_norm.any():
                        fig2.add_trace(
                            go.Scatter3d(
                                x=X_3d[mask_norm, 0],
                                y=X_3d[mask_norm, 1],
                                z=X_3d[mask_norm, 2],
                                mode="markers",
                                name="Normal windows",
                                marker=dict(size=3, color="#1f77b4"),
                            )
                        )
                    if mask_anom.any():
                        fig2.add_trace(
                            go.Scatter3d(
                                x=X_3d[mask_anom, 0],
                                y=X_3d[mask_anom, 1],
                                z=X_3d[mask_anom, 2],
                                mode="markers",
                                name="Anomalous windows",
                                marker=dict(size=4, color="#d62728"),
                            )
                        )
                
                fig2.update_layout(
                    scene=dict(
                        xaxis_title="PCA 1",
                        yaxis_title="PCA 2",
                        zaxis_title="PCA 3",
                    ),
                    legend_title="Class",
                    template="plotly_dark",
                    height=600,
                    title=f"3D PCA clustering for {dataset_name}",
                )
                
                st.plotly_chart(fig2, width="stretch")
            
            elif view_mode in ["2D t-SNE", "3D t-SNE"]:
                n_dims = 2 if view_mode == "2D t-SNE" else 3
                
                st.info(f"⏳ Computing {n_dims}D t-SNE (this may take 30-120 seconds)...")
                
                n_samples = X.shape[0]
                max_perplexity_allowed = min(50, n_samples - 1)
                min_perplexity_allowed = max(2, min(5, max_perplexity_allowed))
                
                if max_perplexity_allowed < 2:
                    st.warning("Not enough samples for t-SNE visualization.")
                    st.stop()
                
                optimal_perplexity = min(
                    max(int(n_samples / 100), min_perplexity_allowed),
                    max_perplexity_allowed,
                )
                
                tsne_key_suffix = "2d" if n_dims == 2 else "3d"
                
                with st.form(f"tsne_controls_{tsne_key_suffix}"):
                    st.markdown(f"**🎛️ {n_dims}D t-SNE Hyperparameters**")
                    
                    col_p1, col_p2, col_p3 = st.columns(3)
                    
                    with col_p1:
                        perplexity = st.slider(
                            "Perplexity", 
                            min_value=min_perplexity_allowed,
                            max_value=max_perplexity_allowed,
                            value=optimal_perplexity,
                            key=f"tsne_{tsne_key_suffix}_perplexity"
                        )
                    
                    with col_p2:
                        learning_rate = st.slider(
                            "Learning Rate",
                            min_value=10,
                            max_value=500,
                            value=200,
                            step=10,
                            key=f"tsne_{tsne_key_suffix}_lr"
                        )
                    
                    with col_p3:
                        max_iter = st.slider(
                            "Iterations",
                            min_value=500,
                            max_value=2000,
                            value=1000,
                            step=100,
                            key=f"tsne_{tsne_key_suffix}_iter"
                        )
                    
                    early_exaggeration = st.slider(
                        "Early Exaggeration",
                        min_value=1,
                        max_value=20,
                        value=12,
                        key=f"tsne_{tsne_key_suffix}_ee"
                    )
                    
                    submitted = st.form_submit_button(f"🔄 Run {n_dims}D t-SNE")
                
                tsne_cache_key = f"tsne_cache_{tsne_key_suffix}::{dataset_name}"
                current_tsne_params = {
                    "perplexity": float(perplexity),
                    "learning_rate": float(learning_rate),
                    "max_iter": int(max_iter),
                    "early_exaggeration": float(early_exaggeration),
                    "n_samples": int(n_samples),
                }
                
                cache = st.session_state.get(tsne_cache_key)
                cache_params = cache.get("params") if isinstance(cache, dict) else None
                cache_X_tsne = cache.get("X_tsne") if isinstance(cache, dict) else None
                
                if submitted or cache_X_tsne is None or cache_params != current_tsne_params:
                    if X.shape[1] > 50:
                        st.info(f"🔧 Applying PCA: {X.shape[1]} → 50 features")
                        pca_pre = PCA(n_components=50, random_state=42)
                        X_reduced = pca_pre.fit_transform(X)
                    else:
                        X_reduced = X
                    
                    tsne = TSNE(
                        n_components=n_dims,
                        perplexity=perplexity,
                        learning_rate=learning_rate,
                        max_iter=max_iter,
                        early_exaggeration=early_exaggeration,
                        init='pca',
                        random_state=42,
                        verbose=1,
                    )
                    
                    X_tsne = tsne.fit_transform(X_reduced)
                    st.session_state[tsne_cache_key] = {"X_tsne": X_tsne, "params": current_tsne_params}
                    st.success(f"✅ {n_dims}D t-SNE completed!")
                else:
                    X_tsne = cache_X_tsne
                
                if n_dims == 2:
                    fig_tsne = go.Figure()
                    
                    if color_mode == "Fault/normal name":
                        unique_labels = np.unique(labels_all)
                        for lab in unique_labels:
                            mask = labels_all == lab
                            fig_tsne.add_trace(
                                go.Scattergl(
                                    x=X_tsne[mask, 0],
                                    y=X_tsne[mask, 1],
                                    mode="markers",
                                    name=str(lab),
                                    marker=dict(size=6, opacity=0.7),
                                )
                            )
                    else:
                        mask_norm = ~is_anom_all
                        mask_anom = is_anom_all
                        
                        if mask_norm.any():
                            fig_tsne.add_trace(
                                go.Scattergl(
                                    x=X_tsne[mask_norm, 0],
                                    y=X_tsne[mask_norm, 1],
                                    mode="markers",
                                    name="Normal windows",
                                    marker=dict(size=6, color="#1f77b4", opacity=0.6),
                                )
                            )
                        if mask_anom.any():
                            fig_tsne.add_trace(
                                go.Scattergl(
                                    x=X_tsne[mask_anom, 0],
                                    y=X_tsne[mask_anom, 1],
                                    mode="markers",
                                    name="Anomalous windows",
                                    marker=dict(size=7, color="#d62728", opacity=0.8),
                                )
                            )
                    
                    fig_tsne.update_layout(
                        xaxis_title="t-SNE Dimension 1",
                        yaxis_title="t-SNE Dimension 2",
                        legend_title="Class",
                        template="plotly_dark",
                        height=600,
                        title=f"2D t-SNE for {dataset_name} (p={perplexity})",
                    )
                    
                    st.plotly_chart(fig_tsne, width="stretch")
                
                else:  # 3D t-SNE
                    fig_tsne = go.Figure()
                    
                    if color_mode == "Fault/normal name":
                        unique_labels = np.unique(labels_all)
                        for lab in unique_labels:
                            mask = labels_all == lab
                            fig_tsne.add_trace(
                                go.Scatter3d(
                                    x=X_tsne[mask, 0],
                                    y=X_tsne[mask, 1],
                                    z=X_tsne[mask, 2],
                                    mode="markers",
                                    name=str(lab),
                                    marker=dict(size=4, opacity=0.7),
                                )
                            )
                    else:
                        mask_norm = ~is_anom_all
                        mask_anom = is_anom_all
                        
                        if mask_norm.any():
                            fig_tsne.add_trace(
                                go.Scatter3d(
                                    x=X_tsne[mask_norm, 0],
                                    y=X_tsne[mask_norm, 1],
                                    z=X_tsne[mask_norm, 2],
                                    mode="markers",
                                    name="Normal windows",
                                    marker=dict(size=4, color="#1f77b4", opacity=0.6),
                                )
                            )
                        if mask_anom.any():
                            fig_tsne.add_trace(
                                go.Scatter3d(
                                    x=X_tsne[mask_anom, 0],
                                    y=X_tsne[mask_anom, 1],
                                    z=X_tsne[mask_anom, 2],
                                    mode="markers",
                                    name="Anomalous windows",
                                    marker=dict(size=5, color="#d62728", opacity=0.8),
                                )
                            )
                    
                    fig_tsne.update_layout(
                        scene=dict(
                            xaxis_title="t-SNE 1",
                            yaxis_title="t-SNE 2",
                            zaxis_title="t-SNE 3",
                        ),
                        legend_title="Class",
                        template="plotly_dark",
                        height=700,
                        title=f"3D t-SNE for {dataset_name} (p={perplexity})",
                    )
                    
                    st.plotly_chart(fig_tsne, width="stretch")


if __name__ == "__main__":
    main()
