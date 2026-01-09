from __future__ import annotations

"""
CBPM Bearing Anomaly Detection - Production Streamlit App
Phase 2: Batch Processing, Alerts, Model Monitoring, and Dashboard
"""

from pathlib import Path
from datetime import datetime, timedelta
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import PROJECT_ROOT, DATASET_THRESHOLDS, ANOMALY_FRACTION_LIMIT
from predict_adaptive import predict_adaptive
from cluster_core import build_cluster_data
from dashboard import DashboardMetrics, get_system_health

# Conditional import for report generation
try:
    from report_generator import generate_report_for_prediction
    REPORT_AVAILABLE = True
except ImportError:
    REPORT_AVAILABLE = False

SCRIPT_ROOT = Path(__file__).resolve().parent

DATA_ROOTS = {
    "Day 1": SCRIPT_ROOT / "data_day1",
    "Day 2": SCRIPT_ROOT / "data_day2",
    "Day 3": SCRIPT_ROOT / "data_day3",
}


def load_csv_bytes(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def load_local_csv(rel_path: str, root: Path) -> pd.DataFrame:
    path = root / rel_path
    return pd.read_csv(path)


def main() -> None:
    st.set_page_config(page_title="CBPM Anomaly Detector", layout="wide")
    
    # Sidebar navigation
    st.sidebar.title("⚙️ CBPM Anomaly Detection")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        [
            "🔍 Single File Analysis",
            "📦 Batch Processing",
            "🚨 Alert Dashboard",
            "📈 Model Monitoring",
            "📊 System Dashboard",
            "🧪 Clustering Analysis"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Info")
    st.sidebar.info(
        f"**Datasets Available:**\n"
        f"- Day 1: {len(list((PROJECT_ROOT / 'data_day1').rglob('*.csv')))} files\n"
        f"- Day 2: {len(list((PROJECT_ROOT / 'data_day2').rglob('*.csv')))} files\n"
        f"- Day 3: {len(list((PROJECT_ROOT / 'data_day3').rglob('*.csv')))} files"
    )
    
    # Route to appropriate page
    if page == "🔍 Single File Analysis":
        single_file_analysis_page()
    elif page == "📦 Batch Processing":
        batch_processing_page()
    elif page == "🚨 Alert Dashboard":
        alert_dashboard_page()
    elif page == "📈 Model Monitoring":
        model_monitoring_page()
    elif page == "📊 System Dashboard":
        system_dashboard_page()
    elif page == "🧪 Clustering Analysis":
        clustering_analysis_page()


def single_file_analysis_page():
    """Original single file analysis page."""
    
    st.title("🔧 CBPM Bearing Anomaly Detection (Adaptive Mode)")
    st.caption("Hybrid System: Anomaly Detection + Fault Classification with Adaptive Thresholding")

    dataset_name = st.selectbox("Dataset", list(DATA_ROOTS.keys()))
    current_root = DATA_ROOTS[dataset_name]
    
    # Get dataset-specific threshold
    threshold_used = DATASET_THRESHOLDS.get(f"data_{dataset_name.lower().replace(' ', '_')}", 
                                            DATASET_THRESHOLDS.get(dataset_name, -0.12))

    st.markdown(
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

    mode = st.radio("Data source", ["Upload CSV", "Sample from dataset"])

    df: pd.DataFrame | None = None
    file_label = ""

    if mode == "Upload CSV":
        uploaded = st.file_uploader("Upload vibration CSV", type=["csv"])
        if uploaded is not None:
            try:
                df = load_csv_bytes(uploaded)
                file_label = uploaded.name
            except pd.errors.EmptyDataError:
                st.error("❌ Uploaded file is empty or corrupted.")
                return
            except pd.errors.ParserError as e:
                st.error(f"❌ Could not parse CSV file. Please check the format:\n{e}")
                return
            except UnicodeDecodeError:
                st.error("❌ File encoding error. Please ensure the file is UTF-8 or ASCII encoded.")
                return
            except Exception as e:
                st.error(f"❌ Could not read uploaded file: {e}")
                return
    else:
        all_files: list[str] = []
        for sub in sorted(current_root.rglob("*.csv")):
            rel = sub.relative_to(current_root)
            all_files.append(str(rel))

        if not all_files:
            st.error(
                f"❌ No CSV files found under `{current_root.name}`.\n\n"
                f"**Expected structure:**\n"
                f"- `{current_root.name}/normal/` (Day 1/3) or `Normal/` (Day 2)\n"
                f"- `{current_root.name}/<fault_folders>/`\n\n"
                f"Please check your dataset folder structure."
            )
            return

        sample = st.selectbox("Choose sample file", all_files)
        if sample:
            try:
                df = load_local_csv(sample, current_root)
                file_label = f"{dataset_name} / {sample}"
            except FileNotFoundError:
                st.error(f"❌ File not found: `{current_root / sample}`")
                return
            except pd.errors.EmptyDataError:
                st.error(f"❌ Selected file is empty: `{sample}`")
                return
            except pd.errors.ParserError as e:
                st.error(f"❌ Could not parse `{sample}`. CSV format error:\n{e}")
                return
            except Exception as e:
                st.error(f"❌ Could not read sample file `{sample}`: {e}")
                return

    if df is None:
        st.info("👆 Upload a CSV or select a sample file to begin.")
        return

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
            f"**Found columns:** {list(df.columns)}\n\n"
            f"💡 **Note:** `{dataset_name}` may use a different schema. "
            f"Check if this file belongs to a different dataset or has incorrect formatting."
        )
        return

    st.subheader(f"📄 File: {file_label}")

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

    decision: str = result["decision"]
    frac: float = float(result["anomalous_fraction"])
    scores: np.ndarray = np.asarray(result["scores"])
    threshold_used: float = float(result["threshold"])
    fault_prediction = result.get("fault_prediction")
    override = result.get("decision_override", False)

    # Display results
    display_prediction_results(result, df, file_label, dataset_name)


def display_prediction_results(result: dict, df: pd.DataFrame, file_label: str, dataset_name: str):
    """Display comprehensive prediction results."""
    
    decision = result["decision"]
    frac = result["anomalous_fraction"]
    scores = result["scores"]
    threshold_used = result["threshold"]
    
    # === DECISION & ADAPTIVE OVERRIDE SECTION ===
    st.markdown("---")
    st.markdown("## 🎯 Prediction Results")
    
    col_decision, col_frac, col_windows = st.columns(3)
    
    with col_decision:
        if decision == "NORMAL":
            st.success("### ✅ NORMAL")
            st.caption("No anomaly detected")
        else:
            st.error("### ⚠️ FAULTY")
            st.caption("Anomaly detected")
    
    with col_frac:
        st.metric("Anomalous Fraction", f"{frac:.1%}", 
                 delta=f"Limit: {ANOMALY_FRACTION_LIMIT:.0%}")
    
    with col_windows:
        st.metric("Windows Analyzed", result["n_windows"])
    
    # Adaptive override indicator
    if result.get("decision_override", False):
        st.warning(
            f"### 🔄 Adaptive Override Applied\n\n"
            f"**Standard prediction:** NORMAL (anomalous fraction = {frac:.1%})\n\n"
            f"**Adaptive decision:** FAULTY (fault classifier detected high-confidence fault)\n\n"
            f"**Reason:** {result.get('override_reason', 'High confidence fault prediction despite low anomaly score')}"
        )
        st.caption("💡 This file would have been missed by standard anomaly detection alone!")
    
    # Fault classification
    if result.get("fault_prediction") and "error" not in result["fault_prediction"]:
        st.markdown("---")
        st.markdown("## 🔍 Fault Classification")
        
        fault_pred = result["fault_prediction"]
        predicted_fault = fault_pred.get("predicted_fault", "UNKNOWN")
        confidence = fault_pred.get("confidence", 0.0)
        top_predictions = fault_pred.get("top_predictions", [])
        
        col_fault1, col_fault2 = st.columns([2, 1])
        with col_fault1:
            st.markdown(f"### Predicted Fault")
            st.markdown(f"## `{predicted_fault}`")
        with col_fault2:
            st.metric("Confidence", f"{confidence:.1%}", 
                     delta="High" if confidence > 0.85 else "Moderate" if confidence > 0.70 else "Low")
        
        # Top predictions
        if len(top_predictions) > 0:
            st.markdown("### Top 3 Predictions")
            
            for i, pred in enumerate(top_predictions[:3]):
                if isinstance(pred, tuple):
                    fault_name, prob = pred
                else:
                    fault_name = pred.get("fault", "Unknown")
                    prob = pred.get("probability", 0.0)
                
                rank_icon = "🥇" if i == 0 else "🥈" if i == 1 else "🥉"
                
                col_rank, col_name, col_conf = st.columns([0.3, 2, 1])
                with col_rank:
                    st.markdown(f"### {rank_icon}")
                with col_name:
                    st.markdown(f"**{fault_name}**")
                with col_conf:
                    st.markdown(f"`{prob:.1%}`")
                
                st.progress(prob)
    
    # Explainability
    if "explanation" in result and result["explanation"] and "error" not in result["explanation"]:
        st.markdown("---")
        st.markdown("## 🔍 Why This Prediction?")
        
        explanation = result["explanation"]
        st.markdown(explanation["explanation_text"])
        
        with st.expander("📊 Detailed Feature Analysis", expanded=False):
            top_devs = explanation["top_deviations"][:10]
            
            df_devs = pd.DataFrame(top_devs)
            df_devs = df_devs[['feature', 'current', 'baseline', 'pct_change', 'z_score', 'severity']]
            df_devs.columns = ['Feature', 'Current Value', 'Baseline', '% Change', 'Z-Score', 'Severity']
            
            st.dataframe(
                df_devs.style.background_gradient(subset=['Z-Score'], cmap='RdYlGn_r'),
                use_container_width=True
            )
            
            st.caption(
                "**Z-Score** measures how many standard deviations a feature is from the baseline. "
                "Values > 3σ indicate significant anomalies."
            )
    
    # Uncertainty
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
                delta="High" if anom_unc['decision_stability'] > 0.8 else "Medium"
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
    
    # PDF Report
    if REPORT_AVAILABLE:
        st.markdown("---")
        if st.button("📄 Generate PDF Report", use_container_width=True):
            try:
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
            except Exception as e:
                st.error(f"❌ Failed to generate report: {e}")
    
    # Statistics
    st.markdown("---")
    col_stats1, col_stats2 = st.columns(2)
    
    with col_stats1:
        st.markdown("### 📊 Score Statistics")
        stats = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "q05": float(np.quantile(scores, 0.05)),
        }
        st.dataframe(pd.DataFrame([stats]), use_container_width=True)
    
    with col_stats2:
        st.markdown("### 📈 File Metadata")
        metadata = {
            "Windows": result["n_windows"],
            "Rows": result["n_rows"],
            "Channels": result["n_channels"],
            "Timespan (s)": f"{result['timespan']:.2f}" if result["timespan"] else "N/A",
        }
        st.dataframe(pd.DataFrame([metadata]), use_container_width=True)
    
    # Raw signal
    st.markdown("---")
    st.markdown("### 📡 Raw Signal")
    
    channel_options = [c for c in df.columns if "(mm/s)" in c]
    if channel_options:
        channel = st.selectbox("Channel", channel_options)
        raw_df = df[[channel]].copy()
        raw_df.index = df["Time"]
        st.line_chart(raw_df, use_container_width=True)
    
    # Window scores
    st.markdown("---")
    st.markdown("### 🎯 Window Anomaly Scores")
    
    score_df = pd.DataFrame({"window": range(len(scores)), "score": scores})
    score_df["is_anom"] = score_df["score"] < threshold_used
    
    fig = go.Figure()
    
    normal_mask = ~score_df["is_anom"]
    fig.add_trace(go.Scatter(
        x=score_df.loc[normal_mask, "window"],
        y=score_df.loc[normal_mask, "score"],
        mode="lines+markers",
        name="Normal windows",
        line=dict(color="#1f77b4"),
        marker=dict(size=6),
    ))
    
    anom_mask = score_df["is_anom"]
    if anom_mask.any():
        fig.add_trace(go.Scatter(
            x=score_df.loc[anom_mask, "window"],
            y=score_df.loc[anom_mask, "score"],
            mode="lines+markers",
            name="Anomalous windows",
            line=dict(color="#d62728"),
            marker=dict(size=7),
        ))
    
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
    
    st.plotly_chart(fig, use_container_width=True)


def batch_processing_page():
    """Batch processing page."""
    
    st.title("📦 Batch Processing")
    st.markdown("Process multiple files in parallel with progress tracking")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        dataset = st.selectbox(
            "Select Dataset",
            ["data_day1", "data_day2", "data_day3"]
        )
    
    with col2:
        max_workers = st.number_input(
            "Parallel Workers",
            min_value=1,
            max_value=16,
            value=8,
            help="Number of parallel processes"
        )
    
    max_files = st.number_input(
        "Max Files to Process (0 = all)",
        min_value=0,
        max_value=1000,
        value=0,
        help="Limit number of files for testing"
    )
    
    if st.button("🚀 Start Batch Processing", type="primary"):
        dataset_path = PROJECT_ROOT / dataset
        
        if not dataset_path.exists():
            st.error(f"Dataset not found: {dataset}")
            return
        
        with st.spinner("Processing files..."):
            try:
                from batch_processor import BatchProcessor
                
                processor = BatchProcessor(
                    dataset_name=dataset,
                    max_workers=max_workers
                )
                
                results = processor.process_dataset(
                    dataset_root=dataset_path,
                    max_files=max_files if max_files > 0 else None
                )
                
                st.success("✅ Batch processing complete!")
                
                summary = results["summary"]
                
                # Metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Files", summary["total_files"])
                with col2:
                    st.metric("Successful", summary["successful"])
                with col3:
                    st.metric("Faulty Detected", summary["faulty_count"])
                with col4:
                    st.metric("Throughput", f"{summary['throughput_files_per_second']:.1f} files/s")
                
                st.markdown("---")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Detection Rate", f"{summary['detection_rate']:.1%}")
                with col2:
                    st.metric("Adaptive Overrides", summary["override_count"])
                with col3:
                    st.metric("Processing Time", f"{summary['processing_time_seconds']:.2f}s")
                
                # Fault type distribution
                if summary["fault_types"]:
                    st.markdown("---")
                    st.subheader("🔧 Detected Fault Types")
                    
                    fault_df = pd.DataFrame([
                        {"Fault Type": k, "Count": v}
                        for k, v in sorted(
                            summary["fault_types"].items(),
                            key=lambda x: x[1],
                            reverse=True
                        )
                    ])
                    
                    fig = px.bar(
                        fault_df,
                        x="Fault Type",
                        y="Count",
                        title="Fault Distribution",
                        color="Count",
                        color_continuous_scale="Reds"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                output_path = processor.save_results(results)
                st.info(f"📄 Results saved to: {output_path.name}")
                
            except Exception as e:
                st.error(f"Batch processing failed: {str(e)}")
                st.exception(e)


def alert_dashboard_page():
    """Alert monitoring dashboard."""
    
    st.title("🚨 Alert Dashboard")
    st.markdown("Monitor system alerts and notifications")
    
    try:
        from alert_system import AlertManager
        
        alert_manager = AlertManager()
        
        hours = st.slider("Time Range (hours)", 1, 168, 24)
        
        recent_alerts = alert_manager.get_recent_alerts(hours=hours)
        
        if not recent_alerts:
            st.info(f"No alerts in the past {hours} hours")
            return
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Alerts", len(recent_alerts))
        
        with col2:
            critical = sum(1 for a in recent_alerts if a.get("severity") == "CRITICAL")
            st.metric("Critical", critical)
        
        with col3:
            warning = sum(1 for a in recent_alerts if a.get("severity") == "WARNING")
            st.metric("Warnings", warning)
        
        # Severity distribution
        st.markdown("---")
        st.subheader("📊 Alert Severity Distribution")
        
        severity_counts = {}
        for alert in recent_alerts:
            sev = alert.get("severity", "UNKNOWN")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
        fig = px.pie(
            values=list(severity_counts.values()),
            names=list(severity_counts.keys()),
            title="Alerts by Severity",
            color_discrete_map={
                "CRITICAL": "#ff4444",
                "WARNING": "#ffaa00",
                "INFO": "#4444ff"
            }
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Recent alerts table
        st.markdown("---")
        st.subheader("📋 Recent Alerts")
        
        alerts_df = pd.DataFrame([
            {
                "Time": datetime.fromisoformat(a["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                "Severity": a.get("severity", "UNKNOWN"),
                "Rule": a.get("rule_name", "Unknown"),
                "File": a.get("file", "Unknown"),
                "Decision": a.get("decision", "Unknown"),
                "Fault": a.get("fault_type", "N/A")
            }
            for a in recent_alerts[-50:]
        ])
        
        st.dataframe(alerts_df, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading alerts: {str(e)}")
        st.exception(e)


def model_monitoring_page():
    """Model performance monitoring page."""
    
    st.title("📈 Model Monitoring")
    st.markdown("Track model performance and detect drift")
    
    try:
        from model_monitor import ConfidenceTracker, RetrainingTrigger
        
        # Confidence tracking
        st.subheader("📊 Confidence Tracking")
        
        tracker = ConfidenceTracker()
        trend = tracker.get_confidence_trend(days=7)
        
        if "error" in trend:
            st.info("No confidence data available yet. Run some predictions first.")
        else:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Predictions", trend["num_predictions"])
            with col2:
                st.metric("Avg Confidence", f"{trend['avg_confidence']:.1%}")
            with col3:
                st.metric("Min Confidence", f"{trend['min_confidence']:.1%}")
            with col4:
                st.metric("Max Confidence", f"{trend['max_confidence']:.1%}")
            
            if trend["avg_confidence"] < 0.7:
                st.warning("⚠️ Low average confidence - consider retraining")
            elif trend["avg_confidence"] > 0.9:
                st.success("✅ Excellent model confidence")
            else:
                st.info("ℹ️ Model confidence is acceptable")
        
        # Retraining recommendation
        st.markdown("---")
        st.subheader("🔄 Retraining Recommendation")
        
        trigger = RetrainingTrigger()
        retraining_check = trigger.check_retraining_needed()
        
        if retraining_check["needs_retraining"]:
            st.warning("⚠️ **Retraining Recommended**")
            st.markdown("**Reasons:**")
            for reason in retraining_check["reasons"]:
                st.write(f"- {reason}")
        else:
            st.success("✅ No retraining needed")
        
        st.caption(f"Last checked: {retraining_check['checked_at']}")
        
        # Drift detection
        st.markdown("---")
        st.subheader("🌊 Feature Drift Detection")
        
        if st.button("Check for Drift"):
            st.info("Feature drift detection requires recent prediction data. Run batch processing first.")
        
    except Exception as e:
        st.error(f"Error in model monitoring: {str(e)}")
        st.exception(e)


def system_dashboard_page():
    """System dashboard with metrics (original dashboard functionality)."""
    
    st.title("📊 System Monitoring Dashboard")
    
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
        st.dataframe(fault_df, use_container_width=True)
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


def clustering_analysis_page():
    """Clustering analysis page (original functionality)."""
    
    st.title("🧪 Clustering Analysis")
    st.markdown("Visualize feature space clustering and PCA")
    
    dataset_name = st.selectbox(
        "Select Dataset for Clustering",
        list(DATA_ROOTS.keys()),
        key="clustering_dataset"
    )
    
    current_root = DATA_ROOTS[dataset_name]
    threshold_used = DATASET_THRESHOLDS.get(f"data_{dataset_name.lower().replace(' ', '_')}", -0.12)
    
    st.markdown("### 🗂️ Clustering View (Dataset-wide Analysis)")
    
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
        ["2D PCA", "3D PCA", "2D t-SNE", "Score distributions"],
        horizontal=True,
    )
    
    col_btn1, col_btn2 = st.columns([3, 1])
    with col_btn1:
        compute_button = st.button("🔄 Compute clustering")
    with col_btn2:
        if st.button("🗑️ Clear cache"):
            st.cache_resource.clear()
            st.success("✓ Cache cleared!")
            st.info("Select dataset and click 'Compute clustering' to reload.")
            st.stop()
    
    if compute_button:
        try:
            cluster_data = build_cluster_data(current_root)
        except FileNotFoundError as e:
            st.error(f"❌ Dataset error: {e}")
            return
        except Exception as e:
            st.error(f"❌ Failed to build cluster data: {e}")
            return
        
        X = cluster_data.X
        scores_all = cluster_data.scores
        labels_all = np.array(cluster_data.labels)
        is_anom_all = cluster_data.is_anom
        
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
        
        # Display summary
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
            {"Metric": "Anomalous fraction (score < threshold)", "Value": f"{anomalous_fraction:.4f}"},
            {"Metric": "Normal windows", "Value": n_normal_windows},
            {"Metric": "Fault windows", "Value": n_fault_windows},
            {"Metric": "Normal score mean", "Value": f"{normal_stats['mean']:.4f}"},
            {"Metric": "Fault score mean", "Value": f"{fault_stats['mean']:.4f}"},
        ]
        
        st.markdown("#### Dataset Summary")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
        
        # Visualization based on view_mode
        if view_mode == "Score distributions":
            fig_dist = go.Figure()
            
            if normal_scores.size > 0:
                fig_dist.add_trace(go.Histogram(
                    x=normal_scores,
                    nbinsx=50,
                    name="Normal windows",
                    marker=dict(color="#1f77b4"),
                    opacity=0.6,
                ))
            
            if fault_scores.size > 0:
                fig_dist.add_trace(go.Histogram(
                    x=fault_scores,
                    nbinsx=50,
                    name="Fault windows",
                    marker=dict(color="#d62728"),
                    opacity=0.6,
                ))
            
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
            
            st.plotly_chart(fig_dist, use_container_width=True)
        
        elif view_mode == "2D PCA":
            pca = PCA(n_components=2, random_state=42)
            X_2d = pca.fit_transform(X)
            
            fig2 = go.Figure()
            
            if color_mode == "Fault/normal name":
                unique_labels = np.unique(labels_all)
                for lab in unique_labels:
                    mask = labels_all == lab
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask, 0],
                        y=X_2d[mask, 1],
                        mode="markers",
                        name=str(lab),
                        marker=dict(size=5),
                    ))
            else:
                mask_norm = ~is_anom_all
                mask_anom = is_anom_all
                
                if mask_norm.any():
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask_norm, 0],
                        y=X_2d[mask_norm, 1],
                        mode="markers",
                        name="Normal windows",
                        marker=dict(size=5, color="#1f77b4"),
                    ))
                if mask_anom.any():
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask_anom, 0],
                        y=X_2d[mask_anom, 1],
                        mode="markers",
                        name="Anomalous windows",
                        marker=dict(size=6, color="#d62728"),
                    ))
            
            fig2.update_layout(
                xaxis_title="PCA component 1",
                yaxis_title="PCA component 2",
                legend_title="Class",
                template="plotly_dark",
                height=500,
                title=f"2D PCA clustering for {dataset_name}",
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        elif view_mode == "3D PCA":
            pca = PCA(n_components=3, random_state=42)
            X_3d = pca.fit_transform(X)
            
            fig2 = go.Figure()
            
            if color_mode == "Fault/normal name":
                unique_labels = np.unique(labels_all)
                for lab in unique_labels:
                    mask = labels_all == lab
                    fig2.add_trace(go.Scatter3d(
                        x=X_3d[mask, 0],
                        y=X_3d[mask, 1],
                        z=X_3d[mask, 2],
                        mode="markers",
                        name=str(lab),
                        marker=dict(size=3),
                    ))
            else:
                mask_norm = ~is_anom_all
                mask_anom = is_anom_all
                
                if mask_norm.any():
                    fig2.add_trace(go.Scatter3d(
                        x=X_3d[mask_norm, 0],
                        y=X_3d[mask_norm, 1],
                        z=X_3d[mask_norm, 2],
                        mode="markers",
                        name="Normal windows",
                        marker=dict(size=3, color="#1f77b4"),
                    ))
                if mask_anom.any():
                    fig2.add_trace(go.Scatter3d(
                        x=X_3d[mask_anom, 0],
                        y=X_3d[mask_anom, 1],
                        z=X_3d[mask_anom, 2],
                        mode="markers",
                        name="Anomalous windows",
                        marker=dict(size=4, color="#d62728"),
                    ))
            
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
            
            st.plotly_chart(fig2, use_container_width=True)
        
        else:  # 2D t-SNE
            st.info("⏳ t-SNE computation may take a few seconds...")
            tsne = TSNE(
                n_components=2,
                perplexity=30,
                learning_rate="auto",
                init="random",
                random_state=42,
            )
            X_2d = tsne.fit_transform(X)
            
            fig2 = go.Figure()
            
            if color_mode == "Fault/normal name":
                unique_labels = np.unique(labels_all)
                for lab in unique_labels:
                    mask = labels_all == lab
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask, 0],
                        y=X_2d[mask, 1],
                        mode="markers",
                        name=str(lab),
                        marker=dict(size=5),
                    ))
            else:
                mask_norm = ~is_anom_all
                mask_anom = is_anom_all
                
                if mask_norm.any():
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask_norm, 0],
                        y=X_2d[mask_norm, 1],
                        mode="markers",
                        name="Normal windows",
                        marker=dict(size=5, color="#1f77b4"),
                    ))
                if mask_anom.any():
                    fig2.add_trace(go.Scattergl(
                        x=X_2d[mask_anom, 0],
                        y=X_2d[mask_anom, 1],
                        mode="markers",
                        name="Anomalous windows",
                        marker=dict(size=6, color="#d62728"),
                    ))
            
            fig2.update_layout(
                xaxis_title="t-SNE 1",
                yaxis_title="t-SNE 2",
                legend_title="Class",
                template="plotly_dark",
                height=500,
                title=f"2D t-SNE clustering for {dataset_name}",
            )
            
            st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
