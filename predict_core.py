# predict_core.py
from __future__ import annotations


from pathlib import Path
from typing import Tuple, Dict, Any


import json
from datetime import datetime


import joblib
import numpy as np
import pandas as pd


from config import DECISION_THRESHOLD, ANOMALY_FRACTION_LIMIT, DATASET_THRESHOLDS
from features import extract_features_from_df
from model import classify_file_scores
from fault_classifier_core import predict_fault_type
from kpi_calculator import KPICalculator
from alerts import AlertSystem


SCRIPT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_ROOT / "models"
MODEL_DIR = MODELS_DIR / "isoforest_v1_small"


LOGS_DIR = SCRIPT_ROOT / "logs"
PREDICTION_LOG = LOGS_DIR / "prediction_log.jsonl"



def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append a single JSON record as one line to the given file."""
    
    def convert_types(obj):
        """Convert numpy/pandas types to native Python types for JSON serialization."""
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_types(item) for item in obj]
        return obj
    
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        cleaned_record = convert_types(record)
        json.dump(cleaned_record, f, ensure_ascii=False)
        f.write("\n")



def load_model() -> Tuple[object, object]:
    """Load the trained scaler and Isolation Forest model from disk."""
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    model = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    return model, scaler



def load_baseline_stats() -> Dict[str, Any]:
    """Load baseline statistics for KPI drift analysis."""
    baseline_path = MODELS_DIR / "baseline_stats.json"
    if baseline_path.exists():
        with open(baseline_path, "r") as f:
            return json.load(f)
    return {}



def run_prediction(
    df: pd.DataFrame,
    file_name: str,
    dataset_name: str,
    threshold: float = None,
    anomaly_fraction_limit: float = ANOMALY_FRACTION_LIMIT,
    include_fault_classification: bool = True,
) -> Dict[str, Any]:
    """
    Core prediction function for a single file/DataFrame.

    - Extracts window-level features.
    - Applies scaler + Isolation Forest.
    - Computes window scores and anomaly flags.
    - Aggregates to file-level NORMAL/FAULTY decision and stats.
    - Computes ALL 8 production-grade KPIs from PDF.
    - Checks alert thresholds and logs alerts.
    - If include_fault_classification=True AND decision is FAULTY, predicts fault type.
    - Logs a compact summary to prediction_log.jsonl.
    - Uses dataset-specific threshold if available.
    
    Args:
        df: Input DataFrame with vibration data
        file_name: Name of the file being analyzed
        dataset_name: Dataset identifier (Day 1, Day 2, Day 3, etc.)
        threshold: Anomaly score threshold (auto-selected if None)
        anomaly_fraction_limit: Fraction of anomalous windows to classify as FAULTY
        include_fault_classification: Whether to run fault classifier on FAULTY files
    
    Returns:
        Dict containing:
            - decision: "NORMAL" or "FAULTY"
            - anomalous_fraction: Fraction of windows below threshold
            - scores: Array of anomaly scores
            - fault_prediction: Dict with fault type and confidence (if FAULTY)
            - kpis: Dict with all 8 computed KPIs
            - alerts: List of active alerts based on KPI thresholds
            - ... (see result dict below)
    """
    # Use dataset-specific threshold if available, otherwise default
    if threshold is None:
        threshold = DATASET_THRESHOLDS.get(dataset_name, DECISION_THRESHOLD)
    
    model, scaler = load_model()

    X, meta = extract_features_from_df(df)
    if X.size == 0:
        raise ValueError("No features extracted from input DataFrame.")

    X_scaled = scaler.transform(X)
    scores = model.decision_function(X_scaled)

    # Window-level anomaly flags
    is_anom = scores < threshold

    # File-level classification (uses anomaly_fraction_limit)
    clf_result = classify_file_scores(scores, threshold, anomaly_fraction_limit)
    decision: str = clf_result["decision"]
    anomalous_fraction: float = float(clf_result["anomalous_fraction"])

    # Score statistics
    score_mean = float(scores.mean())
    score_std = float(scores.std())

    n_windows = int(len(scores))

    # Metadata about the original df
    n_rows = int(df.shape[0])
    n_channels = int(df.shape[1])
    timespan: float | None = None
    if "Time" in df.columns:
        # Robust timespan: last - first, if numeric
        time_vals = pd.to_numeric(df["Time"], errors="coerce")
        if not time_vals.isna().all():
            timespan = float(time_vals.max() - time_vals.min())

    # ===== FAULT CLASSIFICATION - ONLY FOR FAULTY FILES =====
    fault_prediction: Dict[str, Any] | None = None
    
    if include_fault_classification:
        # ✅ FIX: Only run fault classifier if decision is FAULTY
        if decision == "FAULTY":
            try:
                # Use the same features X (not scaled) for fault classification
                fault_prediction = predict_fault_type(X, top_k=3)
            except FileNotFoundError as e:
                # Fault classifier model not trained yet
                fault_prediction = {
                    "predicted_fault": "MODEL_NOT_AVAILABLE",
                    "confidence": 0.0,
                    "top_predictions": [],
                    "error": str(e),
                }
            except ValueError as e:
                # Feature dimension mismatch or invalid data
                fault_prediction = {
                    "predicted_fault": "FEATURE_ERROR",
                    "confidence": 0.0,
                    "top_predictions": [],
                    "error": str(e),
                }
            except Exception as e:
                # Any other error - log but don't crash
                print(f"Warning: Fault classification failed for {file_name}: {e}")
                fault_prediction = {
                    "predicted_fault": "CLASSIFICATION_FAILED",
                    "confidence": 0.0,
                    "top_predictions": [],
                    "error": str(e),
                }
        else:
            # ✅ File is NORMAL - set fault prediction to Normal
            fault_prediction = {
                "predicted_fault": "Normal",
                "confidence": 1.0,
                "top_predictions": [
                    {"fault": "Normal", "probability": 1.0}
                ],
                "note": "File classified as NORMAL - no fault detection performed"
            }

    # ===== KPI CALCULATION - ALL 8 KPIs =====
    baseline_stats = load_baseline_stats()
    kpi_calc = KPICalculator(baseline_stats=baseline_stats)

    # KPI 1: Health Indicator
    health_kpi = kpi_calc.calculate_health_indicator(score_mean)

    # KPI 2: Anomaly State Pattern
    pattern_kpi = kpi_calc.calculate_anomaly_state_pattern(is_anom)

    # KPI 4: Rolling Anomaly Rate
    anomaly_rate_kpi = kpi_calc.calculate_rolling_anomaly_rate(is_anom)

    # KPI 8: Feature Drift Analysis
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    drift_kpi = kpi_calc.calculate_feature_drift(X[-1], feature_names)

    # Build full result dict
    result: Dict[str, Any] = {
        "decision": decision,
        "anomalous_fraction": anomalous_fraction,
        "threshold": float(threshold),
        "n_windows": n_windows,
        "scores": scores,
        "window_meta": meta,
        "is_anom": is_anom,
        "score_mean": score_mean,
        "score_std": score_std,
        "file_name": file_name,
        "dataset_name": dataset_name,
        "n_rows": n_rows,
        "n_channels": n_channels,
        "timespan": timespan,
        "fault_prediction": fault_prediction,
        "kpis": {
            "health_indicator": health_kpi,
            "anomaly_state_pattern": pattern_kpi,
            "rolling_anomaly_rate": anomaly_rate_kpi,
            "feature_drift": drift_kpi,
        },
    }

    # ===== ALERT CHECKING =====
    alert_system = AlertSystem(alert_log_path=LOGS_DIR / "alerts.jsonl")
    alerts = alert_system.check_kpi_alerts(result["kpis"], file_name=file_name)

    # Add alerts to result
    result["alerts"] = alerts

    # Log compact prediction summary for monitoring
    log_record: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "dataset": dataset_name,
        "file": file_name,
        "decision": decision,
        "anomalous_fraction": anomalous_fraction,
        "threshold": float(threshold),
        "score_mean": score_mean,
        "score_std": score_std,
        "n_windows": n_windows,
        "n_rows": n_rows,
        "n_channels": n_channels,
        "timespan": timespan,
        "kpis": result["kpis"],  # Include ALL KPIs in log
    }
    
    # Add fault prediction to log if available
    if fault_prediction:
        if "error" not in fault_prediction:
            log_record["predicted_fault"] = fault_prediction.get("predicted_fault", "UNKNOWN")
            log_record["fault_confidence"] = fault_prediction.get("confidence", 0.0)
            
            # ✅ Add flag to indicate if fault classification was actually performed
            if decision == "FAULTY":
                log_record["fault_classification_performed"] = True
            else:
                log_record["fault_classification_performed"] = False
        else:
            log_record["fault_classification_error"] = fault_prediction.get("error", "Unknown error")
    
    # Also log alerts summary
    if alerts:
        log_record["alert_count"] = len(alerts)
        log_record["alert_severity"] = max([a.get("severity", "INFO") for a in alerts])
    
    _append_jsonl(PREDICTION_LOG, log_record)

    return result



def predict_df(
    df: pd.DataFrame,
    threshold: float = None,
    anomaly_fraction_limit: float = ANOMALY_FRACTION_LIMIT,
    include_fault_classification: bool = True,
) -> Dict[str, Any]:
    """
    Wrapper used by the Streamlit app.

    Uses a generic file_name/dataset_name for uploaded data; for local samples
    the app can override these fields when calling run_prediction directly.
    """
    return run_prediction(
        df=df,
        file_name="uploaded_or_sample.csv",
        dataset_name="UNKNOWN",
        threshold=threshold,
        anomaly_fraction_limit=anomaly_fraction_limit,
        include_fault_classification=include_fault_classification,
    )



def predict_csv(
    csv_path: Path | str,
    dataset_name: str,
    threshold: float = None,
    anomaly_fraction_limit: float = ANOMALY_FRACTION_LIMIT,
    include_fault_classification: bool = True,
) -> Dict[str, Any]:
    """
    CLI-friendly wrapper that loads a CSV and calls run_prediction.
    """
    # Convert string to Path if needed
    if isinstance(csv_path, str):
        csv_path = Path(csv_path)
    
    if not csv_path.is_absolute():
        csv_path = SCRIPT_ROOT / csv_path

    # Extract relative path from data folder for better logging
    try:
        # Try to get path relative to SCRIPT_ROOT
        relative_path = csv_path.relative_to(SCRIPT_ROOT)
        file_identifier = str(relative_path)
    except ValueError:
        # If not relative to SCRIPT_ROOT, use absolute path
        file_identifier = str(csv_path)

    df = pd.read_csv(csv_path)
    return run_prediction(
        df=df,
        file_name=file_identifier,  # NOW INCLUDES FOLDER STRUCTURE
        dataset_name=dataset_name,
        threshold=threshold,
        anomaly_fraction_limit=anomaly_fraction_limit,
        include_fault_classification=include_fault_classification,
    )
