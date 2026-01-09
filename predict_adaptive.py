from __future__ import annotations

"""
Adaptive prediction combining anomaly detection and fault classification.
Now includes explainability features, uncertainty quantification, logging, and monitoring.
"""

from pathlib import Path
from typing import Dict, Any
from datetime import datetime
import json

import numpy as np
import pandas as pd

from config import ANOMALY_FRACTION_LIMIT

# Confidence thresholds for overriding NORMAL decision
HIGH_CONFIDENCE_THRESHOLD = 0.85  # If classifier is 85%+ confident
MODERATE_CONFIDENCE_THRESHOLD = 0.70  # If classifier is 70%+ confident

# Anomalous fraction thresholds for override
LOW_ANOM_FRAC = 0.05  # 5% anomalous windows
MODERATE_ANOM_FRAC = 0.15  # 15% anomalous windows


def predict_adaptive(
    df: pd.DataFrame,
    file_name: str,
    dataset_name: str,
    threshold: float = None,
    anomaly_fraction_limit: float = None,
    include_explanation: bool = True,
    include_uncertainty: bool = True,
) -> Dict[str, Any]:
    """
    Adaptive prediction with hybrid decision logic, explainability, and uncertainty.
    
    Decision Rules:
    1. If anomalous_fraction >= ANOMALY_FRACTION_LIMIT (30%) → FAULTY
    2. Else if anomalous_fraction == 0.0 → Check fault classifier:
       - If confidence > 85% and predicted fault is not "normal" → FAULTY (override)
    3. Else if anomalous_fraction between 5-30% → Check fault classifier:
       - If confidence > 70% → FAULTY (override)
    4. Else → NORMAL
    
    Args:
        df: Input DataFrame with vibration data
        file_name: Name of the file being analyzed
        dataset_name: Dataset identifier
        threshold: Anomaly score threshold
        anomaly_fraction_limit: Fraction threshold for FAULTY classification
        include_explanation: Whether to generate explainability features
        include_uncertainty: Whether to compute uncertainty metrics
    
    Returns:
        Dict with prediction results, optional explanation, and optional uncertainty
    """
    from predict_core import run_prediction
    
    # ALWAYS run fault classification in adaptive mode
    result = run_prediction(
        df=df,
        file_name=file_name,
        dataset_name=dataset_name,
        threshold=threshold,
        anomaly_fraction_limit=anomaly_fraction_limit or ANOMALY_FRACTION_LIMIT,
        include_fault_classification=True,  # Force fault classification
    )
    
    decision = result["decision"]
    anom_frac = result["anomalous_fraction"]
    
    # If already FAULTY, no need to override
    if decision == "FAULTY":
        # Add explanation if requested
        if include_explanation:
            result = _add_explanation(result, df)
        
        # Add uncertainty if requested
        if include_uncertainty:
            result = _add_uncertainty(result)
        
        # Track confidence for monitoring
        _track_confidence(result)
        
        # Process alerts
        _process_alerts(result, file_name, dataset_name)
        
        # Log prediction for dashboard
        _log_prediction(result, file_name)
        
        return result
    
    # Check if fault_prediction exists
    if "fault_prediction" not in result or result["fault_prediction"] is None:
        # No fault prediction available, return as-is
        if include_explanation:
            result = _add_explanation(result, df)
        
        if include_uncertainty:
            result = _add_uncertainty(result)
        
        # Track confidence for monitoring
        _track_confidence(result)
        
        # Process alerts
        _process_alerts(result, file_name, dataset_name)
        
        # Log prediction for dashboard
        _log_prediction(result, file_name)
        
        return result
    
    # Apply adaptive logic for NORMAL classifications
    fault_pred = result["fault_prediction"]
    
    if "confidence" in fault_pred and "predicted_fault" in fault_pred:
        confidence = fault_pred["confidence"]
        predicted_fault = fault_pred["predicted_fault"]
        
        # Rule 1: Very low anomalous fraction but high classifier confidence
        if anom_frac < LOW_ANOM_FRAC and confidence > HIGH_CONFIDENCE_THRESHOLD:
            result["decision"] = "FAULTY"
            result["decision_override"] = True
            result["override_reason"] = (
                f"High fault confidence ({confidence:.1%}) despite "
                f"low anomalous fraction ({anom_frac:.1%}). "
                f"Predicted: {predicted_fault}"
            )
        
        # Rule 2: Moderate anomalous fraction with good classifier confidence
        elif LOW_ANOM_FRAC <= anom_frac < (anomaly_fraction_limit or ANOMALY_FRACTION_LIMIT):
            if confidence > MODERATE_CONFIDENCE_THRESHOLD:
                result["decision"] = "FAULTY"
                result["decision_override"] = True
                result["override_reason"] = (
                    f"Moderate fault confidence ({confidence:.1%}) with "
                    f"anomalous fraction ({anom_frac:.1%}). "
                    f"Predicted: {predicted_fault}"
                )
    
    # Add explanation if requested
    if include_explanation:
        result = _add_explanation(result, df)
    
    # Add uncertainty if requested
    if include_uncertainty:
        result = _add_uncertainty(result)
    
    # Track confidence for monitoring
    _track_confidence(result)
    
    # Process alerts
    _process_alerts(result, file_name, dataset_name)
    
    # Log prediction for dashboard
    _log_prediction(result, file_name)
    
    return result


def _add_explanation(result: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """
    Add explainability features to prediction result.
    
    Args:
        result: Prediction result dictionary
        df: Input DataFrame
    
    Returns:
        Result with explanation added
    """
    try:
        from explainer import explain_file_prediction
        
        explanation = explain_file_prediction(
            df=df,
            decision=result["decision"],
            fault_prediction=result.get("fault_prediction")
        )
        result["explanation"] = explanation
        
    except ImportError:
        # Explainer module not available
        result["explanation"] = {
            "error": "Explainer module not installed. Run: python compute_baseline.py"
        }
    except FileNotFoundError:
        # Baseline not computed
        result["explanation"] = {
            "error": "Baseline statistics not found. Run: python compute_baseline.py"
        }
    except Exception as e:
        # Any other error
        result["explanation"] = {
            "error": f"Could not generate explanation: {str(e)}"
        }
    
    return result


def _add_uncertainty(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add uncertainty quantification to prediction result.
    
    Args:
        result: Prediction result dictionary
    
    Returns:
        Result with uncertainty metrics added
    """
    try:
        from uncertainty import compute_prediction_uncertainty
        
        result = compute_prediction_uncertainty(result)
        
    except ImportError:
        # Uncertainty module not available
        result["anomaly_uncertainty"] = {"error": "Uncertainty module not available"}
        result["fault_uncertainty"] = None
        result["uncertainty_recommendation"] = "Uncertainty estimation unavailable"
    except Exception as e:
        # Any other error
        result["anomaly_uncertainty"] = {"error": f"Could not compute uncertainty: {str(e)}"}
        result["fault_uncertainty"] = None
        result["uncertainty_recommendation"] = "Uncertainty estimation failed"
    
    return result


def _track_confidence(result: Dict[str, Any]) -> None:
    """
    Track confidence for monitoring.
    
    Args:
        result: Prediction result dictionary
    """
    try:
        from model_monitor import ConfidenceTracker
        
        tracker = ConfidenceTracker()
        tracker.log_prediction(result)
    except Exception as e:
        # Don't crash if tracking fails
        pass


def _process_alerts(result: Dict[str, Any], file_name: str, dataset_name: str) -> None:
    """
    Process alerts for prediction.
    
    Args:
        result: Prediction result dictionary
        file_name: Name of the file being analyzed
        dataset_name: Dataset identifier
    """
    try:
        from alert_system import AlertManager
        
        alert_manager = AlertManager()
        alerts = alert_manager.process_prediction(result, file_name, dataset_name)
        
        if alerts:
            print(f"🚨 {len(alerts)} alert(s) triggered for {file_name}")
            for alert in alerts:
                print(f"   - {alert['severity']}: {alert['rule_name']}")
    except Exception as e:
        # Don't crash prediction if alerts fail
        pass


def _log_prediction(result: Dict[str, Any], file_name: str) -> None:
    """
    Log prediction to JSONL file for dashboard.
    
    Args:
        result: Prediction result dictionary
        file_name: Name of the file being analyzed
    """
    from config import PROJECT_ROOT
    
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / "prediction_log.jsonl"
    
    # Create log entry with essential information
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'file': file_name,
        'decision': result['decision'],
        'anomalous_fraction': float(result['anomalous_fraction']),
        'decision_override': result.get('decision_override', False),
    }
    
    # Add fault prediction if available
    if 'fault_prediction' in result and result['fault_prediction']:
        if 'predicted_fault' in result['fault_prediction']:
            log_entry['fault_prediction'] = {
                'predicted_fault': result['fault_prediction'].get('predicted_fault'),
                'confidence': float(result['fault_prediction'].get('confidence', 0))
            }
    
    # Add uncertainty if available
    if 'anomaly_uncertainty' in result and 'error' not in str(result['anomaly_uncertainty']):
        log_entry['anomaly_uncertainty'] = {
            'uncertainty_level': result['anomaly_uncertainty'].get('uncertainty_level')
        }
    
    try:
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry) + '\n')
    except Exception as e:
        # Silently fail - don't crash prediction if logging fails
        print(f"Warning: Could not log prediction: {e}")


def predict_csv_adaptive(
    csv_path: Path | str,
    dataset_name: str,
    threshold: float = None,
    anomaly_fraction_limit: float = None,
    include_explanation: bool = True,
    include_uncertainty: bool = True,
) -> Dict[str, Any]:
    """
    CLI-friendly wrapper for adaptive prediction.
    
    Args:
        csv_path: Path to CSV file
        dataset_name: Dataset identifier
        threshold: Anomaly score threshold
        anomaly_fraction_limit: Fraction threshold for FAULTY classification
        include_explanation: Whether to generate explainability features
        include_uncertainty: Whether to compute uncertainty metrics
    
    Returns:
        Dict with prediction results, optional explanation, and optional uncertainty
    """
    if isinstance(csv_path, str):
        csv_path = Path(csv_path)
    
    df = pd.read_csv(csv_path)
    
    return predict_adaptive(
        df=df,
        file_name=csv_path.name,
        dataset_name=dataset_name,
        threshold=threshold,
        anomaly_fraction_limit=anomaly_fraction_limit,
        include_explanation=include_explanation,
        include_uncertainty=include_uncertainty,
    )
