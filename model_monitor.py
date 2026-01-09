"""
Model performance monitoring, drift detection, and retraining triggers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json

import numpy as np
import pandas as pd
from scipy import stats


class FeatureDriftDetector:
    """Detects statistical drift in features."""
    
    def __init__(self, baseline_stats_path: Path = None):
        """
        Initialize drift detector.
        
        Args:
            baseline_stats_path: Path to baseline statistics file
        """
        from config import PROJECT_ROOT
        
        if baseline_stats_path is None:
            baseline_stats_path = PROJECT_ROOT / "models" / "baseline_stats.joblib"
        
        self.baseline_stats_path = baseline_stats_path
        self.baseline = self._load_baseline()
        self.drift_history = []
    
    def _load_baseline(self) -> Dict:
        """Load baseline statistics."""
        if not self.baseline_stats_path.exists():
            return {}
        
        try:
            import joblib
            return joblib.load(self.baseline_stats_path)
        except Exception as e:
            print(f"Warning: Could not load baseline: {e}")
            return {}
    
    def detect_drift(
        self,
        current_features: np.ndarray,
        threshold: float = 3.0
    ) -> Dict[str, Any]:
        """
        Detect feature drift using statistical tests.
        
        Args:
            current_features: Current feature matrix
            threshold: Z-score threshold for drift detection
            
        Returns:
            Drift detection results
        """
        if not self.baseline:
            return {"error": "No baseline statistics available"}
        
        feature_names = self.baseline.get("feature_names", [])
        baseline_means = self.baseline.get("feature_means", np.array([]))
        baseline_stds = self.baseline.get("feature_stds", np.array([]))
        
        if len(baseline_means) == 0:
            return {"error": "Baseline statistics invalid"}
        
        # Compute current statistics
        current_means = current_features.mean(axis=0)
        current_stds = current_features.std(axis=0)
        
        # Compute drift scores (z-scores)
        drift_scores = np.abs(current_means - baseline_means) / (baseline_stds + 1e-10)
        
        # Identify drifted features
        drifted = drift_scores > threshold
        drifted_features = [
            {
                "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
                "drift_score": float(drift_scores[i]),
                "baseline_mean": float(baseline_means[i]),
                "current_mean": float(current_means[i]),
                "change_percent": float((current_means[i] - baseline_means[i]) / (baseline_means[i] + 1e-10) * 100)
            }
            for i in range(len(drift_scores))
            if drifted[i]
        ]
        
        # Overall drift assessment
        max_drift = float(drift_scores.max())
        avg_drift = float(drift_scores.mean())
        
        drift_level = "NONE"
        if max_drift > threshold * 2:
            drift_level = "CRITICAL"
        elif max_drift > threshold:
            drift_level = "WARNING"
        
        result = {
            "timestamp": datetime.now().isoformat(),
            "drift_level": drift_level,
            "max_drift_score": max_drift,
            "avg_drift_score": avg_drift,
            "num_drifted_features": len(drifted_features),
            "drifted_features": sorted(drifted_features, key=lambda x: x["drift_score"], reverse=True)[:10],
            "requires_retraining": drift_level in ["WARNING", "CRITICAL"]
        }
        
        self.drift_history.append(result)
        
        return result


class ConfidenceTracker:
    """Tracks model confidence over time."""
    
    def __init__(self, log_dir: Path = None):
        """
        Initialize confidence tracker.
        
        Args:
            log_dir: Directory to store tracking logs
        """
        from config import PROJECT_ROOT
        
        if log_dir is None:
            log_dir = PROJECT_ROOT / "logs" / "confidence_tracking"
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "confidence_log.jsonl"
    
    def log_prediction(self, result: Dict[str, Any]) -> None:
        """Log prediction confidence."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "decision": result.get("decision"),
            "anomalous_fraction": result.get("anomalous_fraction")
        }
        
        # Add fault prediction confidence if available
        if "fault_prediction" in result and result["fault_prediction"]:
            log_entry["fault_confidence"] = result["fault_prediction"].get("confidence")
            log_entry["predicted_fault"] = result["fault_prediction"].get("predicted_fault")
        
        # Add uncertainty if available
        if "anomaly_uncertainty" in result:
            log_entry["uncertainty_level"] = result["anomaly_uncertainty"].get("uncertainty_level")
        
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            print(f"Warning: Could not log confidence: {e}")
    
    def get_confidence_trend(self, days: int = 7) -> Dict[str, Any]:
        """
        Get confidence trend over time.
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Confidence trend statistics
        """
        if not self.log_file.exists():
            return {"error": "No confidence log found"}
        
        cutoff = datetime.now() - timedelta(days=days)
        recent_entries = []
        
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        entry_time = datetime.fromisoformat(entry["timestamp"])
                        
                        if entry_time >= cutoff:
                            recent_entries.append(entry)
        except Exception as e:
            return {"error": f"Could not read log: {e}"}
        
        if not recent_entries:
            return {"error": "No recent entries found"}
        
        # Compute statistics
        confidences = [e.get("fault_confidence", 0) for e in recent_entries if "fault_confidence" in e]
        
        if not confidences:
            return {"error": "No confidence values found"}
        
        return {
            "num_predictions": len(recent_entries),
            "avg_confidence": float(np.mean(confidences)),
            "std_confidence": float(np.std(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
            "trend": "stable"  # Simplified for now
        }


class RetrainingTrigger:
    """Determines when model retraining is needed."""
    
    def __init__(self):
        self.drift_detector = FeatureDriftDetector()
        self.confidence_tracker = ConfidenceTracker()
    
    def check_retraining_needed(self) -> Dict[str, Any]:
        """
        Check if retraining is needed.
        
        Returns:
            Retraining recommendation
        """
        reasons = []
        
        # Check confidence trend
        confidence_trend = self.confidence_tracker.get_confidence_trend(days=7)
        if "avg_confidence" in confidence_trend:
            if confidence_trend["avg_confidence"] < 0.7:
                reasons.append("Low average confidence (< 70%)")
        
        # Check for drift (would need current features)
        # Simplified - just check if we have drift history
        if self.drift_detector.drift_history:
            recent_drift = self.drift_detector.drift_history[-1]
            if recent_drift.get("requires_retraining"):
                reasons.append(f"Feature drift detected ({recent_drift['drift_level']})")
        
        needs_retraining = len(reasons) > 0
        
        return {
            "needs_retraining": needs_retraining,
            "reasons": reasons,
            "recommendation": "Schedule retraining soon" if needs_retraining else "No retraining needed",
            "checked_at": datetime.now().isoformat()
        }


class ModelComparator:
    """A/B testing for model versions."""
    
    def __init__(self):
        self.results_a = []
        self.results_b = []
    
    def add_result(self, model_version: str, result: Dict[str, Any]) -> None:
        """Add prediction result for comparison."""
        if model_version == "A":
            self.results_a.append(result)
        elif model_version == "B":
            self.results_b.append(result)
    
    def compare(self) -> Dict[str, Any]:
        """
        Compare model performance.
        
        Returns:
            Comparison statistics
        """
        if not self.results_a or not self.results_b:
            return {"error": "Insufficient data for comparison"}
        
        # Compare detection rates
        faulty_a = sum(1 for r in self.results_a if r.get("decision") == "FAULTY")
        faulty_b = sum(1 for r in self.results_b if r.get("decision") == "FAULTY")
        
        detection_rate_a = faulty_a / len(self.results_a)
        detection_rate_b = faulty_b / len(self.results_b)
        
        # Compare confidences
        conf_a = [r["fault_prediction"]["confidence"] for r in self.results_a if "fault_prediction" in r]
        conf_b = [r["fault_prediction"]["confidence"] for r in self.results_b if "fault_prediction" in r]
        
        avg_conf_a = float(np.mean(conf_a)) if conf_a else 0.0
        avg_conf_b = float(np.mean(conf_b)) if conf_b else 0.0
        
        # Determine winner
        winner = "A" if avg_conf_a > avg_conf_b else "B"
        
        return {
            "model_a": {
                "samples": len(self.results_a),
                "detection_rate": detection_rate_a,
                "avg_confidence": avg_conf_a
            },
            "model_b": {
                "samples": len(self.results_b),
                "detection_rate": detection_rate_b,
                "avg_confidence": avg_conf_b
            },
            "winner": winner,
            "confidence_difference": abs(avg_conf_a - avg_conf_b)
        }
