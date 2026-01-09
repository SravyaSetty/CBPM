# advanced_kpis.py
"""
Advanced KPI calculators for degradation analysis and feature drift.
Implements KPI 7 (Degradation Slope) and KPI 8 (Feature Drift Analysis).
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
from scipy import stats
from datetime import datetime


class DegradationAnalyzer:
    """
    KPI 7: Degradation Slope Analysis
    Uses linear regression to detect health degradation trends.
    """
    
    def __init__(self, min_points: int = 10):
        """
        Args:
            min_points: Minimum data points required for analysis
        """
        self.min_points = min_points
    
    def calculate_degradation_slope(
        self,
        timestamps: List[datetime],
        health_indices: List[float]
    ) -> Dict[str, Any]:
        """
        Calculate degradation slope using linear regression.
        
        Args:
            timestamps: List of observation timestamps
            health_indices: Corresponding health index values (0-100)
            
        Returns:
            Dict with slope, R², trend classification, and predictions
        """
        if len(health_indices) < self.min_points:
            return {
                "slope": 0.0,
                "r_squared": 0.0,
                "trend": "Insufficient Data",
                "trend_emoji": "⏸️",
                "points_per_hour": 0.0,
                "message": f"Need {self.min_points} points, have {len(health_indices)}"
            }
        
        # Convert timestamps to hours since first observation
        time_hours = np.array([
            (t - timestamps[0]).total_seconds() / 3600
            for t in timestamps
        ])
        
        health_array = np.array(health_indices)
        
        # Perform linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            time_hours, health_array
        )
        
        r_squared = r_value ** 2
        
        # Classify trend
        trend, emoji = self._classify_trend(slope, r_squared)
        
        # Calculate predictions
        future_hours = [1, 4, 8, 24]  # 1h, 4h, 8h, 24h ahead
        predictions = {}
        
        for h in future_hours:
            predicted_health = intercept + slope * (time_hours[-1] + h)
            predictions[f"{h}h_ahead"] = max(0, min(100, predicted_health))
        
        return {
            "slope": float(slope),
            "slope_per_hour": float(slope),  # Points per hour
            "intercept": float(intercept),
            "r_squared": float(r_squared),
            "p_value": float(p_value),
            "std_error": float(std_err),
            "trend": trend,
            "trend_emoji": emoji,
            "data_points": len(health_indices),
            "time_span_hours": float(time_hours[-1]),
            "predictions": predictions,
            "message": self._get_trend_message(slope, r_squared)
        }
    
    def _classify_trend(self, slope: float, r_squared: float) -> Tuple[str, str]:
        """
        Classify degradation trend.
        
        Returns:
            (trend_name, emoji)
        """
        # Low R² means unreliable trend
        if r_squared < 0.3:
            return "Unstable/Noisy", "📊"
        
        # Classify based on slope
        if slope > 1.0:
            return "Improving", "📈"
        elif slope > -0.5:
            return "Stable", "➡️"
        elif slope > -2.0:
            return "Degrading", "📉"
        else:
            return "Rapid Degradation", "🔴"
    
    def _get_trend_message(self, slope: float, r_squared: float) -> str:
        """Generate human-readable message about trend."""
        if r_squared < 0.3:
            return "Data too noisy for reliable trend analysis"
        
        if slope > 1.0:
            return f"System health improving at {slope:.2f} points/hour"
        elif slope > -0.5:
            return "System health is stable"
        elif slope > -2.0:
            return f"System degrading at {abs(slope):.2f} points/hour"
        else:
            return f"⚠️ Rapid degradation: {abs(slope):.2f} points/hour"


class FeatureDriftAnalyzer:
    """
    KPI 8: Feature Drift Analysis
    Compares current features with baseline using Z-scores.
    """
    
    def __init__(self, baseline_stats: Dict[str, Any]):
        """
        Args:
            baseline_stats: Dict with feature means and stds from baseline
        """
        self.baseline_stats = baseline_stats
        self.feature_names = list(baseline_stats.get("feature_means", {}).keys())
    
    def calculate_feature_drift(
        self,
        current_features: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Calculate Z-scores for feature drift detection.
        
        Args:
            current_features: Dict of current feature values
            
        Returns:
            Dict with drift analysis and severity classification
        """
        if not self.baseline_stats or "feature_means" not in self.baseline_stats:
            return {
                "drift_detected": False,
                "severity": "Unknown",
                "message": "No baseline statistics available",
                "features": {}
            }
        
        baseline_means = self.baseline_stats["feature_means"]
        baseline_stds = self.baseline_stats["feature_stds"]
        
        # Calculate Z-scores for each feature
        feature_drifts = {}
        z_scores = []
        
        for feature_name, current_value in current_features.items():
            if feature_name not in baseline_means:
                continue
            
            mean = baseline_means[feature_name]
            std = baseline_stds[feature_name]
            
            # Avoid division by zero
            if std < 1e-10:
                z_score = 0.0
            else:
                z_score = (current_value - mean) / std
            
            severity = self._classify_drift_severity(abs(z_score))
            
            feature_drifts[feature_name] = {
                "z_score": float(z_score),
                "baseline_mean": float(mean),
                "baseline_std": float(std),
                "current_value": float(current_value),
                "severity": severity,
                "drift_detected": abs(z_score) > 2.0
            }
            
            z_scores.append(abs(z_score))
        
        # Overall drift assessment
        max_z = max(z_scores) if z_scores else 0.0
        mean_z = np.mean(z_scores) if z_scores else 0.0
        
        overall_severity = self._classify_drift_severity(max_z)
        drift_detected = max_z > 2.0
        
        # Count features by severity
        severity_counts = {
            "Critical": sum(1 for f in feature_drifts.values() if f["severity"] == "Critical"),
            "High": sum(1 for f in feature_drifts.values() if f["severity"] == "High"),
            "Medium": sum(1 for f in feature_drifts.values() if f["severity"] == "Medium"),
            "Low": sum(1 for f in feature_drifts.values() if f["severity"] == "Low")
        }
        
        return {
            "drift_detected": drift_detected,
            "overall_severity": overall_severity,
            "max_z_score": float(max_z),
            "mean_z_score": float(mean_z),
            "features_analyzed": len(feature_drifts),
            "severity_counts": severity_counts,
            "features": feature_drifts,
            "message": self._get_drift_message(overall_severity, severity_counts)
        }
    
    def _classify_drift_severity(self, abs_z_score: float) -> str:
        """
        Classify drift severity based on Z-score magnitude.
        
        Thresholds from PDF:
        - |Z| > 3: Critical
        - 2 < |Z| ≤ 3: High
        - 1 < |Z| ≤ 2: Medium
        - |Z| ≤ 1: Low
        """
        if abs_z_score > 3.0:
            return "Critical"
        elif abs_z_score > 2.0:
            return "High"
        elif abs_z_score > 1.0:
            return "Medium"
        else:
            return "Low"
    
    def _get_drift_message(
        self,
        severity: str,
        counts: Dict[str, int]
    ) -> str:
        """Generate human-readable drift message."""
        if severity == "Critical":
            return f"⚠️ Critical feature drift detected ({counts['Critical']} features)"
        elif severity == "High":
            return f"High feature drift ({counts['High']} features)"
        elif severity == "Medium":
            return f"Moderate drift detected ({counts['Medium']} features)"
        else:
            return "Features within normal range"


class FaultStabilityAnalyzer:
    """
    Part B: Diagnosis Stability
    Measures consistency of fault predictions over time.
    """
    
    def __init__(self, window_size: int = 10):
        """
        Args:
            window_size: Number of recent predictions to analyze
        """
        self.window_size = window_size
    
    def calculate_diagnosis_stability(
        self,
        recent_predictions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculate stability of fault diagnosis.
        
        Args:
            recent_predictions: List of recent fault predictions
                Each dict should have: predicted_fault, confidence
            
        Returns:
            Dict with stability metrics
        """
        if len(recent_predictions) < 3:
            return {
                "stability_percent": 0.0,
                "most_common_fault": "Unknown",
                "consistency": "Insufficient Data",
                "prediction_count": len(recent_predictions)
            }
        
        # Count fault type occurrences
        fault_counts = {}
        for pred in recent_predictions[-self.window_size:]:
            fault_type = pred.get("predicted_fault", "Unknown")
            fault_counts[fault_type] = fault_counts.get(fault_type, 0) + 1
        
        # Find most common fault
        most_common = max(fault_counts, key=fault_counts.get)
        most_common_count = fault_counts[most_common]
        total = len(recent_predictions[-self.window_size:])
        
        stability_percent = (most_common_count / total) * 100
        
        # Classify consistency
        if stability_percent >= 90:
            consistency = "Highly Stable"
        elif stability_percent >= 70:
            consistency = "Stable"
        elif stability_percent >= 50:
            consistency = "Moderately Stable"
        else:
            consistency = "Unstable"
        
        return {
            "stability_percent": stability_percent,
            "most_common_fault": most_common,
            "consistency": consistency,
            "fault_distribution": fault_counts,
            "prediction_count": total,
            "message": f"{consistency}: {stability_percent:.1f}% agreement on {most_common}"
        }
