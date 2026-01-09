# kpi_calculator.py
from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pandas as pd
from scipy import stats


class KPICalculator:
    """
    Complete KPI Calculator implementing all requirements from PDF.
    Includes 8 Anomaly Detection KPIs + Fault Classification KPIs.
    """
    
    def __init__(self, baseline_stats: Dict[str, Any] = None):
        """
        Args:
            baseline_stats: Dict with 'feature_means' and 'feature_stds' for drift analysis
        """
        self.baseline_stats = baseline_stats or {}
    
    # ========================================================================
    # PART A: ANOMALY DETECTION KPIs
    # ========================================================================
    
    def calculate_health_indicator(self, anomaly_score: float) -> Dict[str, Any]:
        """
        KPI 1: Health Indicator (0-100 scale)
        Formula: Health = ((score + 0.5) / 0.5) * 100
        
        Args:
            anomaly_score: Raw anomaly score from Isolation Forest
            
        Returns:
            Dict with health_index, state, action, and color
        """
        health = ((anomaly_score + 0.5) / 0.5) * 100
        health = max(0, min(100, health))
        
        # State classification per PDF requirements
        if health >= 80:
            state = "Normal"
            action = "No action"
            color = "green"
        elif 50 <= health < 80:
            state = "Early Degradation"
            action = "Increase monitoring"
            color = "orange"
        else:
            state = "Critical"
            action = "Immediate inspection"
            color = "red"
        
        return {
            "health_index": round(health, 2),
            "state": state,
            "action": action,
            "color": color
        }
    
    def calculate_anomaly_state_pattern(
        self,
        is_anom: np.ndarray
    ) -> Dict[str, Any]:
        """
        KPI 2: Anomaly State Pattern
        Classifies anomaly behavior: Sporadic, Repeated, or Persistent
        
        Args:
            is_anom: Boolean array of anomaly flags
            
        Returns:
            Dict with pattern classification, metrics, and severity
        """
        if len(is_anom) < 5:
            return {
                "pattern": "Insufficient Data",
                "severity": "Unknown",
                "anomaly_rate": 0.0,
                "max_streak": 0,
                "num_streaks": 0
            }
        
        # Calculate metrics
        total = len(is_anom)
        anomalous = int(np.sum(is_anom))
        anomaly_rate = (anomalous / total) * 100
        
        # Find streaks of consecutive anomalies
        streaks = []
        current_streak = 0
        
        for flag in is_anom:
            if flag:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        
        if current_streak > 0:
            streaks.append(current_streak)
        
        max_streak = max(streaks) if streaks else 0
        num_streaks = len(streaks)
        
        # Classify pattern per PDF
        if anomaly_rate < 10:
            pattern = "Normal"
            severity = "Good"
        elif anomaly_rate < 30 and max_streak < 5:
            pattern = "Sporadic Anomalies"
            severity = "Warning"
        elif anomaly_rate < 60 and num_streaks > 1:
            pattern = "Repeated Anomalies"
            severity = "Warning"
        else:
            pattern = "Persistent Anomalies"
            severity = "Critical"
        
        return {
            "pattern": pattern,
            "severity": severity,
            "anomaly_rate": round(anomaly_rate, 2),
            "max_streak": max_streak,
            "num_streaks": num_streaks,
            "total_windows": total,
            "anomalous_windows": anomalous
        }
    
    def calculate_time_in_current_state(
        self,
        current_state: str,
        state_start_time: datetime,
        current_time: datetime
    ) -> Dict[str, Any]:
        """
        KPI 3: Time in Current State
        Measures duration in current health state with threshold alerts
        
        Args:
            current_state: Current health state (Normal/Early Degradation/Critical)
            state_start_time: When current state began
            current_time: Current timestamp
            
        Returns:
            Dict with duration, alert status, and message
        """
        duration = current_time - state_start_time
        duration_minutes = duration.total_seconds() / 60
        
        # Alert thresholds per PDF
        alert = False
        message = "Normal operation"
        
        if current_state == "Critical" and duration_minutes > 5:
            alert = True
            message = f"⚠️ System in critical state for {duration_minutes:.1f} minutes"
        elif current_state == "Early Degradation" and duration_minutes > 30:
            alert = True
            message = f"⚠️ System degrading for {duration_minutes:.1f} minutes"
        
        return {
            "state": current_state,
            "duration_minutes": round(duration_minutes, 2),
            "duration_hours": round(duration_minutes / 60, 2),
            "alert": alert,
            "message": message
        }
    
    def calculate_rolling_anomaly_rate(
        self,
        is_anom: np.ndarray,
        window_size: int = 300  # 5 minutes at 1Hz
    ) -> Dict[str, Any]:
        """
        KPI 4: Rolling Anomaly Rate
        Percentage of anomalous windows in recent history with trend detection
        
        Args:
            is_anom: Boolean array of anomaly flags
            window_size: Number of recent windows to analyze
            
        Returns:
            Dict with anomaly rate and trend direction
        """
        recent = is_anom[-window_size:]
        rate = (recent.sum() / len(recent)) * 100 if len(recent) > 0 else 0.0
        
        # Trend: compare first half vs second half
        if len(recent) >= 20:
            mid = len(recent) // 2
            first_half_rate = (recent[:mid].sum() / mid) * 100
            second_half_rate = (recent[mid:].sum() / (len(recent) - mid)) * 100
            
            if second_half_rate > first_half_rate + 5:
                trend = "Increasing"
            elif second_half_rate < first_half_rate - 5:
                trend = "Decreasing"
            else:
                trend = "Stable"
        else:
            trend = "Insufficient data"
        
        return {
            "anomaly_rate_pct": round(rate, 2),
            "trend": trend
        }
    
    def calculate_minimum_health(
        self,
        health_history: List[float],
        timestamps: List[datetime],
        window_minutes: int = 30
    ) -> Dict[str, Any]:
        """
        KPI 5: Minimum Health (30 Minutes)
        Identifies worst health condition in recent window
        
        Args:
            health_history: List of health index values
            timestamps: Corresponding timestamps
            window_minutes: Time window to analyze
            
        Returns:
            Dict with minimum health and severity classification
        """
        if not health_history:
            return {
                "min_health": 100.0,
                "severity": "Unknown",
                "timestamp": None,
                "message": "No health history"
            }
        
        # Filter to recent window
        cutoff = timestamps[-1] - timedelta(minutes=window_minutes)
        recent_health = [
            h for h, t in zip(health_history, timestamps)
            if t >= cutoff
        ]
        
        if not recent_health:
            recent_health = health_history[-10:]  # Fallback to last 10
        
        min_health = min(recent_health)
        
        # Classify severity per PDF
        if min_health >= 80:
            severity = "Good"
            message = "No significant degradation"
        elif min_health >= 60:
            severity = "Moderate"
            message = "Minor degradation event detected"
        else:
            severity = "Severe Event"
            message = f"⚠️ Critical degradation event: {min_health:.1f}% health"
        
        return {
            "min_health": round(min_health, 2),
            "severity": severity,
            "window_minutes": window_minutes,
            "message": message
        }
    
    def calculate_daily_anomaly_events(
        self,
        decisions: List[str],
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        KPI 6: Daily Anomaly Event Count
        Counts Normal → Faulty → Normal transitions
        
        Args:
            decisions: List of recent decisions ("NORMAL" or "FAULTY")
            hours: Time window to analyze
            
        Returns:
            Dict with event count and transition details
        """
        if len(decisions) < 3:
            return {
                "event_count": 0,
                "message": "Insufficient data"
            }
        
        # Find transitions: Normal → Faulty → Normal
        events = 0
        in_anomaly = False
        
        for decision in decisions:
            if decision == "FAULTY" and not in_anomaly:
                # Start of anomaly event
                in_anomaly = True
            elif decision == "NORMAL" and in_anomaly:
                # End of anomaly event - count it
                events += 1
                in_anomaly = False
        
        return {
            "event_count": events,
            "window_hours": hours,
            "message": f"{events} anomaly events in last {hours}h"
        }
    
    def calculate_degradation_slope(
        self,
        health_history: List[float],
        timestamps: List[datetime]
    ) -> Dict[str, Any]:
        """
        KPI 7: Degradation Slope
        Linear regression on health indices over time
        
        Args:
            health_history: List of health index values
            timestamps: Corresponding timestamps
            
        Returns:
            Dict with slope, R², trend classification, and predictions
        """
        if len(health_history) < 10:
            return {
                "slope": 0.0,
                "r_squared": 0.0,
                "trend": "Insufficient data",
                "predictions": {}
            }
        
        # Convert timestamps to hours since first
        t0 = timestamps[0]
        hours = np.array([(t - t0).total_seconds() / 3600 for t in timestamps])
        health = np.array(health_history)
        
        # Linear regression: y = mx + c
        slope, intercept, r_value, p_value, std_err = stats.linregress(hours, health)
        r_squared = r_value ** 2
        
        # Classify trend per PDF
        if slope < -2:
            trend = "Rapid Degradation"
        elif slope < -0.5:
            trend = "Degrading"
        elif slope > 0.5:
            trend = "Improving"
        else:
            trend = "Stable"
        
        # Predictions for future time points
        future_hours = [1, 4, 8, 24]
        predictions = {}
        for h in future_hours:
            pred_health = intercept + slope * (hours[-1] + h)
            predictions[f"{h}h_ahead"] = max(0, min(100, round(pred_health, 2)))
        
        return {
            "slope": round(slope, 4),
            "slope_per_hour": round(slope, 4),
            "r_squared": round(r_squared, 3),
            "trend": trend,
            "predictions": predictions
        }
    
    def calculate_feature_drift(
        self,
        current_features: np.ndarray,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        KPI 8: Feature Drift Analysis
        Z-score comparison with baseline statistics
        
        Args:
            current_features: Array of current feature values
            feature_names: List of feature names
            
        Returns:
            Dict with drift analysis and severity classification
        """
        if not self.baseline_stats or "feature_means" not in self.baseline_stats:
            return {
                "drift_detected": False,
                "overall_severity": "Unknown",
                "max_z_score": 0.0,
                "message": "No baseline available"
            }
        
        baseline_means = self.baseline_stats.get("feature_means", {})
        baseline_stds = self.baseline_stats.get("feature_stds", {})
        
        drifts = {}
        z_scores = []
        
        for i, name in enumerate(feature_names):
            if name in baseline_means and name in baseline_stds:
                mean = baseline_means[name]
                std = baseline_stds[name]
                
                if std > 1e-10:  # Avoid division by zero
                    z = abs((current_features[i] - mean) / std)
                    z_scores.append(z)
                    
                    # Classify severity per PDF thresholds
                    if z > 3:
                        severity = "Critical"
                    elif z > 2:
                        severity = "High"
                    elif z > 1:
                        severity = "Medium"
                    else:
                        severity = "Low"
                    
                    drifts[name] = {
                        "z_score": round(z, 2),
                        "severity": severity,
                        "current_value": round(current_features[i], 4),
                        "baseline_mean": round(mean, 4)
                    }
        
        # Overall drift assessment
        max_z = max(z_scores) if z_scores else 0.0
        
        if max_z > 3:
            overall = "Critical"
        elif max_z > 2:
            overall = "High"
        elif max_z > 1:
            overall = "Medium"
        else:
            overall = "Low"
        
        drift_detected = max_z > 2.0
        
        # Count features by severity
        severity_counts = {
            "Critical": sum(1 for d in drifts.values() if d["severity"] == "Critical"),
            "High": sum(1 for d in drifts.values() if d["severity"] == "High"),
            "Medium": sum(1 for d in drifts.values() if d["severity"] == "Medium"),
            "Low": sum(1 for d in drifts.values() if d["severity"] == "Low")
        }
        
        return {
            "drift_detected": drift_detected,
            "overall_severity": overall,
            "max_z_score": round(max_z, 2),
            "drift_features": drifts,
            "severity_counts": severity_counts,
            "features_analyzed": len(z_scores),
            "message": f"{overall} drift detected" if drift_detected else "No drift"
        }
    
    # ========================================================================
    # PART B: FAULT CLASSIFICATION KPIs
    # ========================================================================
    
    def calculate_diagnosis_stability(
        self,
        recent_predictions: List[str],
        window: int = 10
    ) -> Dict[str, Any]:
        """
        Diagnosis Stability
        Measures consistency of fault predictions over recent windows
        
        Args:
            recent_predictions: List of recent fault type predictions
            window: Number of recent predictions to analyze
            
        Returns:
            Dict with stability percentage and consistency status
        """
        if len(recent_predictions) < 2:
            return {
                "stability_pct": 100.0,
                "status": "Single prediction",
                "most_common_fault": recent_predictions[0] if recent_predictions else "Unknown"
            }
        
        recent = recent_predictions[-window:]
        fault_counts = pd.Series(recent).value_counts()
        most_common = fault_counts.iloc[0]
        most_common_fault = fault_counts.index[0]
        
        stability = (most_common / len(recent)) * 100
        
        # Classify consistency
        if stability >= 90:
            status = "Highly Stable"
        elif stability >= 70:
            status = "Stable"
        elif stability >= 50:
            status = "Moderately Stable"
        else:
            status = "Unstable"
        
        return {
            "stability_pct": round(stability, 2),
            "status": status,
            "most_common_fault": most_common_fault,
            "prediction_count": len(recent),
            "message": f"{status}: {stability:.1f}% agreement on {most_common_fault}"
        }
    
    def calculate_fault_severity(
        self,
        predicted_fault: str,
        confidence: float
    ) -> Dict[str, Any]:
        """
        Fault Severity Distribution
        Categorizes fault by confidence and criticality
        
        Args:
            predicted_fault: Fault type prediction
            confidence: Prediction confidence (0-1)
            
        Returns:
            Dict with severity classification and recommended action
        """
        # Define critical fault types
        critical_faults = {
            "Inner Race Fault",
            "Outer Race Fault",
            "Bearing Fault"
        }
        
        # Check if fault is critical
        is_critical = any(cf in predicted_fault for cf in critical_faults)
        
        # Classify severity
        if is_critical and confidence >= 0.7:
            severity = "Critical"
            action = "Immediate inspection required"
        elif is_critical or confidence >= 0.8:
            severity = "High"
            action = "Schedule inspection soon"
        elif confidence >= 0.5:
            severity = "Medium"
            action = "Monitor closely"
        else:
            severity = "Low"
            action = "Continue monitoring"
        
        return {
            "severity": severity,
            "is_critical_fault": is_critical,
            "confidence": round(confidence * 100, 1),
            "action": action
        }
