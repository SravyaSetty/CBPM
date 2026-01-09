# alerts.py
"""
KPI-based alert system for CBPM monitoring.
"""

from __future__ import annotations
from typing import List, Dict, Any
from datetime import datetime
import json
from pathlib import Path


class AlertSystem:
    """Production alert system with configurable thresholds."""
    
    def __init__(self, alert_log_path: Path = None):
        """
        Args:
            alert_log_path: Path to log alerts (optional)
        """
        self.alert_log_path = alert_log_path
        if alert_log_path:
            alert_log_path.parent.mkdir(parents=True, exist_ok=True)
    
    def check_kpi_alerts(self, kpis: Dict[str, Any], file_name: str = "") -> List[str]:
        """
        Check KPI thresholds and generate alerts.
        
        Args:
            kpis: Dictionary containing all KPIs from predict_core
            file_name: Name of file being analyzed
        
        Returns:
            List of alert messages
        """
        alerts = []
        
        # KPI 1: Health Indicator
        health = kpis.get("health_indicator", {})
        health_index = health.get("health_index", 100)
        
        if health_index < 50:
            alerts.append({
                "severity": "CRITICAL",
                "icon": "🚨",
                "message": f"Health index critically low: {health_index:.1f}%",
                "action": health.get("action", "Immediate inspection required")
            })
        elif health_index < 80:
            alerts.append({
                "severity": "WARNING",
                "icon": "⚠️",
                "message": f"Health degradation detected: {health_index:.1f}%",
                "action": health.get("action", "Increase monitoring frequency")
            })
        
        # KPI 4: Rolling Anomaly Rate
        anomaly_rate = kpis.get("rolling_anomaly_rate", {})
        rate = anomaly_rate.get("anomaly_rate_pct", 0)
        trend = anomaly_rate.get("trend", "Unknown")
        
        if rate > 30:
            alerts.append({
                "severity": "CRITICAL",
                "icon": "🔴",
                "message": f"High anomaly rate: {rate:.1f}% (Trend: {trend})",
                "action": "Check for persistent faults"
            })
        elif rate > 15:
            alerts.append({
                "severity": "WARNING",
                "icon": "🟡",
                "message": f"Elevated anomaly rate: {rate:.1f}% (Trend: {trend})",
                "action": "Monitor closely"
            })
        
        # KPI 8: Feature Drift
        drift = kpis.get("feature_drift", {})
        overall_drift = drift.get("overall_drift", "Low")
        
        if overall_drift == "Critical":
            alerts.append({
                "severity": "CRITICAL",
                "icon": "⚠️",
                "message": f"Critical feature drift detected (Z > 3)",
                "action": "Validate sensor calibration"
            })
        elif overall_drift == "High":
            alerts.append({
                "severity": "WARNING",
                "icon": "📊",
                "message": f"High feature drift (Z > 2)",
                "action": "Review operating conditions"
            })
        
        # Log alerts if path provided
        if alerts and self.alert_log_path:
            self._log_alerts(alerts, file_name, kpis)
        
        return alerts
    
    def _log_alerts(
        self,
        alerts: List[Dict[str, str]],
        file_name: str,
        kpis: Dict[str, Any]
    ) -> None:
        """Log alerts to file with timestamp."""
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "file": file_name,
            "alerts": alerts,
            "kpis_snapshot": {
                "health_index": kpis.get("health_indicator", {}).get("health_index"),
                "anomaly_rate": kpis.get("rolling_anomaly_rate", {}).get("anomaly_rate_pct"),
                "drift": kpis.get("feature_drift", {}).get("overall_drift"),
            }
        }
        
        with open(self.alert_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    def format_alerts(self, alerts: List[Dict[str, str]]) -> str:
        """Format alerts for display."""
        if not alerts:
            return "✅ All systems normal"
        
        formatted = []
        for alert in alerts:
            icon = alert.get("icon", "ℹ️")
            severity = alert.get("severity", "INFO")
            message = alert.get("message", "")
            action = alert.get("action", "")
            
            formatted.append(f"{icon} **{severity}**: {message}\n   → {action}")
        
        return "\n\n".join(formatted)


def check_kpi_alerts(kpis: Dict[str, Any]) -> List[str]:
    """
    Simple function version for backward compatibility.
    Returns list of alert strings.
    """
    alert_system = AlertSystem()
    alerts = alert_system.check_kpi_alerts(kpis)
    return [f"{a['icon']} {a['severity']}: {a['message']}" for a in alerts]
