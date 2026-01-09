"""
Alert and notification system for CBPM anomaly detection.
Monitors predictions and sends alerts based on configured rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


class AlertRule:
    """Defines a rule for triggering alerts."""
    
    def __init__(
        self,
        name: str,
        condition: str,
        severity: str = "WARNING",
        cooldown_minutes: int = 60
    ):
        """
        Initialize alert rule.
        
        Args:
            name: Rule name
            condition: Condition type ("FAULTY", "HIGH_UNCERTAINTY", "LOW_CONFIDENCE")
            severity: Alert severity ("INFO", "WARNING", "CRITICAL")
            cooldown_minutes: Minimum time between alerts for same rule
        """
        self.name = name
        self.condition = condition
        self.severity = severity
        self.cooldown_minutes = cooldown_minutes
        self.last_triggered: Optional[datetime] = None
    
    def check(self, result: Dict[str, Any]) -> bool:
        """
        Check if alert should be triggered.
        
        Args:
            result: Prediction result dictionary
            
        Returns:
            True if alert should trigger
        """
        # Check cooldown
        if self.last_triggered:
            time_since = (datetime.now() - self.last_triggered).total_seconds() / 60
            if time_since < self.cooldown_minutes:
                return False
        
        # Check conditions
        if self.condition == "FAULTY":
            return result.get("decision") == "FAULTY"
        
        elif self.condition == "HIGH_UNCERTAINTY":
            anom_unc = result.get("anomaly_uncertainty", {})
            return anom_unc.get("uncertainty_level") in ["HIGH", "VERY_HIGH"]
        
        elif self.condition == "LOW_CONFIDENCE":
            fault_pred = result.get("fault_prediction", {})
            confidence = fault_pred.get("confidence", 1.0)
            return confidence < 0.7
        
        elif self.condition == "ADAPTIVE_OVERRIDE":
            return result.get("decision_override", False)
        
        return False
    
    def trigger(self) -> None:
        """Mark rule as triggered."""
        self.last_triggered = datetime.now()


class AlertManager:
    """Manages alerts and notifications."""
    
    def __init__(self, config_path: Path = None):
        """
        Initialize alert manager.
        
        Args:
            config_path: Path to alert configuration file
        """
        from config import PROJECT_ROOT
        
        if config_path is None:
            config_path = PROJECT_ROOT / "config" / "alert_config.json"
        
        self.config_path = config_path
        self.alerts_dir = PROJECT_ROOT / "logs" / "alerts"
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        
        # Load configuration
        self.config = self._load_config()
        
        # Initialize rules
        self.rules: List[AlertRule] = []
        self._setup_rules()
    
    def _load_config(self) -> Dict:
        """Load alert configuration."""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load alert config: {e}")
        
        # Default configuration
        return {
            "enabled": True,
            "email_alerts": False,
            "auto_report": False,
            "alert_rules": [
                {
                    "name": "Critical Fault Detected",
                    "condition": "FAULTY",
                    "severity": "CRITICAL",
                    "cooldown_minutes": 30
                },
                {
                    "name": "High Uncertainty Prediction",
                    "condition": "HIGH_UNCERTAINTY",
                    "severity": "WARNING",
                    "cooldown_minutes": 60
                },
                {
                    "name": "Adaptive Override Applied",
                    "condition": "ADAPTIVE_OVERRIDE",
                    "severity": "WARNING",
                    "cooldown_minutes": 30
                }
            ]
        }
    
    def _setup_rules(self) -> None:
        """Setup alert rules from configuration."""
        for rule_config in self.config.get("alert_rules", []):
            rule = AlertRule(
                name=rule_config["name"],
                condition=rule_config["condition"],
                severity=rule_config.get("severity", "WARNING"),
                cooldown_minutes=rule_config.get("cooldown_minutes", 60)
            )
            self.rules.append(rule)
    
    def process_prediction(
        self,
        result: Dict[str, Any],
        file_name: str,
        dataset_name: str = "Unknown"
    ) -> List[Dict[str, Any]]:
        """
        Process prediction and check for alerts.
        
        Args:
            result: Prediction result dictionary
            file_name: Name of analyzed file
            dataset_name: Dataset identifier
            
        Returns:
            List of triggered alerts
        """
        if not self.config.get("enabled", True):
            return []
        
        triggered_alerts = []
        
        for rule in self.rules:
            if rule.check(result):
                alert = self._create_alert(rule, result, file_name, dataset_name)
                triggered_alerts.append(alert)
                rule.trigger()
                
                # Log alert
                self._log_alert(alert)
        
        return triggered_alerts
    
    def _create_alert(
        self,
        rule: AlertRule,
        result: Dict[str, Any],
        file_name: str,
        dataset_name: str
    ) -> Dict[str, Any]:
        """Create alert dictionary."""
        alert = {
            "timestamp": datetime.now().isoformat(),
            "rule_name": rule.name,
            "severity": rule.severity,
            "file": file_name,
            "dataset": dataset_name,
            "decision": result.get("decision"),
            "anomalous_fraction": result.get("anomalous_fraction"),
        }
        
        # Add fault prediction if available
        if "fault_prediction" in result and result["fault_prediction"]:
            fault_pred = result["fault_prediction"]
            alert["fault_type"] = fault_pred.get("predicted_fault")
            alert["confidence"] = fault_pred.get("confidence")
        
        # Add uncertainty info if available
        if "anomaly_uncertainty" in result:
            anom_unc = result["anomaly_uncertainty"]
            alert["uncertainty_level"] = anom_unc.get("uncertainty_level")
        
        return alert
    
    def _log_alert(self, alert: Dict[str, Any]) -> None:
        """Log alert to file."""
        log_file = self.alerts_dir / "alerts.jsonl"
        
        try:
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(alert) + '\n')
        except Exception as e:
            print(f"Warning: Could not log alert: {e}")
    
    def get_recent_alerts(self, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Get recent alerts.
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            List of recent alerts
        """
        log_file = self.alerts_dir / "alerts.jsonl"
        
        if not log_file.exists():
            return []
        
        cutoff = datetime.now() - timedelta(hours=hours)
        recent_alerts = []
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        alert = json.loads(line)
                        alert_time = datetime.fromisoformat(alert['timestamp'])
                        
                        if alert_time >= cutoff:
                            recent_alerts.append(alert)
        except Exception as e:
            print(f"Warning: Could not read alerts: {e}")
        
        return recent_alerts


def create_default_config() -> None:
    """Create default alert configuration file."""
    from config import PROJECT_ROOT
    
    config_dir = PROJECT_ROOT / "config"
    config_dir.mkdir(exist_ok=True)
    
    config_path = config_dir / "alert_config.json"
    
    default_config = {
        "enabled": True,
        "email_alerts": False,
        "auto_report": False,
        "alert_rules": [
            {
                "name": "Critical Fault Detected",
                "condition": "FAULTY",
                "severity": "CRITICAL",
                "cooldown_minutes": 30
            },
            {
                "name": "High Uncertainty Prediction",
                "condition": "HIGH_UNCERTAINTY",
                "severity": "WARNING",
                "cooldown_minutes": 60
            },
            {
                "name": "Low Confidence Classification",
                "condition": "LOW_CONFIDENCE",
                "severity": "WARNING",
                "cooldown_minutes": 60
            },
            {
                "name": "Adaptive Override Applied",
                "condition": "ADAPTIVE_OVERRIDE",
                "severity": "WARNING",
                "cooldown_minutes": 30
            }
        ]
    }
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(default_config, f, indent=2)
    
    print(f"✅ Default alert configuration created at: {config_path}")
    print("📝 Edit this file to configure email alerts and rules")


if __name__ == "__main__":
    create_default_config()
