"""
Real-time monitoring dashboard for CBPM system.
Tracks predictions, performance, and system health.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from datetime import datetime, timedelta
import json

import pandas as pd
import numpy as np


class DashboardMetrics:
    """
    Tracks and computes dashboard metrics from prediction logs.
    """
    
    def __init__(self, log_file: Path = None):
        """
        Initialize dashboard metrics.
        
        Args:
            log_file: Path to prediction log file (JSONL format)
        """
        from config import PROJECT_ROOT
        
        if log_file is None:
            log_file = PROJECT_ROOT / "logs" / "prediction_log.jsonl"
        
        self.log_file = log_file
        self.predictions = []
        
        if self.log_file.exists():
            self._load_logs()
    
    def _load_logs(self) -> None:
        """Load prediction logs from disk."""
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    if line.strip():
                        self.predictions.append(json.loads(line))
        except Exception as e:
            print(f"Warning: Could not load logs: {e}")
    
    def get_summary_metrics(self, time_window: str = "all") -> Dict:
        """
        Get summary metrics for dashboard.
        
        Args:
            time_window: 'today', 'week', 'month', 'all'
            
        Returns:
            Dict with summary metrics
        """
        if not self.predictions:
            return self._empty_metrics()
        
        # Filter by time window
        filtered = self._filter_by_time(time_window)
        
        if not filtered:
            return self._empty_metrics()
        
        total = len(filtered)
        faulty = sum(1 for p in filtered if p.get('decision') == 'FAULTY')
        normal = total - faulty
        
        # Count overrides
        overrides = sum(1 for p in filtered if p.get('decision_override', False))
        
        # Fault type distribution
        fault_types = {}
        for p in filtered:
            if p.get('decision') == 'FAULTY' and 'fault_prediction' in p:
                fault = p['fault_prediction'].get('predicted_fault', 'Unknown')
                fault_types[fault] = fault_types.get(fault, 0) + 1
        
        # Most common fault
        most_common_fault = max(fault_types.items(), key=lambda x: x[1]) if fault_types else ("N/A", 0)
        
        # Average confidence
        confidences = [
            p['fault_prediction']['confidence'] 
            for p in filtered 
            if p.get('decision') == 'FAULTY' and 'fault_prediction' in p
        ]
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        # Detection rate
        detection_rate = (faulty / total) if total > 0 else 0.0
        
        # Uncertainty levels
        uncertainty_levels = {
            'LOW': 0,
            'MEDIUM': 0,
            'HIGH': 0,
            'VERY_HIGH': 0
        }
        
        for p in filtered:
            if 'anomaly_uncertainty' in p:
                level = p['anomaly_uncertainty'].get('uncertainty_level', 'UNKNOWN')
                if level in uncertainty_levels:
                    uncertainty_levels[level] += 1
        
        return {
            'total_predictions': total,
            'faulty_count': faulty,
            'normal_count': normal,
            'detection_rate': detection_rate,
            'override_count': overrides,
            'override_rate': (overrides / total) if total > 0 else 0.0,
            'fault_types': fault_types,
            'most_common_fault': most_common_fault[0],
            'most_common_fault_count': most_common_fault[1],
            'avg_confidence': avg_confidence,
            'uncertainty_levels': uncertainty_levels,
            'time_window': time_window,
        }
    
    def get_trend_data(self, days: int = 7) -> Dict:
        """
        Get trend data for the last N days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            Dict with daily metrics
        """
        if not self.predictions:
            return {'dates': [], 'faulty_counts': [], 'normal_counts': []}
        
        # Group by date
        daily_data = {}
        
        for p in self.predictions:
            timestamp = p.get('timestamp', '')
            if not timestamp:
                continue
            
            try:
                date = datetime.fromisoformat(timestamp).date()
            except:
                continue
            
            if date not in daily_data:
                daily_data[date] = {'faulty': 0, 'normal': 0}
            
            if p.get('decision') == 'FAULTY':
                daily_data[date]['faulty'] += 1
            else:
                daily_data[date]['normal'] += 1
        
        # Get last N days
        today = datetime.now().date()
        dates = [today - timedelta(days=i) for i in range(days-1, -1, -1)]
        
        faulty_counts = [daily_data.get(d, {}).get('faulty', 0) for d in dates]
        normal_counts = [daily_data.get(d, {}).get('normal', 0) for d in dates]
        
        return {
            'dates': [str(d) for d in dates],
            'faulty_counts': faulty_counts,
            'normal_counts': normal_counts,
        }
    
    def get_fault_type_breakdown(self, time_window: str = "all") -> List[Dict]:
        """
        Get breakdown of fault types with counts.
        
        Args:
            time_window: 'today', 'week', 'month', 'all'
            
        Returns:
            List of dicts with fault type and count
        """
        filtered = self._filter_by_time(time_window)
        
        fault_types = {}
        for p in filtered:
            if p.get('decision') == 'FAULTY' and 'fault_prediction' in p:
                fault = p['fault_prediction'].get('predicted_fault', 'Unknown')
                fault_types[fault] = fault_types.get(fault, 0) + 1
        
        # Sort by count
        sorted_faults = sorted(fault_types.items(), key=lambda x: x[1], reverse=True)
        
        return [
            {'fault_type': fault, 'count': count, 'percentage': count / sum(fault_types.values())}
            for fault, count in sorted_faults
        ]
    
    def _filter_by_time(self, time_window: str) -> List[Dict]:
        """Filter predictions by time window."""
        if time_window == "all":
            return self.predictions
        
        now = datetime.now()
        
        if time_window == "today":
            cutoff = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif time_window == "week":
            cutoff = now - timedelta(days=7)
        elif time_window == "month":
            cutoff = now - timedelta(days=30)
        else:
            return self.predictions
        
        filtered = []
        for p in self.predictions:
            timestamp = p.get('timestamp', '')
            if not timestamp:
                continue
            
            try:
                pred_time = datetime.fromisoformat(timestamp)
                if pred_time >= cutoff:
                    filtered.append(p)
            except:
                continue
        
        return filtered
    
    def _empty_metrics(self) -> Dict:
        """Return empty metrics structure."""
        return {
            'total_predictions': 0,
            'faulty_count': 0,
            'normal_count': 0,
            'detection_rate': 0.0,
            'override_count': 0,
            'override_rate': 0.0,
            'fault_types': {},
            'most_common_fault': 'N/A',
            'most_common_fault_count': 0,
            'avg_confidence': 0.0,
            'uncertainty_levels': {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0, 'VERY_HIGH': 0},
            'time_window': 'all',
        }


def get_system_health() -> Dict:
    """
    Check system health status.
    
    Returns:
        Dict with health indicators
    """
    from config import PROJECT_ROOT
    
    health = {
        'status': 'HEALTHY',
        'issues': [],
        'warnings': [],
    }
    
    # Check if models exist
    model_files = [
        PROJECT_ROOT / "models" / "isoforest_v1_small" / "isolation_forest.joblib",
        PROJECT_ROOT / "models" / "fault_classifier_v1" / "fault_classifier.joblib",
        PROJECT_ROOT / "models" / "baseline_stats.joblib",
    ]
    
    for model_file in model_files:
        if not model_file.exists():
            health['issues'].append(f"Missing model: {model_file.name}")
            health['status'] = 'DEGRADED'
    
    # Check if logs directory exists
    logs_dir = PROJECT_ROOT / "logs"
    if not logs_dir.exists():
        health['warnings'].append("Logs directory not found")
    
    # Check if datasets exist
    for i in range(1, 4):
        dataset = PROJECT_ROOT / f"data_day{i}"
        if not dataset.exists():
            health['warnings'].append(f"Dataset day{i} not found")
    
    if health['issues']:
        health['status'] = 'UNHEALTHY'
    elif health['warnings']:
        health['status'] = 'WARNING'
    
    return health
