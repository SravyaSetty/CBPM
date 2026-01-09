# state_tracker.py
"""
State tracking system for time-series KPI analysis.
Tracks health states, anomaly patterns, and fault transitions over time.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from collections import deque
import json


class StateTracker:
    """
    Tracks system states over time for KPI calculation.
    Maintains a rolling window of recent predictions.
    """
    
    def __init__(
        self,
        window_minutes: int = 30,
        history_file: Optional[Path] = None
    ):
        """
        Initialize state tracker.
        
        Args:
            window_minutes: Size of rolling window for analysis
            history_file: Path to persist state history (optional)
        """
        self.window_minutes = window_minutes
        self.history_file = history_file
        
        # Rolling window of states (timestamp, health, decision, fault, confidence)
        self.state_history: deque = deque(maxlen=1000)  # Keep last 1000 states
        
        # Current state tracking
        self.current_state = None
        self.state_start_time = None
        self.state_change_count = 0
        
        # Load existing history if available
        if history_file and history_file.exists():
            self._load_history()
    
    def add_state(
        self,
        timestamp: datetime,
        health_index: float,
        decision: str,
        predicted_fault: str = None,
        fault_confidence: float = 0.0,
        anomaly_rate: float = 0.0
    ):
        """
        Add a new state observation to history.
        
        Args:
            timestamp: Time of observation
            health_index: Health indicator (0-100)
            decision: "NORMAL" or "FAULTY"
            predicted_fault: Fault type if classified
            fault_confidence: Confidence of fault prediction
            anomaly_rate: Percentage of anomalous windows
        """
        # Determine health state category
        if health_index >= 80:
            state = "Normal"
        elif health_index >= 50:
            state = "Early Degradation"
        else:
            state = "Critical"
        
        # Track state changes
        if self.current_state != state:
            self.current_state = state
            self.state_start_time = timestamp
            self.state_change_count += 1
        
        # Add to history
        state_record = {
            "timestamp": timestamp.isoformat(),
            "health_index": health_index,
            "health_state": state,
            "decision": decision,
            "predicted_fault": predicted_fault,
            "fault_confidence": fault_confidence,
            "anomaly_rate": anomaly_rate,
        }
        
        self.state_history.append(state_record)
        
        # Persist if file specified
        if self.history_file:
            self._save_state(state_record)
    
    def get_time_in_current_state(self, current_time: datetime) -> Dict[str, Any]:
        """
        KPI 3: Calculate time spent in current health state.
        
        Args:
            current_time: Current timestamp
            
        Returns:
            Dict with duration, state, and alert info
        """
        if not self.state_start_time or not self.current_state:
            return {
                "state": "Unknown",
                "duration_minutes": 0,
                "alert": False,
                "message": "Insufficient history"
            }
        
        duration = current_time - self.state_start_time
        duration_minutes = duration.total_seconds() / 60
        
        # Alert thresholds
        alert = False
        message = "Normal operation"
        
        if self.current_state == "Critical" and duration_minutes > 5:
            alert = True
            message = f"System in critical state for {duration_minutes:.1f} minutes"
        elif self.current_state == "Early Degradation" and duration_minutes > 30:
            alert = True
            message = f"System degrading for {duration_minutes:.1f} minutes"
        
        return {
            "state": self.current_state,
            "duration_minutes": duration_minutes,
            "duration_readable": self._format_duration(duration),
            "alert": alert,
            "message": message
        }
    
    def get_anomaly_state_pattern(self) -> Dict[str, Any]:
        """
        KPI 2: Analyze anomaly patterns (Sporadic, Repeated, Persistent).
        
        Returns:
            Dict with pattern classification and metrics
        """
        if len(self.state_history) < 10:
            return {
                "pattern": "Insufficient Data",
                "anomaly_rate": 0.0,
                "max_streak": 0,
                "num_streaks": 0,
                "severity": "Unknown"
            }
        
        # Get recent decisions (last 30 minutes or last 100 records)
        recent = self._get_recent_states(self.window_minutes)
        
        if not recent:
            return {
                "pattern": "No Recent Data",
                "anomaly_rate": 0.0,
                "max_streak": 0,
                "num_streaks": 0,
                "severity": "Unknown"
            }
        
        # Calculate metrics
        total = len(recent)
        anomalous = sum(1 for s in recent if s["decision"] == "FAULTY")
        anomaly_rate = (anomalous / total) * 100 if total > 0 else 0
        
        # Find streaks of anomalies
        streaks = []
        current_streak = 0
        
        for state in recent:
            if state["decision"] == "FAULTY":
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        
        if current_streak > 0:
            streaks.append(current_streak)
        
        max_streak = max(streaks) if streaks else 0
        num_streaks = len(streaks)
        
        # Classify pattern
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
            "anomaly_rate": anomaly_rate,
            "max_streak": max_streak,
            "num_streaks": num_streaks,
            "severity": severity,
            "total_windows": total,
            "anomalous_windows": anomalous
        }
    
    def get_minimum_health(self, window_minutes: int = 30) -> Dict[str, Any]:
        """
        KPI 5: Find minimum health in recent window.
        
        Args:
            window_minutes: Time window to analyze
            
        Returns:
            Dict with minimum health and severity
        """
        recent = self._get_recent_states(window_minutes)
        
        if not recent:
            return {
                "min_health": 100.0,
                "severity": "Unknown",
                "timestamp": None,
                "message": "No recent data"
            }
        
        # Find minimum health
        min_health = min(s["health_index"] for s in recent)
        min_state = min(recent, key=lambda s: s["health_index"])
        
        # Classify severity
        if min_health >= 80:
            severity = "Good"
            message = "No significant degradation"
        elif min_health >= 60:
            severity = "Moderate"
            message = "Minor degradation event detected"
        else:
            severity = "Severe Event"
            message = f"Critical degradation event: {min_health:.1f}% health"
        
        return {
            "min_health": min_health,
            "severity": severity,
            "timestamp": min_state["timestamp"],
            "message": message,
            "window_minutes": window_minutes
        }
    
    def get_daily_anomaly_events(self, hours: int = 24) -> Dict[str, Any]:
        """
        KPI 6: Count anomaly events (Normal → Faulty → Normal transitions).
        
        Args:
            hours: Time window to analyze
            
        Returns:
            Dict with event count and details
        """
        recent = self._get_recent_states(hours * 60)
        
        if len(recent) < 3:
            return {
                "event_count": 0,
                "events": [],
                "message": "Insufficient data"
            }
        
        # Find transitions: Normal → Faulty → Normal
        events = []
        in_anomaly = False
        anomaly_start = None
        
        for i, state in enumerate(recent):
            if state["decision"] == "FAULTY" and not in_anomaly:
                # Start of anomaly event
                in_anomaly = True
                anomaly_start = i
            elif state["decision"] == "NORMAL" and in_anomaly:
                # End of anomaly event
                in_anomaly = False
                events.append({
                    "start": recent[anomaly_start]["timestamp"],
                    "end": state["timestamp"],
                    "duration_states": i - anomaly_start,
                })
        
        return {
            "event_count": len(events),
            "events": events,
            "window_hours": hours,
            "message": f"{len(events)} anomaly events in last {hours}h"
        }
    
    def _get_recent_states(self, minutes: int) -> List[Dict]:
        """Get states within the last N minutes."""
        if not self.state_history:
            return []
        
        # Get current time from most recent state
        try:
            latest = datetime.fromisoformat(self.state_history[-1]["timestamp"])
            cutoff = latest - timedelta(minutes=minutes)
            
            return [
                s for s in self.state_history
                if datetime.fromisoformat(s["timestamp"]) >= cutoff
            ]
        except (KeyError, ValueError, IndexError):
            # Fallback: return last N states
            return list(self.state_history)[-100:]
    
    def _format_duration(self, duration: timedelta) -> str:
        """Format duration as human-readable string."""
        total_seconds = int(duration.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        
        if hours > 0:
            return f"{hours}h {minutes}m"
        else:
            return f"{minutes}m"
    
    def _save_state(self, state_record: Dict):
        """Append state to history file."""
        with open(self.history_file, "a", encoding="utf-8") as f:
            json.dump(state_record, f)
            f.write("\n")
    
    def _load_history(self):
        """Load existing state history from file."""
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        state = json.loads(line)
                        self.state_history.append(state)
        except Exception as e:
            print(f"Warning: Could not load state history: {e}")
