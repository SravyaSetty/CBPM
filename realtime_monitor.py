"""
Real-time monitoring and live data streaming simulation.
"""

from __future__ import annotations

import time
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Generator
from datetime import datetime
import pandas as pd
import numpy as np


class LiveDataSimulator:
    """Simulates live streaming sensor data."""
    
    def __init__(self, dataset_root: Path):
        """
        Initialize live data simulator.
        
        Args:
            dataset_root: Root directory containing CSV files
        """
        self.dataset_root = Path(dataset_root)
        self.file_pool = list(self.dataset_root.rglob("*.csv"))
        
        if not self.file_pool:
            raise ValueError(f"No CSV files found in {dataset_root}")
    
    def stream_files(
        self,
        interval_seconds: float = 5.0,
        max_files: Optional[int] = None
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream files at regular intervals.
        
        Args:
            interval_seconds: Delay between files
            max_files: Maximum files to stream (None = infinite)
            
        Yields:
            Dictionary with file path and DataFrame
        """
        count = 0
        
        while max_files is None or count < max_files:
            # Select random file
            file_path = random.choice(self.file_pool)
            
            try:
                df = pd.read_csv(file_path)
                
                yield {
                    "file_path": file_path,
                    "file_name": file_path.name,
                    "dataframe": df,
                    "timestamp": datetime.now().isoformat(),
                    "sequence_number": count + 1
                }
                
                count += 1
                
                # Wait before next file
                time.sleep(interval_seconds)
                
            except Exception as e:
                print(f"Warning: Could not read {file_path}: {e}")
                continue
    
    def simulate_sensor_stream(
        self,
        duration_seconds: float = 60.0,
        sample_rate: float = 1.0
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Simulate continuous sensor readings.
        
        Args:
            duration_seconds: Total duration to simulate
            sample_rate: Samples per second
            
        Yields:
            Dictionary with simulated sensor readings
        """
        start_time = time.time()
        sample_count = 0
        
        while (time.time() - start_time) < duration_seconds:
            # Generate synthetic vibration data
            timestamp = datetime.now()
            
            # Simulate 6 channels with noise
            base_amplitude = 0.5
            noise = np.random.normal(0, 0.1, 6)
            
            readings = {
                "timestamp": timestamp.isoformat(),
                "DE_A": base_amplitude + noise[0],
                "DE_H": base_amplitude + noise[1],
                "DE_V": base_amplitude + noise[2],
                "NDE_A": base_amplitude + noise[3],
                "NDE_H": base_amplitude + noise[4],
                "NDE_V": base_amplitude + noise[5],
                "sample_number": sample_count
            }
            
            yield readings
            
            sample_count += 1
            time.sleep(1.0 / sample_rate)


class RealtimeMonitor:
    """Monitor predictions in real-time."""
    
    def __init__(self):
        self.recent_predictions: List[Dict[str, Any]] = []
        self.max_history = 100
    
    def add_prediction(self, result: Dict[str, Any]) -> None:
        """Add prediction to history."""
        self.recent_predictions.append({
            "timestamp": datetime.now().isoformat(),
            "decision": result.get("decision"),
            "anomalous_fraction": result.get("anomalous_fraction"),
            "file_name": result.get("file_name", "unknown")
        })
        
        # Keep only recent predictions
        if len(self.recent_predictions) > self.max_history:
            self.recent_predictions.pop(0)
    
    def get_recent_stats(self, window_minutes: int = 10) -> Dict[str, Any]:
        """Get statistics for recent predictions."""
        if not self.recent_predictions:
            return {
                "total": 0,
                "faulty": 0,
                "normal": 0,
                "detection_rate": 0.0
            }
        
        cutoff = datetime.now()
        # Simple count-based window for now
        recent = self.recent_predictions[-min(len(self.recent_predictions), 50):]
        
        total = len(recent)
        faulty = sum(1 for p in recent if p["decision"] == "FAULTY")
        normal = total - faulty
        
        return {
            "total": total,
            "faulty": faulty,
            "normal": normal,
            "detection_rate": faulty / total if total > 0 else 0.0
        }
