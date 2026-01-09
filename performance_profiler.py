"""
Performance profiling and optimization utilities for CBPM system.
"""

from __future__ import annotations

import time
import psutil
import functools
from typing import Callable, Any, Dict
from datetime import datetime
import json
from pathlib import Path


class PerformanceProfiler:
    """Profile execution time and memory usage."""
    
    def __init__(self):
        self.profiles = []
        self.process = psutil.Process()
    
    def profile(self, func: Callable) -> Callable:
        """Decorator to profile function execution."""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Record start metrics
            start_time = time.time()
            start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
            
            # Execute function
            result = func(*args, **kwargs)
            
            # Record end metrics
            end_time = time.time()
            end_memory = self.process.memory_info().rss / 1024 / 1024  # MB
            
            # Store profile
            profile = {
                "function": func.__name__,
                "execution_time_seconds": end_time - start_time,
                "memory_start_mb": start_memory,
                "memory_end_mb": end_memory,
                "memory_delta_mb": end_memory - start_memory,
                "timestamp": datetime.now().isoformat()
            }
            
            self.profiles.append(profile)
            
            return result
        
        return wrapper
    
    def get_summary(self) -> Dict[str, Any]:
        """Get profiling summary."""
        if not self.profiles:
            return {}
        
        total_time = sum(p["execution_time_seconds"] for p in self.profiles)
        avg_memory = sum(p["memory_end_mb"] for p in self.profiles) / len(self.profiles)
        
        return {
            "total_executions": len(self.profiles),
            "total_time_seconds": total_time,
            "average_memory_mb": avg_memory,
            "profiles": self.profiles
        }
    
    def save_profile(self, output_path: Path = None) -> None:
        """Save profiling results."""
        from config import PROJECT_ROOT
        
        if output_path is None:
            output_dir = PROJECT_ROOT / "logs" / "profiling"
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / f"profile_{timestamp}.json"
        
        summary = self.get_summary()
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📊 Profile saved to: {output_path}")


# Global profiler instance
profiler = PerformanceProfiler()
