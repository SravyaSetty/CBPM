# kpi_logger.py
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, Any


class KPILogger:
    """Dedicated logger for KPI metrics with timestamp."""
    
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
    
    def log_kpis(self, kpis: Dict[str, Any], file_name: str) -> None:
        """
        Log KPI metrics with timestamp.
        
        Args:
            kpis: Dictionary containing all KPI values
            file_name: Name of file being analyzed
        """
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "file": file_name,
            **kpis
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
