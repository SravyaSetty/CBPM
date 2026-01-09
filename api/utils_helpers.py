# FILE 23: app/utils/helpers.py - Helper Functions
"""
Helper utility functions
"""

import json
from datetime import datetime
from typing import Any, Dict
import pandas as pd
import numpy as np

def serialize_datetime(obj: Any) -> str:
    """Serialize datetime objects to ISO format"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Type {type(obj)} not serializable")


def safe_json_dumps(data: Dict) -> str:
    """Safely dump dict to JSON with datetime handling"""
    return json.dumps(data, default=serialize_datetime, indent=2)


def calculate_percentage(part: float, total: float) -> float:
    """Calculate percentage safely"""
    if total == 0:
        return 0.0
    return round((part / total) * 100, 2)


def dataframe_to_dict(df: pd.DataFrame) -> Dict:
    """Convert DataFrame to dict with proper serialization"""
    # Replace NaN with None
    df = df.replace({np.nan: None})
    return df.to_dict('records')


def generate_id(prefix: str = "") -> str:
    """Generate unique ID"""
    import uuid
    unique_id = str(uuid.uuid4())[:8]
    return f"{prefix}{unique_id}" if prefix else unique_id


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def parse_date_range(from_date: str = None, to_date: str = None) -> tuple:
    """Parse and validate date range"""
    try:
        if from_date:
            from_dt = datetime.fromisoformat(from_date)
        else:
            from_dt = None
        
        if to_date:
            to_dt = datetime.fromisoformat(to_date)
        else:
            to_dt = None
        
        return (from_dt, to_dt)
        
    except ValueError as e:
        raise ValueError(f"Invalid date format. Use ISO format (YYYY-MM-DD): {str(e)}")


def chunk_list(lst: list, chunk_size: int) -> list:
    """Split list into chunks"""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]
