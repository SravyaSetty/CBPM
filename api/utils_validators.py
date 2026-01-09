# FILE 19: app/utils/validators.py - Input Validation
"""
Input validation functions
"""

import pandas as pd
from typing import Dict, Tuple, List
import re

def validate_login(data: Dict) -> Tuple[bool, List[str]]:
    """Validate login data"""
    errors = []
    
    if not data.get('username'):
        errors.append('Username is required')
    
    if not data.get('password'):
        errors.append('Password is required')
    
    return (len(errors) == 0, errors)


def validate_register(data: Dict) -> Tuple[bool, List[str]]:
    """Validate registration data"""
    errors = []
    
    if not data.get('username'):
        errors.append('Username is required')
    elif len(data['username']) < 3:
        errors.append('Username must be at least 3 characters')
    elif not re.match(r'^[a-zA-Z0-9_]+$', data['username']):
        errors.append('Username can only contain letters, numbers, and underscores')
    
    if not data.get('password'):
        errors.append('Password is required')
    elif len(data['password']) < 6:
        errors.append('Password must be at least 6 characters')
    
    if data.get('email'):
        if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', data['email']):
            errors.append('Invalid email format')
    
    if data.get('role') and data['role'] not in ['user', 'admin']:
        errors.append('Role must be either "user" or "admin"')
    
    return (len(errors) == 0, errors)


def validate_csv_structure(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate CSV structure for predictions"""
    errors = []
    
    from app.services.prediction_service import PredictionService
    required_columns = PredictionService.get_required_columns()
    
    # Check required columns
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}")
    
    # Check data types
    numeric_columns = ['Temperature', 'Vibration', 'Pressure', 'Speed', 'Current', 'Voltage', 'Load']
    for col in numeric_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column '{col}' must be numeric")
    
    # Check for empty dataframe
    if len(df) == 0:
        errors.append("CSV file is empty")
    
    # Check for excessive nulls
    for col in required_columns:
        if col in df.columns:
            null_percentage = (df[col].isnull().sum() / len(df)) * 100
            if null_percentage > 50:
                errors.append(f"Column '{col}' has {null_percentage:.1f}% null values (>50%)")
    
    return (len(errors) == 0, errors)


def validate_batch_data(data: List[Dict]) -> Tuple[bool, List[str]]:
    """Validate batch prediction data"""
    errors = []
    
    if not isinstance(data, list):
        errors.append("Data must be an array")
        return (False, errors)
    
    if len(data) == 0:
        errors.append("Data array is empty")
        return (False, errors)
    
    # Check first item for required fields
    from app.services.prediction_service import PredictionService
    required_columns = PredictionService.get_required_columns()
    
    first_item = data[0]
    missing_fields = set(required_columns) - set(first_item.keys())
    
    if missing_fields:
        errors.append(f"Missing required fields: {', '.join(missing_fields)}")
    
    return (len(errors) == 0, errors)


def validate_file_size(file_size: int, max_size: int) -> bool:
    """Validate file size"""
    return file_size <= max_size


def validate_pagination(limit: int, offset: int) -> Tuple[bool, str]:
    """Validate pagination parameters"""
    if limit < 1:
        return (False, "Limit must be at least 1")
    
    if limit > 1000:
        return (False, "Limit cannot exceed 1000")
    
    if offset < 0:
        return (False, "Offset cannot be negative")
    
    return (True, "")
