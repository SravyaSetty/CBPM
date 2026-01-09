# FILE 21: app/utils/file_handler.py - File Handling Utilities
"""
File upload and management utilities
"""

import os
import secrets
from werkzeug.utils import secure_filename
from flask import current_app
from typing import Optional
import logging

logger = logging.getLogger(__name__)

def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    if '.' not in filename:
        return False
    
    ext = filename.rsplit('.', 1)[1].lower()
    return ext in current_app.config['ALLOWED_EXTENSIONS']


def save_uploaded_file(file, user_id: str) -> str:
    """
    Save uploaded file with secure filename
    
    Args:
        file: File object from request
        user_id: User ID for directory organization
        
    Returns:
        Full path to saved file
    """
    try:
        # Create user-specific upload directory
        user_upload_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], user_id)
        os.makedirs(user_upload_dir, exist_ok=True)
        
        # Generate secure filename
        original_filename = secure_filename(file.filename)
        random_token = secrets.token_hex(8)
        filename = f"{random_token}_{original_filename}"
        
        filepath = os.path.join(user_upload_dir, filename)
        
        # Save file
        file.save(filepath)
        
        logger.info(f"File saved: {filepath}")
        
        return filepath
        
    except Exception as e:
        logger.error(f"File save error: {str(e)}")
        raise


def cleanup_file(filepath: str) -> bool:
    """Delete file"""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            logger.info(f"File deleted: {filepath}")
            return True
        return False
        
    except Exception as e:
        logger.error(f"File cleanup error: {str(e)}")
        return False


def cleanup_old_uploads(days: int = 7):
    """Clean up old upload files"""
    try:
        import time
        from datetime import datetime, timedelta
        
        upload_folder = current_app.config['UPLOAD_FOLDER']
        cutoff = time.time() - (days * 86400)
        
        deleted_count = 0
        
        for root, dirs, files in os.walk(upload_folder):
            for filename in files:
                filepath = os.path.join(root, filename)
                if os.path.getmtime(filepath) < cutoff:
                    os.remove(filepath)
                    deleted_count += 1
        
        logger.info(f"Cleaned up {deleted_count} old files")
        
        return deleted_count
        
    except Exception as e:
        logger.error(f"Cleanup error: {str(e)}")
        return 0


def get_file_size(filepath: str) -> int:
    """Get file size in bytes"""
    try:
        return os.path.getsize(filepath)
    except:
        return 0


def create_export_directory(user_id: str) -> str:
    """Create export directory for user"""
    export_dir = os.path.join('exports', user_id)
    os.makedirs(export_dir, exist_ok=True)
    return export_dir
