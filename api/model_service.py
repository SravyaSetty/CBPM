# FILE 15: app/services/model_service.py - Model Management Service
"""
Service for ML model management, retraining, and versioning
"""

import os
import joblib
import json
from datetime import datetime
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class ModelService:
    """Manage ML models"""
    
    @classmethod
    def get_detailed_status(cls) -> Dict:
        """Get detailed model status"""
        try:
            from flask import current_app
            config = current_app.config
            
            iso_forest_exists = os.path.exists(config['ISOLATION_FOREST_PATH'])
            rf_exists = os.path.exists(config['RANDOM_FOREST_PATH'])
            
            status = {
                'isolation_forest': {
                    'loaded': iso_forest_exists,
                    'path': config['ISOLATION_FOREST_PATH'],
                    'size_mb': round(os.path.getsize(config['ISOLATION_FOREST_PATH']) / (1024**2), 2) if iso_forest_exists else 0,
                    'last_modified': datetime.fromtimestamp(os.path.getmtime(config['ISOLATION_FOREST_PATH'])).isoformat() if iso_forest_exists else None
                },
                'random_forest': {
                    'loaded': rf_exists,
                    'path': config['RANDOM_FOREST_PATH'],
                    'size_mb': round(os.path.getsize(config['RANDOM_FOREST_PATH']) / (1024**2), 2) if rf_exists else 0,
                    'last_modified': datetime.fromtimestamp(os.path.getmtime(config['RANDOM_FOREST_PATH'])).isoformat() if rf_exists else None
                },
                'overall_status': 'healthy' if (iso_forest_exists and rf_exists) else 'degraded'
            }
            
            return status
            
        except Exception as e:
            logger.error(f"Get model status error: {str(e)}")
            return {'error': str(e)}
    
    @classmethod
    def retrain_models(cls, data_path: str, model_type: str = 'both') -> Dict:
        """
        Trigger model retraining
        
        Args:
            data_path: Path to training data
            model_type: 'isolation_forest', 'random_forest', or 'both'
            
        Returns:
            Dict with job info
        """
        try:
            import uuid
            
            job_id = str(uuid.uuid4())
            
            # In production, this would trigger a background job
            logger.info(f"Model retraining initiated: {job_id}")
            
            # TODO: Implement actual retraining logic
            # This would typically use Celery or similar for async processing
            
            return {
                'success': True,
                'job_id': job_id,
                'model_type': model_type,
                'data_path': data_path,
                'status': 'queued'
            }
            
        except Exception as e:
            logger.error(f"Retrain error: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    @classmethod
    def backup_models(cls) -> Dict:
        """Create backup of current models"""
        try:
            from flask import current_app
            config = current_app.config
            
            backup_dir = os.path.join(config['MODEL_DIR'], 'backups')
            os.makedirs(backup_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Backup isolation forest
            if os.path.exists(config['ISOLATION_FOREST_PATH']):
                backup_path = os.path.join(backup_dir, f'isolation_forest_{timestamp}.pkl')
                import shutil
                shutil.copy2(config['ISOLATION_FOREST_PATH'], backup_path)
            
            # Backup random forest
            if os.path.exists(config['RANDOM_FOREST_PATH']):
                backup_path = os.path.join(backup_dir, f'random_forest_{timestamp}.pkl')
                import shutil
                shutil.copy2(config['RANDOM_FOREST_PATH'], backup_path)
            
            logger.info(f"Models backed up at {timestamp}")
            
            return {
                'success': True,
                'backup_dir': backup_dir,
                'timestamp': timestamp
            }
            
        except Exception as e:
            logger.error(f"Backup error: {str(e)}")
            return {'success': False, 'error': str(e)}
