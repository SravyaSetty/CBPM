# FILE 17: app/services/admin_service.py - Admin Service
"""
Administrative service for system management
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class AdminService:
    """Administrative functions"""
    
    @classmethod
    def list_users(cls, limit: int = 50, offset: int = 0, role: Optional[str] = None) -> List[Dict]:
        """List all users with pagination"""
        try:
            from app.services.auth_service import AuthService
            
            users = AuthService._load_users()
            user_list = list(users.values())
            
            # Filter by role if specified
            if role:
                user_list = [u for u in user_list if u.get('role') == role]
            
            # Remove passwords
            user_list = [{k: v for k, v in u.items() if k != 'password'} for u in user_list]
            
            # Pagination
            return user_list[offset:offset+limit]
            
        except Exception as e:
            logger.error(f"List users error: {str(e)}")
            return []
    
    @classmethod
    def get_user_details(cls, user_id: str) -> Optional[Dict]:
        """Get detailed user information"""
        try:
            from app.services.auth_service import AuthService
            return AuthService.get_user_by_id(user_id)
            
        except Exception as e:
            logger.error(f"Get user details error: {str(e)}")
            return None
    
    @classmethod
    def update_user(cls, user_id: str, updates: Dict) -> Dict:
        """Update user details"""
        try:
            from app.services.auth_service import AuthService
            
            users = AuthService._load_users()
            
            # Find user
            username = None
            for uname, user in users.items():
                if user['id'] == user_id:
                    username = uname
                    break
            
            if not username:
                return {'success': False, 'message': 'User not found'}
            
            # Update allowed fields
            user = users[username]
            allowed_updates = ['role', 'active', 'email']
            
            for key in allowed_updates:
                if key in updates:
                    user[key] = updates[key]
            
            user['updated_at'] = datetime.utcnow().isoformat()
            
            users[username] = user
            AuthService._save_users(users)
            
            user_response = {k: v for k, v in user.items() if k != 'password'}
            
            return {'success': True, 'user': user_response}
            
        except Exception as e:
            logger.error(f"Update user error: {str(e)}")
            return {'success': False, 'message': str(e)}
    
    @classmethod
    def delete_user(cls, user_id: str) -> Dict:
        """Delete user"""
        try:
            from app.services.auth_service import AuthService
            
            users = AuthService._load_users()
            
            # Find and delete user
            username = None
            for uname, user in users.items():
                if user['id'] == user_id:
                    username = uname
                    break
            
            if not username:
                return {'success': False, 'message': 'User not found'}
            
            del users[username]
            AuthService._save_users(users)
            
            return {'success': True, 'message': 'User deleted'}
            
        except Exception as e:
            logger.error(f"Delete user error: {str(e)}")
            return {'success': False, 'message': str(e)}
    
    @classmethod
    def get_system_config(cls) -> Dict:
        """Get current system configuration"""
        try:
            from flask import current_app
            
            config = {
                'max_file_size_mb': current_app.config['MAX_CONTENT_LENGTH'] / (1024**2),
                'batch_size_limit': current_app.config['BATCH_SIZE_LIMIT'],
                'jwt_expiry_hours': current_app.config['JWT_ACCESS_TOKEN_EXPIRES'].total_seconds() / 3600,
                'rate_limit_enabled': current_app.config['RATELIMIT_ENABLED'],
                'log_level': current_app.config['LOG_LEVEL']
            }
            
            return config
            
        except Exception as e:
            logger.error(f"Get config error: {str(e)}")
            return {}
    
    @classmethod
    def update_system_config(cls, updates: Dict) -> Dict:
        """Update system configuration"""
        try:
            # TODO: Implement configuration persistence
            logger.warning("Configuration update requested (not yet persisted)")
            
            return {'success': True, 'config': updates}
            
        except Exception as e:
            logger.error(f"Update config error: {str(e)}")
            return {'success': False, 'message': str(e)}
    
    @classmethod
    def set_maintenance_mode(cls, enabled: bool, message: str = ""):
        """Enable/disable maintenance mode"""
        try:
            maintenance_file = 'data/maintenance.json'
            os.makedirs(os.path.dirname(maintenance_file), exist_ok=True)
            
            data = {
                'enabled': enabled,
                'message': message,
                'timestamp': datetime.utcnow().isoformat()
            }
            
            with open(maintenance_file, 'w') as f:
                json.dump(data, f)
            
            logger.info(f"Maintenance mode: {enabled}")
            
        except Exception as e:
            logger.error(f"Maintenance mode error: {str(e)}")
    
    @classmethod
    def clear_system_cache(cls):
        """Clear system cache"""
        try:
            # Clear model cache
            from app.services.prediction_service import PredictionService
            PredictionService._isolation_forest = None
            PredictionService._random_forest = None
            PredictionService._scaler = None
            
            logger.info("System cache cleared")
            
        except Exception as e:
            logger.error(f"Clear cache error: {str(e)}")
    
    @classmethod
    def create_database_backup(cls) -> str:
        """Create database backup"""
        try:
            backup_dir = 'backups'
            os.makedirs(backup_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_path = os.path.join(backup_dir, f'backup_{timestamp}.json')
            
            # Backup users
            from app.services.auth_service import AuthService
            users = AuthService._load_users()
            
            with open(backup_path, 'w') as f:
                json.dump({'users': users, 'timestamp': timestamp}, f, indent=2)
            
            logger.info(f"Database backup created: {backup_path}")
            
            return backup_path
            
        except Exception as e:
            logger.error(f"Backup error: {str(e)}")
            raise
