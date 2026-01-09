# FILE 12: app/services/auth_service.py - Authentication Service
"""
Authentication and user management service
"""

import hashlib
import secrets
from datetime import datetime
from typing import Dict, Optional
import json
import os

class AuthService:
    """Handle authentication and user management"""
    
    # In-memory user store (replace with database in production)
    USERS_FILE = 'data/users.json'
    
    @classmethod
    def _load_users(cls) -> Dict:
        """Load users from file"""
        if not os.path.exists(cls.USERS_FILE):
            os.makedirs(os.path.dirname(cls.USERS_FILE), exist_ok=True)
            cls._save_users({})
            return {}
        
        try:
            with open(cls.USERS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    
    @classmethod
    def _save_users(cls, users: Dict):
        """Save users to file"""
        os.makedirs(os.path.dirname(cls.USERS_FILE), exist_ok=True)
        with open(cls.USERS_FILE, 'w') as f:
            json.dump(users, f, indent=2)
    
    @classmethod
    def _hash_password(cls, password: str) -> str:
        """Hash password with SHA-256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    @classmethod
    def create_user(cls, username: str, password: str, email: str = None, role: str = 'user') -> Dict:
        """
        Create new user
        
        Args:
            username: Username
            password: Plain text password
            email: User email
            role: User role (user/admin)
            
        Returns:
            Dict with success status and user data
        """
        users = cls._load_users()
        
        # Check if user exists
        if username in users:
            return {'success': False, 'message': 'Username already exists'}
        
        # Create user
        user_id = secrets.token_urlsafe(16)
        user = {
            'id': user_id,
            'username': username,
            'password': cls._hash_password(password),
            'email': email,
            'role': role,
            'active': True,
            'created_at': datetime.utcnow().isoformat(),
            'last_login': None
        }
        
        users[username] = user
        cls._save_users(users)
        
        # Remove password from response
        user_response = {k: v for k, v in user.items() if k != 'password'}
        
        return {'success': True, 'user': user_response}
    
    @classmethod
    def authenticate(cls, username: str, password: str) -> Dict:
        """
        Authenticate user
        
        Args:
            username: Username
            password: Plain text password
            
        Returns:
            Dict with success status and user data
        """
        users = cls._load_users()
        
        if username not in users:
            return {'success': False, 'message': 'Invalid credentials'}
        
        user = users[username]
        
        # Check password
        if user['password'] != cls._hash_password(password):
            return {'success': False, 'message': 'Invalid credentials'}
        
        # Check if active
        if not user.get('active', True):
            return {'success': False, 'message': 'Account disabled'}
        
        # Update last login
        user['last_login'] = datetime.utcnow().isoformat()
        users[username] = user
        cls._save_users(users)
        
        # Remove password from response
        user_response = {k: v for k, v in user.items() if k != 'password'}
        
        return {'success': True, 'user': user_response}
    
    @classmethod
    def get_user_by_id(cls, user_id: str) -> Optional[Dict]:
        """Get user by ID"""
        users = cls._load_users()
        
        for user in users.values():
            if user['id'] == user_id:
                return {k: v for k, v in user.items() if k != 'password'}
        
        return None
    
    @classmethod
    def get_user_by_username(cls, username: str) -> Optional[Dict]:
        """Get user by username"""
        users = cls._load_users()
        
        if username in users:
            user = users[username]
            return {k: v for k, v in user.items() if k != 'password'}
        
        return None
    
    @classmethod
    def change_password(cls, user_id: str, old_password: str, new_password: str) -> Dict:
        """
        Change user password
        
        Args:
            user_id: User ID
            old_password: Current password
            new_password: New password
            
        Returns:
            Dict with success status
        """
        users = cls._load_users()
        
        # Find user
        username = None
        for uname, user in users.items():
            if user['id'] == user_id:
                username = uname
                break
        
        if not username:
            return {'success': False, 'message': 'User not found'}
        
        user = users[username]
        
        # Verify old password
        if user['password'] != cls._hash_password(old_password):
            return {'success': False, 'message': 'Invalid old password'}
        
        # Update password
        user['password'] = cls._hash_password(new_password)
        users[username] = user
        cls._save_users(users)
        
        return {'success': True, 'message': 'Password changed successfully'}
    
    @classmethod
    def initialize_default_users(cls):
        """Initialize default users for testing"""
        users = cls._load_users()
        
        if not users:
            # Create admin user
            cls.create_user(
                username='admin',
                password='admin123',
                email='admin@cbpm.com',
                role='admin'
            )
            
            # Create regular user
            cls.create_user(
                username='user',
                password='user123',
                email='user@cbpm.com',
                role='user'
            )
