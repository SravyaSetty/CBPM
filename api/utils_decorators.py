# FILE 22: app/utils/decorators.py - Custom Decorators
"""
Custom decorators for access control and rate limiting
"""

from functools import wraps
from flask import jsonify
from flask_jwt_extended import get_jwt, verify_jwt_in_request
from app import limiter
import logging

logger = logging.getLogger(__name__)

def admin_required(fn):
    """Decorator to require admin role"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        verify_jwt_in_request()
        claims = get_jwt()
        
        if claims.get('role') != 'admin':
            logger.warning(f"Non-admin user attempted admin action: {claims.get('username')}")
            return jsonify({
                'error': 'Forbidden',
                'message': 'Admin access required'
            }), 403
        
        return fn(*args, **kwargs)
    
    return wrapper


def roles_required(*required_roles):
    """Decorator to require specific roles"""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            verify_jwt_in_request()
            claims = get_jwt()
            user_role = claims.get('role')
            
            if user_role not in required_roles:
                return jsonify({
                    'error': 'Forbidden',
                    'message': f'One of these roles required: {", ".join(required_roles)}'
                }), 403
            
            return fn(*args, **kwargs)
        
        return wrapper
    
    return decorator


def log_request(fn):
    """Decorator to log requests"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        from flask import request
        logger.info(f"Request: {request.method} {request.path} from {request.remote_addr}")
        return fn(*args, **kwargs)
    
    return wrapper
