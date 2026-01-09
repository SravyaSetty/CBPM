# FILE 7: app/routes/auth.py - Authentication Endpoints
"""
Authentication and authorization endpoints
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import (
    create_access_token, create_refresh_token,
    jwt_required, get_jwt_identity, get_jwt
)
from app.services.auth_service import AuthService
from app.utils.validators import validate_login, validate_register
from app.utils.decorators import admin_required
import logging

auth_bp = Blueprint('auth', __name__)
logger = logging.getLogger(__name__)

@auth_bp.route('/register', methods=['POST'])
def register():
    """
    Register new user
    ---
    Request Body:
        username (str): Username
        password (str): Password
        email (str): Email address
        role (str): User role (optional, default: user)
    
    Returns:
        201: User created successfully
        400: Validation error
        409: User already exists
    """
    try:
        data = request.get_json()
        
        # Validate input
        is_valid, errors = validate_register(data)
        if not is_valid:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400
        
        # Create user
        result = AuthService.create_user(
            username=data['username'],
            password=data['password'],
            email=data.get('email'),
            role=data.get('role', 'user')
        )
        
        if not result['success']:
            return jsonify({'error': result['message']}), 409
        
        logger.info(f"New user registered: {data['username']}")
        
        return jsonify({
            'message': 'User created successfully',
            'user': result['user']
        }), 201
        
    except Exception as e:
        logger.error(f"Registration error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Registration failed'}), 500


@auth_bp.route('/login', methods=['POST'])
def login():
    """
    User login
    ---
    Request Body:
        username (str): Username
        password (str): Password
    
    Returns:
        200: Login successful with tokens
        400: Validation error
        401: Invalid credentials
    """
    try:
        data = request.get_json()
        
        # Validate input
        is_valid, errors = validate_login(data)
        if not is_valid:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400
        
        # Authenticate
        result = AuthService.authenticate(data['username'], data['password'])
        
        if not result['success']:
            logger.warning(f"Failed login attempt: {data['username']}")
            return jsonify({'error': 'Invalid credentials'}), 401
        
        user = result['user']
        
        # Create tokens with additional claims
        additional_claims = {
            'role': user['role'],
            'username': user['username']
        }
        
        access_token = create_access_token(
            identity=user['id'],
            additional_claims=additional_claims
        )
        refresh_token = create_refresh_token(identity=user['id'])
        
        logger.info(f"User logged in: {user['username']}")
        
        return jsonify({
            'message': 'Login successful',
            'access_token': access_token,
            'refresh_token': refresh_token,
            'user': {
                'id': user['id'],
                'username': user['username'],
                'role': user['role']
            }
        }), 200
        
    except Exception as e:
        logger.error(f"Login error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Login failed'}), 500


@auth_bp.route('/refresh', methods=['POST'])
@jwt_required(refresh=True)
def refresh():
    """
    Refresh access token
    ---
    Requires valid refresh token
    
    Returns:
        200: New access token
        401: Invalid refresh token
    """
    try:
        current_user = get_jwt_identity()
        
        # Get user data for claims
        user = AuthService.get_user_by_id(current_user)
        
        additional_claims = {
            'role': user['role'],
            'username': user['username']
        }
        
        new_access_token = create_access_token(
            identity=current_user,
            additional_claims=additional_claims
        )
        
        return jsonify({'access_token': new_access_token}), 200
        
    except Exception as e:
        logger.error(f"Token refresh error: {str(e)}")
        return jsonify({'error': 'Token refresh failed'}), 500


@auth_bp.route('/me', methods=['GET'])
@jwt_required()
def get_current_user():
    """
    Get current user information
    ---
    Requires valid access token
    
    Returns:
        200: User information
        401: Unauthorized
    """
    try:
        current_user_id = get_jwt_identity()
        user = AuthService.get_user_by_id(current_user_id)
        
        return jsonify({
            'user': {
                'id': user['id'],
                'username': user['username'],
                'email': user['email'],
                'role': user['role'],
                'created_at': user['created_at']
            }
        }), 200
        
    except Exception as e:
        logger.error(f"Get current user error: {str(e)}")
        return jsonify({'error': 'Failed to get user info'}), 500


@auth_bp.route('/logout', methods=['POST'])
@jwt_required()
def logout():
    """
    Logout user (token blacklisting can be implemented here)
    ---
    Returns:
        200: Logout successful
    """
    jti = get_jwt()['jti']
    # TODO: Add token to blacklist if implementing token revocation
    logger.info(f"User logged out: {get_jwt_identity()}")
    return jsonify({'message': 'Logout successful'}), 200


@auth_bp.route('/change-password', methods=['POST'])
@jwt_required()
def change_password():
    """
    Change user password
    ---
    Request Body:
        old_password (str): Current password
        new_password (str): New password
    
    Returns:
        200: Password changed successfully
        400: Validation error
        401: Invalid old password
    """
    try:
        data = request.get_json()
        current_user_id = get_jwt_identity()
        
        if not data.get('old_password') or not data.get('new_password'):
            return jsonify({'error': 'Old and new password required'}), 400
        
        result = AuthService.change_password(
            user_id=current_user_id,
            old_password=data['old_password'],
            new_password=data['new_password']
        )
        
        if not result['success']:
            return jsonify({'error': result['message']}), 401
        
        logger.info(f"Password changed for user: {current_user_id}")
        return jsonify({'message': 'Password changed successfully'}), 200
        
    except Exception as e:
        logger.error(f"Change password error: {str(e)}")
        return jsonify({'error': 'Password change failed'}), 500
