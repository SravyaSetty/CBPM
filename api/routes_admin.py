# FILE 10: app/routes/admin.py - Admin Management Endpoints
"""
Administrative endpoints for system management
"""

from flask import Blueprint, jsonify, request, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.services.admin_service import AdminService
from app.services.model_service import ModelService
from app.utils.decorators import admin_required
import logging

admin_bp = Blueprint('admin', __name__)
logger = logging.getLogger(__name__)

@admin_bp.route('/users', methods=['GET'])
@jwt_required()
@admin_required
def list_users():
    """
    List all users (Admin only)
    ---
    Query Parameters:
        limit (int): Number of users per page
        offset (int): Pagination offset
        role (str): Filter by role
    
    Returns:
        200: List of users
    """
    try:
        limit = min(int(request.args.get('limit', 50)), 100)
        offset = int(request.args.get('offset', 0))
        role = request.args.get('role')
        
        users = AdminService.list_users(
            limit=limit,
            offset=offset,
            role=role
        )
        
        return jsonify({
            'users': users,
            'count': len(users),
            'limit': limit,
            'offset': offset
        }), 200
        
    except Exception as e:
        logger.error(f"List users error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve users'}), 500


@admin_bp.route('/users/<user_id>', methods=['GET'])
@jwt_required()
@admin_required
def get_user(user_id):
    """
    Get specific user details (Admin only)
    ---
    Returns:
        200: User details
        404: User not found
    """
    try:
        user = AdminService.get_user_details(user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        return jsonify({'user': user}), 200
        
    except Exception as e:
        logger.error(f"Get user error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve user'}), 500


@admin_bp.route('/users/<user_id>', methods=['PUT'])
@jwt_required()
@admin_required
def update_user(user_id):
    """
    Update user details (Admin only)
    ---
    Request Body:
        role (str): Update user role
        active (bool): Enable/disable user
    
    Returns:
        200: User updated
        404: User not found
    """
    try:
        data = request.get_json()
        
        result = AdminService.update_user(user_id, data)
        
        if not result['success']:
            return jsonify({'error': result['message']}), 404
        
        logger.info(f"User {user_id} updated by admin {get_jwt_identity()}")
        
        return jsonify({
            'message': 'User updated successfully',
            'user': result['user']
        }), 200
        
    except Exception as e:
        logger.error(f"Update user error: {str(e)}")
        return jsonify({'error': 'Failed to update user'}), 500


@admin_bp.route('/users/<user_id>', methods=['DELETE'])
@jwt_required()
@admin_required
def delete_user(user_id):
    """
    Delete user (Admin only)
    ---
    Returns:
        200: User deleted
        404: User not found
    """
    try:
        result = AdminService.delete_user(user_id)
        
        if not result['success']:
            return jsonify({'error': result['message']}), 404
        
        logger.warning(f"User {user_id} deleted by admin {get_jwt_identity()}")
        
        return jsonify({'message': 'User deleted successfully'}), 200
        
    except Exception as e:
        logger.error(f"Delete user error: {str(e)}")
        return jsonify({'error': 'Failed to delete user'}), 500


@admin_bp.route('/models/retrain', methods=['POST'])
@jwt_required()
@admin_required
def retrain_models():
    """
    Trigger model retraining (Admin only)
    ---
    Request Body:
        data_path (str): Path to training data
        model_type (str): isolation_forest/random_forest/both
    
    Returns:
        202: Retraining started
        400: Invalid parameters
    """
    try:
        data = request.get_json()
        
        if not data.get('data_path'):
            return jsonify({'error': 'data_path required'}), 400
        
        model_type = data.get('model_type', 'both')
        
        result = ModelService.retrain_models(
            data_path=data['data_path'],
            model_type=model_type
        )
        
        logger.info(f"Model retraining initiated by {get_jwt_identity()}")
        
        return jsonify({
            'message': 'Retraining started',
            'job_id': result['job_id']
        }), 202
        
    except Exception as e:
        logger.error(f"Retrain error: {str(e)}")
        return jsonify({'error': 'Failed to start retraining'}), 500


@admin_bp.route('/models/status', methods=['GET'])
@jwt_required()
@admin_required
def get_models_status():
    """
    Get detailed model information (Admin only)
    ---
    Returns:
        200: Model details, versions, metrics
    """
    try:
        status = ModelService.get_detailed_status()
        
        return jsonify(status), 200
        
    except Exception as e:
        logger.error(f"Model status error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve model status'}), 500


@admin_bp.route('/config', methods=['GET'])
@jwt_required()
@admin_required
def get_config():
    """
    Get current system configuration (Admin only)
    ---
    Returns:
        200: System configuration
    """
    try:
        config = AdminService.get_system_config()
        return jsonify({'config': config}), 200
        
    except Exception as e:
        logger.error(f"Get config error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve config'}), 500


@admin_bp.route('/config', methods=['PUT'])
@jwt_required()
@admin_required
def update_config():
    """
    Update system configuration (Admin only)
    ---
    Request Body:
        Key-value pairs of configuration settings
    
    Returns:
        200: Configuration updated
        400: Invalid configuration
    """
    try:
        data = request.get_json()
        
        result = AdminService.update_system_config(data)
        
        if not result['success']:
            return jsonify({'error': result['message']}), 400
        
        logger.warning(f"System config updated by {get_jwt_identity()}")
        
        return jsonify({
            'message': 'Configuration updated',
            'config': result['config']
        }), 200
        
    except Exception as e:
        logger.error(f"Update config error: {str(e)}")
        return jsonify({'error': 'Failed to update config'}), 500


@admin_bp.route('/maintenance/mode', methods=['POST'])
@jwt_required()
@admin_required
def set_maintenance_mode():
    """
    Enable/disable maintenance mode (Admin only)
    ---
    Request Body:
        enabled (bool): Enable or disable maintenance
        message (str): Maintenance message
    
    Returns:
        200: Maintenance mode updated
    """
    try:
        data = request.get_json()
        enabled = data.get('enabled', False)
        message = data.get('message', 'System under maintenance')
        
        AdminService.set_maintenance_mode(enabled, message)
        
        logger.warning(f"Maintenance mode {'enabled' if enabled else 'disabled'} by {get_jwt_identity()}")
        
        return jsonify({
            'message': 'Maintenance mode updated',
            'enabled': enabled
        }), 200
        
    except Exception as e:
        logger.error(f"Maintenance mode error: {str(e)}")
        return jsonify({'error': 'Failed to update maintenance mode'}), 500


@admin_bp.route('/cache/clear', methods=['POST'])
@jwt_required()
@admin_required
def clear_cache():
    """
    Clear system cache (Admin only)
    ---
    Returns:
        200: Cache cleared
    """
    try:
        AdminService.clear_system_cache()
        
        logger.info(f"Cache cleared by {get_jwt_identity()}")
        
        return jsonify({'message': 'Cache cleared successfully'}), 200
        
    except Exception as e:
        logger.error(f"Clear cache error: {str(e)}")
        return jsonify({'error': 'Failed to clear cache'}), 500


@admin_bp.route('/database/backup', methods=['POST'])
@jwt_required()
@admin_required
def create_database_backup():
    """
    Create database backup (Admin only)
    ---
    Returns:
        200: Backup created
    """
    try:
        backup_path = AdminService.create_database_backup()
        
        logger.info(f"Database backup created by {get_jwt_identity()}")
        
        return jsonify({
            'message': 'Backup created successfully',
            'backup_path': backup_path
        }), 200
        
    except Exception as e:
        logger.error(f"Backup error: {str(e)}")
        return jsonify({'error': 'Failed to create backup'}), 500
