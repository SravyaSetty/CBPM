# FILE 6: app/routes/health.py - Health Check Endpoints
"""
Health check and system status endpoints
"""

from flask import Blueprint, jsonify, current_app
import psutil
import os
from datetime import datetime

health_bp = Blueprint('health', __name__)

@health_bp.route('/health', methods=['GET'])
def health_check():
    """
    Basic health check endpoint
    Returns service status and version
    """
    return jsonify({
        'status': 'healthy',
        'service': 'CBPM Anomaly Detection API',
        'version': current_app.config['API_VERSION'],
        'timestamp': datetime.utcnow().isoformat()
    }), 200


@health_bp.route('/health/detailed', methods=['GET'])
def detailed_health():
    """
    Detailed health check with system metrics
    """
    try:
        # System metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # Check model files
        models_exist = all([
            os.path.exists(current_app.config['ISOLATION_FOREST_PATH']),
            os.path.exists(current_app.config['RANDOM_FOREST_PATH'])
        ])
        
        health_data = {
            'status': 'healthy',
            'timestamp': datetime.utcnow().isoformat(),
            'version': current_app.config['API_VERSION'],
            'system': {
                'cpu_percent': cpu_percent,
                'memory': {
                    'total_mb': round(memory.total / (1024**2), 2),
                    'available_mb': round(memory.available / (1024**2), 2),
                    'percent_used': memory.percent
                },
                'disk': {
                    'total_gb': round(disk.total / (1024**3), 2),
                    'used_gb': round(disk.used / (1024**3), 2),
                    'free_gb': round(disk.free / (1024**3), 2),
                    'percent_used': disk.percent
                }
            },
            'models': {
                'loaded': models_exist,
                'isolation_forest': os.path.exists(current_app.config['ISOLATION_FOREST_PATH']),
                'random_forest': os.path.exists(current_app.config['RANDOM_FOREST_PATH'])
            }
        }
        
        # Determine overall health
        if not models_exist:
            health_data['status'] = 'degraded'
            health_data['message'] = 'ML models not found'
            return jsonify(health_data), 503
        
        if cpu_percent > 90 or memory.percent > 90:
            health_data['status'] = 'degraded'
            health_data['message'] = 'High resource usage'
            return jsonify(health_data), 200
        
        return jsonify(health_data), 200
        
    except Exception as e:
        current_app.logger.error(f"Health check error: {str(e)}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.utcnow().isoformat()
        }), 503


@health_bp.route('/health/ready', methods=['GET'])
def readiness_check():
    """
    Kubernetes readiness probe
    Checks if service is ready to accept traffic
    """
    try:
        # Check critical dependencies
        models_ready = all([
            os.path.exists(current_app.config['ISOLATION_FOREST_PATH']),
            os.path.exists(current_app.config['RANDOM_FOREST_PATH'])
        ])
        
        if models_ready:
            return jsonify({'status': 'ready'}), 200
        else:
            return jsonify({'status': 'not ready', 'reason': 'Models not loaded'}), 503
            
    except Exception as e:
        return jsonify({'status': 'not ready', 'error': str(e)}), 503


@health_bp.route('/health/live', methods=['GET'])
def liveness_check():
    """
    Kubernetes liveness probe
    Simple check that service is running
    """
    return jsonify({'status': 'alive'}), 200
