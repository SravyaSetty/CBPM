# FILE 9: app/routes/monitoring.py - System Monitoring & Metrics
"""
Monitoring, metrics, and analytics endpoints
"""

from flask import Blueprint, jsonify, current_app, request
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.services.monitoring_service import MonitoringService
from app.utils.decorators import admin_required
import logging

monitoring_bp = Blueprint('monitoring', __name__)
logger = logging.getLogger(__name__)

@monitoring_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_system_stats():
    """
    Get system statistics and metrics
    ---
    Query Parameters:
        period (str): Time period (hour/day/week/month)
    
    Returns:
        200: System statistics
    """
    try:
        user_id = get_jwt_identity()
        period = request.args.get('period', 'day')
        
        stats = MonitoringService.get_system_stats(period)
        
        return jsonify({
            'period': period,
            'stats': stats,
            'timestamp': stats.get('timestamp')
        }), 200
        
    except Exception as e:
        logger.error(f"Get stats error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve statistics'}), 500


@monitoring_bp.route('/performance', methods=['GET'])
@jwt_required()
@admin_required
def get_performance_metrics():
    """
    Get detailed performance metrics (Admin only)
    ---
    Returns:
        200: Performance metrics including API latency, throughput
    """
    try:
        metrics = MonitoringService.get_performance_metrics()
        
        return jsonify({
            'performance': metrics
        }), 200
        
    except Exception as e:
        logger.error(f"Performance metrics error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve metrics'}), 500


@monitoring_bp.route('/predictions/summary', methods=['GET'])
@jwt_required()
def get_prediction_summary():
    """
    Get prediction summary statistics
    ---
    Query Parameters:
        from_date (str): Start date (ISO format)
        to_date (str): End date (ISO format)
    
    Returns:
        200: Prediction summary with anomaly rates, KPI trends
    """
    try:
        user_id = get_jwt_identity()
        from_date = request.args.get('from_date')
        to_date = request.args.get('to_date')
        
        summary = MonitoringService.get_prediction_summary(
            user_id=user_id,
            from_date=from_date,
            to_date=to_date
        )
        
        return jsonify(summary), 200
        
    except Exception as e:
        logger.error(f"Prediction summary error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve summary'}), 500


@monitoring_bp.route('/anomaly-trends', methods=['GET'])
@jwt_required()
def get_anomaly_trends():
    """
    Get anomaly detection trends over time
    ---
    Query Parameters:
        days (int): Number of days to analyze (default: 7)
        granularity (str): hour/day (default: day)
    
    Returns:
        200: Time-series anomaly trends
    """
    try:
        user_id = get_jwt_identity()
        days = int(request.args.get('days', 7))
        granularity = request.args.get('granularity', 'day')
        
        trends = MonitoringService.get_anomaly_trends(
            user_id=user_id,
            days=days,
            granularity=granularity
        )
        
        return jsonify({
            'trends': trends,
            'days': days,
            'granularity': granularity
        }), 200
        
    except Exception as e:
        logger.error(f"Anomaly trends error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve trends'}), 500


@monitoring_bp.route('/model/status', methods=['GET'])
@jwt_required()
def get_model_status():
    """
    Get ML model status and health
    ---
    Returns:
        200: Model status, version, performance metrics
    """
    try:
        status = MonitoringService.get_model_status()
        
        return jsonify(status), 200
        
    except Exception as e:
        logger.error(f"Model status error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve model status'}), 500


@monitoring_bp.route('/logs', methods=['GET'])
@jwt_required()
@admin_required
def get_system_logs():
    """
    Get system logs (Admin only)
    ---
    Query Parameters:
        level (str): Log level filter (INFO/WARNING/ERROR)
        limit (int): Number of log entries (max 1000)
        offset (int): Pagination offset
    
    Returns:
        200: System logs
    """
    try:
        level = request.args.get('level', 'INFO')
        limit = min(int(request.args.get('limit', 100)), 1000)
        offset = int(request.args.get('offset', 0))
        
        logs = MonitoringService.get_system_logs(
            level=level,
            limit=limit,
            offset=offset
        )
        
        return jsonify({
            'logs': logs,
            'count': len(logs),
            'limit': limit,
            'offset': offset
        }), 200
        
    except Exception as e:
        logger.error(f"Get logs error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve logs'}), 500


@monitoring_bp.route('/errors', methods=['GET'])
@jwt_required()
@admin_required
def get_error_summary():
    """
    Get error summary and statistics (Admin only)
    ---
    Query Parameters:
        hours (int): Time window in hours (default: 24)
    
    Returns:
        200: Error summary with counts, types, trends
    """
    try:
        hours = int(request.args.get('hours', 24))
        
        error_summary = MonitoringService.get_error_summary(hours)
        
        return jsonify(error_summary), 200
        
    except Exception as e:
        logger.error(f"Error summary error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve error summary'}), 500


@monitoring_bp.route('/alerts', methods=['GET'])
@jwt_required()
@admin_required
def get_system_alerts():
    """
    Get active system alerts (Admin only)
    ---
    Returns:
        200: Active alerts and warnings
    """
    try:
        alerts = MonitoringService.get_active_alerts()
        
        return jsonify({
            'alerts': alerts,
            'count': len(alerts)
        }), 200
        
    except Exception as e:
        logger.error(f"Get alerts error: {str(e)}")
        return jsonify({'error': 'Failed to retrieve alerts'}), 500
