# FILE 20: app/utils/error_handlers.py - Error Handlers
"""
Custom error handlers
"""

from flask import jsonify, request
import logging

logger = logging.getLogger(__name__)

def handle_400(error):
    """Bad Request"""
    logger.warning(f"400 Bad Request: {request.url}")
    return jsonify({
        'error': 'Bad Request',
        'message': 'The request could not be understood or was missing required parameters',
        'status': 400
    }), 400


def handle_401(error):
    """Unauthorized"""
    logger.warning(f"401 Unauthorized: {request.url}")
    return jsonify({
        'error': 'Unauthorized',
        'message': 'Authentication is required and has failed or not been provided',
        'status': 401
    }), 401


def handle_403(error):
    """Forbidden"""
    logger.warning(f"403 Forbidden: {request.url}")
    return jsonify({
        'error': 'Forbidden',
        'message': 'You do not have permission to access this resource',
        'status': 403
    }), 403


def handle_404(error):
    """Not Found"""
    logger.info(f"404 Not Found: {request.url}")
    return jsonify({
        'error': 'Not Found',
        'message': 'The requested resource was not found',
        'status': 404
    }), 404


def handle_429(error):
    """Too Many Requests"""
    logger.warning(f"429 Rate Limited: {request.url}")
    return jsonify({
        'error': 'Too Many Requests',
        'message': 'Rate limit exceeded. Please try again later',
        'status': 429
    }), 429


def handle_500(error):
    """Internal Server Error"""
    logger.error(f"500 Internal Server Error: {request.url}", exc_info=True)
    return jsonify({
        'error': 'Internal Server Error',
        'message': 'An internal server error occurred',
        'status': 500
    }), 500


def handle_validation_error(error):
    """Validation Error"""
    logger.warning(f"Validation Error: {str(error)}")
    return jsonify({
        'error': 'Validation Error',
        'message': str(error),
        'status': 400
    }), 400
