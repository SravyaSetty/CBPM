# FILE 4: app/__init__.py - Application Factory
"""
Flask Application Factory
Creates and configures the Flask application
"""

from flask import Flask, jsonify
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import logging
from logging.handlers import RotatingFileHandler
import os

# Initialize extensions
jwt = JWTManager()
limiter = Limiter(key_func=get_remote_address)

def create_app(config_name='development'):
    """
    Application factory pattern
    
    Args:
        config_name: Configuration environment (development/production/testing)
        
    Returns:
        Flask application instance
    """
    app = Flask(__name__)
    
    # Load configuration
    from config import config
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)
    
    # Initialize extensions
    jwt.init_app(app)
    limiter.init_app(app)
    
    CORS(app, 
         resources={r"/api/*": {
             "origins": app.config['CORS_ORIGINS'],
             "methods": app.config['CORS_METHODS'],
             "allow_headers": app.config['CORS_ALLOW_HEADERS']
         }})
    
    # Setup logging
    setup_logging(app)
    
    # Register blueprints
    register_blueprints(app)
    
    # Register error handlers
    register_error_handlers(app)
    
    # Register JWT handlers
    register_jwt_handlers(app)
    
    # Root endpoint
    @app.route('/')
    def index():
        return jsonify({
            'service': 'CBPM Anomaly Detection API',
            'version': app.config['API_VERSION'],
            'status': 'operational',
            'endpoints': {
                'health': '/health',
                'api_docs': '/api/docs',
                'api_base': '/api/v1'
            }
        }), 200
    
    app.logger.info(f'CBPM API started in {config_name} mode')
    
    return app


def setup_logging(app):
    """Configure application logging"""
    if not os.path.exists(app.config['LOG_DIR']):
        os.makedirs(app.config['LOG_DIR'])
    
    # File handler
    file_handler = RotatingFileHandler(
        app.config['LOG_FILE'],
        maxBytes=app.config['LOG_MAX_BYTES'],
        backupCount=app.config['LOG_BACKUP_COUNT']
    )
    
    file_handler.setFormatter(logging.Formatter(app.config['LOG_FORMAT']))
    file_handler.setLevel(getattr(logging, app.config['LOG_LEVEL']))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(app.config['LOG_FORMAT']))
    console_handler.setLevel(getattr(logging, app.config['LOG_LEVEL']))
    
    # Add handlers
    app.logger.addHandler(file_handler)
    app.logger.addHandler(console_handler)
    app.logger.setLevel(getattr(logging, app.config['LOG_LEVEL']))


def register_blueprints(app):
    """Register all application blueprints"""
    from app.routes.health import health_bp
    from app.routes.auth import auth_bp
    from app.routes.prediction import prediction_bp
    from app.routes.monitoring import monitoring_bp
    from app.routes.admin import admin_bp
    
    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp, url_prefix='/api/v1/auth')
    app.register_blueprint(prediction_bp, url_prefix='/api/v1/predict')
    app.register_blueprint(monitoring_bp, url_prefix='/api/v1/monitor')
    app.register_blueprint(admin_bp, url_prefix='/api/v1/admin')


def register_error_handlers(app):
    """Register custom error handlers"""
    from app.utils.error_handlers import (
        handle_400, handle_401, handle_403,
        handle_404, handle_429, handle_500,
        handle_validation_error
    )
    
    app.register_error_handler(400, handle_400)
    app.register_error_handler(401, handle_401)
    app.register_error_handler(403, handle_403)
    app.register_error_handler(404, handle_404)
    app.register_error_handler(429, handle_429)
    app.register_error_handler(500, handle_500)
    app.register_error_handler(ValueError, handle_validation_error)


def register_jwt_handlers(app):
    """Register JWT-specific handlers"""
    
    @jwt.expired_token_loader
    def expired_token_callback(jwt_header, jwt_payload):
        return jsonify({
            'error': 'Token has expired',
            'message': 'Please refresh your token'
        }), 401
    
    @jwt.invalid_token_loader
    def invalid_token_callback(error):
        return jsonify({
            'error': 'Invalid token',
            'message': 'Token verification failed'
        }), 401
    
    @jwt.unauthorized_loader
    def missing_token_callback(error):
        return jsonify({
            'error': 'Authorization required',
            'message': 'Request does not contain valid access token'
        }), 401
    
    @jwt.revoked_token_loader
    def revoked_token_callback(jwt_header, jwt_payload):
        return jsonify({
            'error': 'Token has been revoked',
            'message': 'Please login again'
        }), 401
