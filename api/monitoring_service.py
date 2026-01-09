# FILE 16: app/services/monitoring_service.py - Monitoring Service
"""
Service for system monitoring and metrics
"""

import psutil
import os
from datetime import datetime, timedelta
from typing import Dict, List
import json
import logging

logger = logging.getLogger(__name__)

class MonitoringService:
    """System monitoring and metrics"""
    
    @classmethod
    def get_system_stats(cls, period: str = 'day') -> Dict:
        """Get system statistics for given period"""
        try:
            stats = {
                'timestamp': datetime.utcnow().isoformat(),
                'period': period,
                'predictions': cls._get_prediction_stats(period),
                'system': cls._get_system_metrics(),
                'api': cls._get_api_stats(period)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Get stats error: {str(e)}")
            return {}
    
    @classmethod
    def _get_prediction_stats(cls, period: str) -> Dict:
        """Get prediction statistics"""
        # TODO: Implement with database
        return {
            'total_predictions': 0,
            'total_anomalies': 0,
            'average_processing_time': 0
        }
    
    @classmethod
    def _get_system_metrics(cls) -> Dict:
        """Get current system metrics"""
        cpu = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        return {
            'cpu_percent': round(cpu, 2),
            'memory': {
                'total_gb': round(memory.total / (1024**3), 2),
                'available_gb': round(memory.available / (1024**3), 2),
                'percent_used': round(memory.percent, 2)
            },
            'disk': {
                'total_gb': round(disk.total / (1024**3), 2),
                'used_gb': round(disk.used / (1024**3), 2),
                'percent_used': round(disk.percent, 2)
            }
        }
    
    @classmethod
    def _get_api_stats(cls, period: str) -> Dict:
        """Get API statistics"""
        # TODO: Implement with request logging
        return {
            'total_requests': 0,
            'average_latency_ms': 0,
            'error_rate': 0
        }
    
    @classmethod
    def get_performance_metrics(cls) -> Dict:
        """Get detailed performance metrics"""
        try:
            metrics = {
                'timestamp': datetime.utcnow().isoformat(),
                'api_latency': {
                    'p50': 0,
                    'p95': 0,
                    'p99': 0
                },
                'throughput': {
                    'requests_per_minute': 0,
                    'predictions_per_minute': 0
                },
                'errors': {
                    'total_errors': 0,
                    'error_rate': 0
                }
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Performance metrics error: {str(e)}")
            return {}
    
    @classmethod
    def get_prediction_summary(cls, user_id: str, from_date: str = None, to_date: str = None) -> Dict:
        """Get prediction summary for user"""
        try:
            # TODO: Implement with database
            return {
                'total_predictions': 0,
                'total_anomalies_detected': 0,
                'average_anomaly_rate': 0,
                'most_common_fault': 'N/A'
            }
            
        except Exception as e:
            logger.error(f"Prediction summary error: {str(e)}")
            return {}
    
    @classmethod
    def get_anomaly_trends(cls, user_id: str, days: int = 7, granularity: str = 'day') -> List[Dict]:
        """Get anomaly trends"""
        try:
            # TODO: Implement with database
            trends = []
            
            return trends
            
        except Exception as e:
            logger.error(f"Anomaly trends error: {str(e)}")
            return []
    
    @classmethod
    def get_model_status(cls) -> Dict:
        """Get ML model status"""
        from app.services.model_service import ModelService
        return ModelService.get_detailed_status()
    
    @classmethod
    def get_system_logs(cls, level: str = 'INFO', limit: int = 100, offset: int = 0) -> List[Dict]:
        """Get system logs"""
        try:
            from flask import current_app
            log_file = current_app.config['LOG_FILE']
            
            logs = []
            
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    
                # Filter by level and apply pagination
                filtered = [line for line in lines if level in line]
                paginated = filtered[offset:offset+limit]
                
                logs = [{'entry': line.strip()} for line in paginated]
            
            return logs
            
        except Exception as e:
            logger.error(f"Get logs error: {str(e)}")
            return []
    
    @classmethod
    def get_error_summary(cls, hours: int = 24) -> Dict:
        """Get error summary"""
        try:
            # TODO: Implement proper error tracking
            return {
                'time_window_hours': hours,
                'total_errors': 0,
                'error_types': {},
                'error_rate': 0
            }
            
        except Exception as e:
            logger.error(f"Error summary error: {str(e)}")
            return {}
    
    @classmethod
    def get_active_alerts(cls) -> List[Dict]:
        """Get active system alerts"""
        try:
            alerts = []
            
            # Check CPU usage
            cpu = psutil.cpu_percent(interval=1)
            if cpu > 90:
                alerts.append({
                    'type': 'cpu',
                    'severity': 'high',
                    'message': f'CPU usage at {cpu}%',
                    'timestamp': datetime.utcnow().isoformat()
                })
            
            # Check memory
            memory = psutil.virtual_memory()
            if memory.percent > 90:
                alerts.append({
                    'type': 'memory',
                    'severity': 'high',
                    'message': f'Memory usage at {memory.percent}%',
                    'timestamp': datetime.utcnow().isoformat()
                })
            
            # Check disk space
            disk = psutil.disk_usage('/')
            if disk.percent > 90:
                alerts.append({
                    'type': 'disk',
                    'severity': 'high',
                    'message': f'Disk usage at {disk.percent}%',
                    'timestamp': datetime.utcnow().isoformat()
                })
            
            return alerts
            
        except Exception as e:
            logger.error(f"Get alerts error: {str(e)}")
            return []
