# FILE 13: app/services/prediction_service.py - Core Prediction Service
"""
Main prediction service integrating ML models and KPI calculation
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
import joblib
import os
import json
import logging

logger = logging.getLogger(__name__)

class PredictionService:
    """Core prediction service"""
    
    # Model cache
    _isolation_forest = None
    _random_forest = None
    _scaler = None
    
    # Required columns for CBPM data
    REQUIRED_COLUMNS = [
        'Timestamp', 'Temperature', 'Vibration', 'Pressure',
        'Speed', 'Current', 'Voltage', 'Load'
    ]
    
    @classmethod
    def load_models(cls, config):
        """Load ML models into memory"""
        try:
            if cls._isolation_forest is None:
                logger.info("Loading Isolation Forest model...")
                cls._isolation_forest = joblib.load(config['ISOLATION_FOREST_PATH'])
            
            if cls._random_forest is None:
                logger.info("Loading Random Forest classifier...")
                cls._random_forest = joblib.load(config['RANDOM_FOREST_PATH'])
            
            if cls._scaler is None and os.path.exists(config.get('SCALER_PATH', '')):
                logger.info("Loading scaler...")
                cls._scaler = joblib.load(config['SCALER_PATH'])
            
            logger.info("Models loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            return False
    
    @classmethod
    def predict_from_dataframe(
        cls,
        df: pd.DataFrame,
        include_kpis: bool = True,
        threshold: Optional[float] = None,
        user_id: Optional[str] = None
    ) -> Dict:
        """
        Main prediction method
        
        Args:
            df: Input DataFrame
            include_kpis: Include all 13 KPIs
            threshold: Custom confidence threshold
            user_id: User making the request
            
        Returns:
            Dict with predictions and KPIs
        """
        try:
            from flask import current_app
            from app.services.kpi_service import KPIService
            
            # Load models if not loaded
            if cls._isolation_forest is None or cls._random_forest is None:
                cls.load_models(current_app.config)
            
            # Feature engineering
            df_features = cls._extract_features(df)
            
            # Anomaly detection
            anomaly_scores = cls._isolation_forest.predict(df_features)
            anomaly_proba = cls._isolation_forest.score_samples(df_features)
            
            # Convert to binary (1 = anomaly, 0 = normal)
            df['is_anomaly'] = (anomaly_scores == -1).astype(int)
            df['anomaly_score'] = -anomaly_proba  # Negative for better interpretation
            
            # Fault classification for anomalies
            anomaly_indices = df[df['is_anomaly'] == 1].index
            
            if len(anomaly_indices) > 0:
                fault_predictions = cls._random_forest.predict(df_features.iloc[anomaly_indices])
                fault_proba = cls._random_forest.predict_proba(df_features.iloc[anomaly_indices])
                
                df.loc[anomaly_indices, 'fault_type'] = fault_predictions
                df.loc[anomaly_indices, 'confidence'] = fault_proba.max(axis=1)
            else:
                df['fault_type'] = 'Normal'
                df['confidence'] = 1.0
            
            # Apply adaptive override if needed
            df = cls._apply_adaptive_override(df, df_features)
            
            # Calculate KPIs if requested
            kpis = {}
            if include_kpis:
                kpis = KPIService.calculate_all_kpis(df, df_features)
            
            # Generate summary
            summary = cls._generate_summary(df)
            
            # Log prediction
            cls._log_prediction(df, summary, user_id)
            
            # Prepare result
            result = {
                'success': True,
                'summary': summary,
                'predictions': df[['Timestamp', 'is_anomaly', 'anomaly_score', 
                                  'fault_type', 'confidence']].to_dict('records'),
            }
            
            if include_kpis:
                result['kpis'] = kpis
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}", exc_info=True)
            return {
                'success': False,
                'error': str(e)
            }
    
    @classmethod
    def _extract_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features for ML models
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        df_features = df.copy()
        
        # Rolling statistics (window=5)
        for col in ['Temperature', 'Vibration', 'Pressure', 'Speed', 'Current', 'Voltage']:
            if col in df.columns:
                df_features[f'{col}_rolling_mean'] = df[col].rolling(window=5, min_periods=1).mean()
                df_features[f'{col}_rolling_std'] = df[col].rolling(window=5, min_periods=1).std().fillna(0)
                df_features[f'{col}_rolling_max'] = df[col].rolling(window=5, min_periods=1).max()
                df_features[f'{col}_rolling_min'] = df[col].rolling(window=5, min_periods=1).min()
        
        # Rate of change
        for col in ['Temperature', 'Vibration', 'Pressure']:
            if col in df.columns:
                df_features[f'{col}_rate_of_change'] = df[col].diff().fillna(0)
        
        # Interaction features
        if 'Current' in df.columns and 'Voltage' in df.columns:
            df_features['Power'] = df['Current'] * df['Voltage']
        
        if 'Speed' in df.columns and 'Load' in df.columns:
            df_features['Speed_Load_ratio'] = df['Speed'] / (df['Load'] + 1)
        
        # Drop non-numeric columns
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        df_features = df_features[numeric_cols]
        
        # Fill any remaining NaN
        df_features = df_features.fillna(0)
        
        return df_features
    
    @classmethod
    def _apply_adaptive_override(cls, df: pd.DataFrame, df_features: pd.DataFrame) -> pd.DataFrame:
        """
        Apply adaptive threshold override to catch edge cases
        
        Args:
            df: DataFrame with predictions
            df_features: Feature DataFrame
            
        Returns:
            Updated DataFrame
        """
        # Define thresholds
        thresholds = {
            'Temperature': {'high': 90, 'low': 10},
            'Vibration': {'high': 80},
            'Pressure': {'high': 150, 'low': 20}
        }
        
        # Check for threshold violations
        for col, limits in thresholds.items():
            if col in df.columns:
                if 'high' in limits:
                    override_high = df[col] > limits['high']
                    df.loc[override_high, 'is_anomaly'] = 1
                    df.loc[override_high, 'fault_type'] = f'High_{col}'
                    df.loc[override_high, 'confidence'] = 1.0
                
                if 'low' in limits:
                    override_low = df[col] < limits['low']
                    df.loc[override_low, 'is_anomaly'] = 1
                    df.loc[override_low, 'fault_type'] = f'Low_{col}'
                    df.loc[override_low, 'confidence'] = 1.0
        
        return df
    
    @classmethod
    def _generate_summary(cls, df: pd.DataFrame) -> Dict:
        """Generate prediction summary"""
        total_points = len(df)
        total_anomalies = df['is_anomaly'].sum()
        anomaly_rate = (total_anomalies / total_points * 100) if total_points > 0 else 0
        
        # Fault type distribution
        fault_distribution = df[df['is_anomaly'] == 1]['fault_type'].value_counts().to_dict()
        
        # Average confidence
        avg_confidence = df[df['is_anomaly'] == 1]['confidence'].mean() if total_anomalies > 0 else 0
        
        return {
            'total_points': int(total_points),
            'total_anomalies': int(total_anomalies),
            'anomaly_rate': round(float(anomaly_rate), 2),
            'fault_distribution': fault_distribution,
            'average_confidence': round(float(avg_confidence), 3) if not np.isnan(avg_confidence) else 0
        }
    
    @classmethod
    def _log_prediction(cls, df: pd.DataFrame, summary: Dict, user_id: Optional[str]):
        """Log prediction for audit trail"""
        try:
            log_dir = 'logs/predictions'
            os.makedirs(log_dir, exist_ok=True)
            
            log_entry = {
                'timestamp': datetime.utcnow().isoformat(),
                'user_id': user_id,
                'summary': summary
            }
            
            log_file = os.path.join(log_dir, f'predictions_{datetime.now().strftime("%Y%m%d")}.jsonl')
            
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
                
        except Exception as e:
            logger.warning(f"Failed to log prediction: {str(e)}")
    
    @classmethod
    def predict_single(cls, df: pd.DataFrame, user_id: Optional[str] = None) -> Dict:
        """Predict single data point"""
        result = cls.predict_from_dataframe(df, include_kpis=False, user_id=user_id)
        
        if result['success'] and result['predictions']:
            result['prediction'] = result['predictions'][0]
            del result['predictions']
        
        return result
    
    @classmethod
    def get_required_columns(cls) -> List[str]:
        """Get list of required columns"""
        return cls.REQUIRED_COLUMNS.copy()
    
    @classmethod
    def get_data_schema(cls) -> Dict:
        """Get data schema definition"""
        return {
            'required_columns': cls.REQUIRED_COLUMNS,
            'column_types': {
                'Timestamp': 'string (ISO format)',
                'Temperature': 'float',
                'Vibration': 'float',
                'Pressure': 'float',
                'Speed': 'float',
                'Current': 'float',
                'Voltage': 'float',
                'Load': 'float'
            },
            'example': {
                'Timestamp': '2025-01-01T00:00:00',
                'Temperature': 75.5,
                'Vibration': 45.2,
                'Pressure': 100.0,
                'Speed': 1500.0,
                'Current': 10.5,
                'Voltage': 220.0,
                'Load': 50.0
            }
        }
    
    @classmethod
    def get_user_history(
        cls,
        user_id: str,
        limit: int = 10,
        offset: int = 0,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None
    ) -> List[Dict]:
        """Get prediction history for user"""
        # TODO: Implement with database
        return []
    
    @classmethod
    def export_prediction_csv(cls, prediction_id: str, user_id: str) -> Optional[str]:
        """Export prediction results as CSV"""
        # TODO: Implement
        return None
