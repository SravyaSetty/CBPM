# FILE 14: app/services/kpi_service.py - KPI Calculation Service
"""
Service for calculating all 13 KPIs
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)

class KPIService:
    """Calculate all CBPM KPIs"""
    
    @classmethod
    def calculate_all_kpis(cls, df: pd.DataFrame, df_features: pd.DataFrame) -> Dict:
        """
        Calculate all 13 KPIs
        
        Args:
            df: DataFrame with predictions
            df_features: DataFrame with engineered features
            
        Returns:
            Dict containing all KPIs
        """
        try:
            kpis = {
                'kpi_1': cls.calculate_kpi_1(df),
                'kpi_2': cls.calculate_kpi_2(df),
                'kpi_3': cls.calculate_kpi_3(df),
                'kpi_3b_2': cls.calculate_kpi_3b_2(df),
                'kpi_4': cls.calculate_kpi_4(df),
                'kpi_5': cls.calculate_kpi_5(df),
                'kpi_6': cls.calculate_kpi_6(df),
                'kpi_7': cls.calculate_kpi_7(df),
                'kpi_8': cls.calculate_kpi_8(df),
                'kpi_9': cls.calculate_kpi_9(df),
                'kpi_10': cls.calculate_kpi_10(df, df_features),
                'kpi_11': cls.calculate_kpi_11(df),
                'kpi_12': cls.calculate_kpi_12(df)
            }
            
            return kpis
            
        except Exception as e:
            logger.error(f"KPI calculation error: {str(e)}", exc_info=True)
            return {}
    
    @staticmethod
    def calculate_kpi_1(df: pd.DataFrame) -> Dict:
        """KPI 1: Health Indicator - Overall system health score"""
        total_points = len(df)
        anomalies = df['is_anomaly'].sum()
        normal_points = total_points - anomalies
        
        health_score = (normal_points / total_points * 100) if total_points > 0 else 0
        
        # Health status
        if health_score >= 95:
            status = "Excellent"
        elif health_score >= 85:
            status = "Good"
        elif health_score >= 70:
            status = "Fair"
        else:
            status = "Poor"
        
        return {
            'name': 'Health Indicator',
            'value': round(health_score, 2),
            'unit': '%',
            'status': status,
            'description': 'Overall system health based on normal operation ratio'
        }
    
    @staticmethod
    def calculate_kpi_2(df: pd.DataFrame) -> Dict:
        """KPI 2: Fault Type Distribution"""
        fault_counts = df[df['is_anomaly'] == 1]['fault_type'].value_counts().to_dict()
        total_faults = sum(fault_counts.values())
        
        fault_distribution = {}
        if total_faults > 0:
            for fault_type, count in fault_counts.items():
                fault_distribution[fault_type] = {
                    'count': int(count),
                    'percentage': round(count / total_faults * 100, 2)
                }
        
        return {
            'name': 'Fault Type Distribution',
            'distribution': fault_distribution,
            'total_faults': int(total_faults),
            'description': 'Distribution of detected fault types'
        }
    
    @staticmethod
    def calculate_kpi_3(df: pd.DataFrame) -> Dict:
        """KPI 3: Rolling Anomaly Rate - Anomaly rate over rolling windows"""
        window_size = 10
        rolling_anomaly = df['is_anomaly'].rolling(window=window_size, min_periods=1).mean() * 100
        
        current_rate = rolling_anomaly.iloc[-1] if len(rolling_anomaly) > 0 else 0
        avg_rate = rolling_anomaly.mean()
        max_rate = rolling_anomaly.max()
        min_rate = rolling_anomaly.min()
        
        # Trend detection
        if len(rolling_anomaly) >= 2:
            recent_trend = rolling_anomaly.iloc[-5:].mean() - rolling_anomaly.iloc[-10:-5].mean()
            if recent_trend > 5:
                trend = "Increasing"
            elif recent_trend < -5:
                trend = "Decreasing"
            else:
                trend = "Stable"
        else:
            trend = "Insufficient data"
        
        return {
            'name': 'Rolling Anomaly Rate',
            'current_rate': round(float(current_rate), 2),
            'average_rate': round(float(avg_rate), 2),
            'max_rate': round(float(max_rate), 2),
            'min_rate': round(float(min_rate), 2),
            'trend': trend,
            'window_size': window_size,
            'unit': '%',
            'description': 'Anomaly rate calculated over rolling windows'
        }
    
    @staticmethod
    def calculate_kpi_3b_2(df: pd.DataFrame) -> Dict:
        """KPI 3B/2: Prediction Confidence - Average confidence of predictions"""
        anomaly_confidence = df[df['is_anomaly'] == 1]['confidence']
        
        if len(anomaly_confidence) > 0:
            avg_confidence = anomaly_confidence.mean()
            min_confidence = anomaly_confidence.min()
            max_confidence = anomaly_confidence.max()
            
            # Reliability level
            if avg_confidence >= 0.9:
                reliability = "Very High"
            elif avg_confidence >= 0.75:
                reliability = "High"
            elif avg_confidence >= 0.6:
                reliability = "Moderate"
            else:
                reliability = "Low"
        else:
            avg_confidence = 1.0
            min_confidence = 1.0
            max_confidence = 1.0
            reliability = "N/A"
        
        return {
            'name': 'Prediction Confidence',
            'average_confidence': round(float(avg_confidence), 3),
            'min_confidence': round(float(min_confidence), 3),
            'max_confidence': round(float(max_confidence), 3),
            'reliability_level': reliability,
            'anomaly_count': int(len(anomaly_confidence)),
            'description': 'Confidence level of anomaly predictions'
        }
    
    @staticmethod
    def calculate_kpi_4(df: pd.DataFrame) -> Dict:
        """KPI 4: Time Since Last Anomaly"""
        anomaly_indices = df[df['is_anomaly'] == 1].index
        
        if len(anomaly_indices) > 0:
            last_anomaly_idx = anomaly_indices[-1]
            time_since = len(df) - last_anomaly_idx - 1
            
            # Time until next potential anomaly (simple prediction)
            if len(anomaly_indices) >= 2:
                intervals = np.diff(anomaly_indices)
                avg_interval = intervals.mean()
                predicted_next = int(avg_interval - time_since) if avg_interval > time_since else 0
            else:
                predicted_next = None
        else:
            time_since = len(df)
            predicted_next = None
        
        return {
            'name': 'Time Since Last Anomaly',
            'time_steps': int(time_since),
            'predicted_next_in': predicted_next,
            'description': 'Number of time steps since last detected anomaly'
        }
    
    @staticmethod
    def calculate_kpi_5(df: pd.DataFrame) -> Dict:
        """KPI 5: Decision Stability - Consistency of predictions over time"""
        window_size = 5
        
        # Calculate decision changes
        decision_changes = df['is_anomaly'].diff().abs().fillna(0)
        stability = 1 - (decision_changes.sum() / len(df)) if len(df) > 0 else 1
        
        # Rolling stability
        rolling_stability = 1 - decision_changes.rolling(window=window_size, min_periods=1).sum() / window_size
        current_stability = rolling_stability.iloc[-1] if len(rolling_stability) > 0 else 0
        
        # Stability level
        if stability >= 0.9:
            level = "Very Stable"
        elif stability >= 0.75:
            level = "Stable"
        elif stability >= 0.6:
            level = "Moderate"
        else:
            level = "Unstable"
        
        return {
            'name': 'Decision Stability',
            'overall_stability': round(float(stability), 3),
            'current_window_stability': round(float(current_stability), 3),
            'stability_level': level,
            'decision_changes': int(decision_changes.sum()),
            'window_size': window_size,
            'description': 'Consistency and stability of prediction decisions'
        }
    
    @staticmethod
    def calculate_kpi_6(df: pd.DataFrame) -> Dict:
        """KPI 6: Anomaly Severity Score"""
        if df['is_anomaly'].sum() > 0:
            # Calculate severity based on anomaly score
            severity_scores = df[df['is_anomaly'] == 1]['anomaly_score']
            
            avg_severity = severity_scores.mean()
            max_severity = severity_scores.max()
            
            # Normalize to 0-100 scale
            normalized_severity = min(100, max(0, avg_severity * 10))
            
            # Severity level
            if normalized_severity >= 80:
                level = "Critical"
            elif normalized_severity >= 60:
                level = "High"
            elif normalized_severity >= 40:
                level = "Medium"
            else:
                level = "Low"
        else:
            normalized_severity = 0
            level = "None"
            avg_severity = 0
            max_severity = 0
        
        return {
            'name': 'Anomaly Severity',
            'average_severity': round(float(normalized_severity), 2),
            'severity_level': level,
            'raw_average': round(float(avg_severity), 3),
            'max_severity': round(float(max_severity), 3),
            'description': 'Average severity level of detected anomalies'
        }
    
    @staticmethod
    def calculate_kpi_7(df: pd.DataFrame) -> Dict:
        """KPI 7: Window-Level Trends - Anomaly trends across time windows"""
        window_size = 20
        num_windows = len(df) // window_size
        
        window_stats = []
        
        for i in range(num_windows):
            start_idx = i * window_size
            end_idx = (i + 1) * window_size
            window_data = df.iloc[start_idx:end_idx]
            
            anomaly_rate = window_data['is_anomaly'].mean() * 100
            
            window_stats.append({
                'window_id': i + 1,
                'anomaly_rate': round(float(anomaly_rate), 2),
                'anomaly_count': int(window_data['is_anomaly'].sum())
            })
        
        # Overall trend
        if len(window_stats) >= 2:
            first_half_avg = np.mean([w['anomaly_rate'] for w in window_stats[:len(window_stats)//2]])
            second_half_avg = np.mean([w['anomaly_rate'] for w in window_stats[len(window_stats)//2:]])
            
            if second_half_avg > first_half_avg + 5:
                trend = "Increasing"
            elif second_half_avg < first_half_avg - 5:
                trend = "Decreasing"
            else:
                trend = "Stable"
        else:
            trend = "Insufficient data"
        
        return {
            'name': 'Window-Level Trends',
            'window_size': window_size,
            'num_windows': num_windows,
            'windows': window_stats,
            'overall_trend': trend,
            'description': 'Anomaly rate trends across time windows'
        }
    
    @staticmethod
    def calculate_kpi_8(df: pd.DataFrame) -> Dict:
        """KPI 8: Mean Time Between Failures (MTBF)"""
        anomaly_indices = df[df['is_anomaly'] == 1].index.tolist()
        
        if len(anomaly_indices) >= 2:
            intervals = np.diff(anomaly_indices)
            mtbf = intervals.mean()
            mtbf_std = intervals.std()
        else:
            mtbf = len(df)
            mtbf_std = 0
        
        return {
            'name': 'Mean Time Between Failures',
            'mtbf': round(float(mtbf), 2),
            'std_deviation': round(float(mtbf_std), 2),
            'anomaly_events': len(anomaly_indices),
            'unit': 'time steps',
            'description': 'Average time between anomaly occurrences'
        }
    
    @staticmethod
    def calculate_kpi_9(df: pd.DataFrame) -> Dict:
        """KPI 9: Detection Rate"""
        total_points = len(df)
        detected_anomalies = df['is_anomaly'].sum()
        
        detection_rate = (detected_anomalies / total_points * 100) if total_points > 0 else 0
        
        return {
            'name': 'Detection Rate',
            'rate': round(float(detection_rate), 2),
            'detected': int(detected_anomalies),
            'total': int(total_points),
            'unit': '%',
            'description': 'Percentage of data points flagged as anomalies'
        }
    
    @staticmethod
    def calculate_kpi_10(df: pd.DataFrame, df_features: pd.DataFrame) -> Dict:
        """KPI 10: Feature Importance Ranking"""
        # Calculate correlation with anomaly flag
        numeric_features = df_features.select_dtypes(include=[np.number]).columns
        
        correlations = {}
        for col in numeric_features:
            if col in df_features.columns:
                corr = abs(df_features[col].corr(df['is_anomaly']))
                if not np.isnan(corr):
                    correlations[col] = round(float(corr), 3)
        
        # Sort by correlation
        sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return {
            'name': 'Feature Importance',
            'top_features': [{'feature': f, 'importance': v} for f, v in sorted_features],
            'description': 'Most influential features for anomaly detection'
        }
    
    @staticmethod
    def calculate_kpi_11(df: pd.DataFrame) -> Dict:
        """KPI 11: System Uptime Percentage"""
        total_points = len(df)
        normal_points = (df['is_anomaly'] == 0).sum()
        
        uptime = (normal_points / total_points * 100) if total_points > 0 else 0
        
        # Uptime classification
        if uptime >= 99.9:
            classification = "Excellent (Three Nines)"
        elif uptime >= 99.0:
            classification = "Good (Two Nines)"
        elif uptime >= 95.0:
            classification = "Acceptable"
        else:
            classification = "Below Standard"
        
        return {
            'name': 'System Uptime',
            'uptime_percentage': round(float(uptime), 2),
            'classification': classification,
            'normal_points': int(normal_points),
            'total_points': int(total_points),
            'unit': '%',
            'description': 'Percentage of time system operated normally'
        }
    
    @staticmethod
    def calculate_kpi_12(df: pd.DataFrame) -> Dict:
        """KPI 12: Anomaly Cluster Analysis"""
        anomaly_indices = df[df['is_anomaly'] == 1].index.tolist()
        
        if len(anomaly_indices) < 2:
            return {
                'name': 'Anomaly Clustering',
                'clusters': 0,
                'isolated_anomalies': len(anomaly_indices),
                'largest_cluster_size': len(anomaly_indices),
                'description': 'Analysis of anomaly clustering patterns'
            }
        
        # Find clusters (anomalies within 5 time steps)
        clusters = []
        current_cluster = [anomaly_indices[0]]
        
        for i in range(1, len(anomaly_indices)):
            if anomaly_indices[i] - anomaly_indices[i-1] <= 5:
                current_cluster.append(anomaly_indices[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [anomaly_indices[i]]
        
        clusters.append(current_cluster)
        
        # Cluster statistics
        cluster_sizes = [len(c) for c in clusters]
        isolated_anomalies = sum(1 for size in cluster_sizes if size == 1)
        
        return {
            'name': 'Anomaly Clustering',
            'total_clusters': len(clusters),
            'isolated_anomalies': isolated_anomalies,
            'largest_cluster_size': max(cluster_sizes),
            'average_cluster_size': round(float(np.mean(cluster_sizes)), 2),
            'cluster_details': [{'cluster_id': i+1, 'size': len(c)} for i, c in enumerate(clusters)],
            'description': 'Analysis of how anomalies cluster together'
        }
    
    @classmethod
    def get_all_kpi_descriptions(cls) -> List[Dict]:
        """Get descriptions of all KPIs"""
        return [
            {
                'id': 'kpi_1',
                'name': 'Health Indicator',
                'description': 'Overall system health score based on normal operation ratio',
                'unit': 'percentage',
                'interpretation': 'Higher is better. >95% = Excellent, 85-95% = Good, 70-85% = Fair, <70% = Poor'
            },
            {
                'id': 'kpi_2',
                'name': 'Fault Type Distribution',
                'description': 'Distribution of detected fault types across anomalies',
                'unit': 'count & percentage',
                'interpretation': 'Shows which fault types are most common'
            },
            {
                'id': 'kpi_3',
                'name': 'Rolling Anomaly Rate',
                'description': 'Anomaly rate calculated over rolling time windows',
                'unit': 'percentage',
                'interpretation': 'Shows recent anomaly trends. Increasing trend = deteriorating'
            },
            {
                'id': 'kpi_3b_2',
                'name': 'Prediction Confidence',
                'description': 'Average confidence level of anomaly predictions',
                'unit': 'score (0-1)',
                'interpretation': '>0.9 = Very High, 0.75-0.9 = High, 0.6-0.75 = Moderate, <0.6 = Low'
            },
            {
                'id': 'kpi_4',
                'name': 'Time Since Last Anomaly',
                'description': 'Number of time steps since last detected anomaly',
                'unit': 'time steps',
                'interpretation': 'Higher values indicate longer stable operation'
            },
            {
                'id': 'kpi_5',
                'name': 'Decision Stability',
                'description': 'Consistency of predictions over time',
                'unit': 'score (0-1)',
                'interpretation': '>0.9 = Very Stable, 0.75-0.9 = Stable, 0.6-0.75 = Moderate, <0.6 = Unstable'
            },
            {
                'id': 'kpi_6',
                'name': 'Anomaly Severity',
                'description': 'Average severity level of detected anomalies',
                'unit': 'score (0-100)',
                'interpretation': '>80 = Critical, 60-80 = High, 40-60 = Medium, <40 = Low'
            },
            {
                'id': 'kpi_7',
                'name': 'Window-Level Trends',
                'description': 'Anomaly rate trends across time windows',
                'unit': 'percentage per window',
                'interpretation': 'Shows if anomalies are increasing, decreasing, or stable over time'
            },
            {
                'id': 'kpi_8',
                'name': 'Mean Time Between Failures',
                'description': 'Average time between anomaly occurrences',
                'unit': 'time steps',
                'interpretation': 'Higher MTBF indicates better reliability'
            },
            {
                'id': 'kpi_9',
                'name': 'Detection Rate',
                'description': 'Percentage of data points flagged as anomalies',
                'unit': 'percentage',
                'interpretation': 'Shows overall anomaly prevalence in the data'
            },
            {
                'id': 'kpi_10',
                'name': 'Feature Importance',
                'description': 'Most influential features for anomaly detection',
                'unit': 'correlation score',
                'interpretation': 'Shows which sensors/features contribute most to anomalies'
            },
            {
                'id': 'kpi_11',
                'name': 'System Uptime',
                'description': 'Percentage of time system operated normally',
                'unit': 'percentage',
                'interpretation': '>99.9% = Excellent, 99-99.9% = Good, 95-99% = Acceptable'
            },
            {
                'id': 'kpi_12',
                'name': 'Anomaly Clustering',
                'description': 'Analysis of how anomalies cluster together',
                'unit': 'cluster count',
                'interpretation': 'Shows if anomalies occur in bursts or isolated'
            }
        ]
