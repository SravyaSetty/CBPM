"""
Explainable AI module for CBPM fault detection.
Provides feature-level explanations for predictions.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from pathlib import Path

from features import extract_features_from_df


class FaultExplainer:
    """
    Explains why a prediction was made by analyzing feature contributions.
    """
    
    def __init__(self):
        """Initialize explainer with baseline statistics."""
        self.baseline_stats = None
        self.feature_names = [
            'rms', 'std', 'peak', 'peak_to_peak', 'crest_factor',
            'kurtosis', 'skewness', 'rms_freq', 'peak_freq',
            'spectral_centroid', 'spectral_rolloff', 'spectral_flux',
            'zero_crossing_rate', 'energy'
        ]
    
    def compute_baseline(self, normal_data_path: Path) -> None:
        """
        Compute baseline statistics from normal data.
        
        Args:
            normal_data_path: Path to folder containing normal CSV files
        """
        all_features = []
        
        # Load all normal files
        for csv_file in normal_data_path.rglob("*.csv"):
            try:
                df = pd.read_csv(csv_file)
                features, _ = extract_features_from_df(df)
                all_features.append(features)
            except Exception as e:
                print(f"Warning: Skipping {csv_file.name}: {e}")
                continue
        
        # Concatenate all features
        if not all_features:
            raise ValueError("No normal data files found!")
        
        all_features = np.vstack(all_features)
        
        # Compute statistics for each feature
        self.baseline_stats = {
            'mean': np.mean(all_features, axis=0),
            'std': np.std(all_features, axis=0),
            'median': np.median(all_features, axis=0),
            'q25': np.percentile(all_features, 25, axis=0),
            'q75': np.percentile(all_features, 75, axis=0),
        }
        
        print(f"✓ Baseline computed from {len(all_features)} windows")
    
    def explain_prediction(
        self, 
        features: np.ndarray,
        decision: str,
        fault_prediction: Dict = None
    ) -> Dict[str, any]:
        """
        Generate explanation for a prediction.
        
        Args:
            features: Extracted features (n_windows × n_features)
            decision: NORMAL or FAULTY
            fault_prediction: Fault classification result
            
        Returns:
            Dictionary with explanation details
        """
        if self.baseline_stats is None:
            raise ValueError("Baseline not computed! Call compute_baseline() first")
        
        # Compute aggregate features for this file
        file_features = np.mean(features, axis=0)
        
        # Compare with baseline
        deviations = []
        for i, feat_name in enumerate(self.feature_names):
            baseline_mean = self.baseline_stats['mean'][i]
            baseline_std = self.baseline_stats['std'][i]
            
            current_value = file_features[i]
            
            # Z-score (standard deviations from baseline)
            z_score = (current_value - baseline_mean) / (baseline_std + 1e-10)
            
            # Percentage change
            pct_change = ((current_value - baseline_mean) / (baseline_mean + 1e-10)) * 100
            
            deviations.append({
                'feature': feat_name,
                'current': float(current_value),
                'baseline': float(baseline_mean),
                'z_score': float(z_score),
                'pct_change': float(pct_change),
                'severity': 'high' if abs(z_score) > 3 else 'medium' if abs(z_score) > 2 else 'low'
            })
        
        # Sort by absolute deviation
        deviations.sort(key=lambda x: abs(x['z_score']), reverse=True)
        
        # Generate human-readable explanation
        explanation_text = self._generate_explanation_text(deviations[:5], decision, fault_prediction)
        
        return {
            'decision': decision,
            'top_deviations': deviations[:10],
            'explanation_text': explanation_text,
            'baseline_stats': self.baseline_stats,
        }
    
    def _generate_explanation_text(
        self,
        top_deviations: List[Dict],
        decision: str,
        fault_prediction: Dict = None
    ) -> str:
        """Generate human-readable explanation."""
        
        if decision == "NORMAL":
            text = "✅ **File classified as NORMAL**\n\n"
            text += "All vibration features are within expected ranges:\n"
            for dev in top_deviations[:3]:
                text += f"- {dev['feature']}: {dev['pct_change']:+.1f}% from baseline (acceptable)\n"
        else:
            text = "⚠️ **File classified as FAULTY**\n\n"
            
            if fault_prediction:
                fault_type = fault_prediction.get('predicted_fault', 'Unknown')
                confidence = fault_prediction.get('confidence', 0)
                text += f"**Predicted Fault:** {fault_type} ({confidence:.1%} confidence)\n\n"
            
            text += "**Key Anomalies Detected:**\n"
            for dev in top_deviations[:5]:
                severity_emoji = "🔴" if dev['severity'] == 'high' else "🟡" if dev['severity'] == 'medium' else "🟢"
                text += f"{severity_emoji} **{dev['feature'].upper()}**: "
                text += f"{abs(dev['pct_change']):.0f}% {'above' if dev['pct_change'] > 0 else 'below'} baseline "
                text += f"({abs(dev['z_score']):.1f}σ)\n"
                text += f"   Current: {dev['current']:.4f} | Baseline: {dev['baseline']:.4f}\n"
        
        return text
    
    def save_baseline(self, path: Path) -> None:
        """Save baseline statistics to disk."""
        import joblib
        if self.baseline_stats is None:
            raise ValueError("No baseline to save!")
        joblib.dump(self.baseline_stats, path)
        print(f"✓ Baseline saved to {path}")
    
    def load_baseline(self, path: Path) -> None:
        """Load baseline statistics from disk."""
        import joblib
        self.baseline_stats = joblib.load(path)
        print(f"✓ Baseline loaded from {path}")


# Convenience function
def explain_file_prediction(
    df: pd.DataFrame,
    decision: str,
    fault_prediction: Dict = None,
    baseline_path: Path = None
) -> Dict:
    """
    Quick explanation for a single file prediction.
    
    Args:
        df: Input DataFrame
        decision: NORMAL or FAULTY
        fault_prediction: Fault classification result
        baseline_path: Path to saved baseline (if None, uses default)
    
    Returns:
        Explanation dictionary
    """
    from config import PROJECT_ROOT
    
    explainer = FaultExplainer()
    
    # Load or compute baseline
    if baseline_path is None:
        baseline_path = PROJECT_ROOT / "models" / "baseline_stats.joblib"
    
    if baseline_path.exists():
        explainer.load_baseline(baseline_path)
    else:
        print("⚠️ Baseline not found. Computing from data_day1/Normal...")
        normal_path = PROJECT_ROOT / "data_day1" / "Normal"
        explainer.compute_baseline(normal_path)
        explainer.save_baseline(baseline_path)
    
    # Extract features
    features, _ = extract_features_from_df(df)
    
    # Generate explanation
    return explainer.explain_prediction(features, decision, fault_prediction)
