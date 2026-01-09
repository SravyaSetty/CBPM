"""
Uncertainty quantification for CBPM fault detection.
Provides confidence intervals and uncertainty estimates.
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from pathlib import Path
import joblib


class UncertaintyEstimator:
    """
    Estimates prediction uncertainty using various methods.
    """
    
    def __init__(self):
        """Initialize uncertainty estimator."""
        self.calibration_data = None
    
    def estimate_anomaly_uncertainty(
        self,
        scores: np.ndarray,
        threshold: float,
        anomalous_fraction: float
    ) -> Dict[str, float]:
        """
        Estimate uncertainty in anomaly detection decision.
        
        Args:
            scores: Anomaly scores for all windows
            threshold: Decision threshold
            anomalous_fraction: Fraction of anomalous windows
            
        Returns:
            Dict with uncertainty metrics
        """
        # Compute score statistics
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        
        # Distance from threshold
        threshold_distance = abs(mean_score - threshold)
        threshold_distance_sigma = threshold_distance / (std_score + 1e-10)
        
        # Consistency metric (how consistent are window-level predictions)
        n_anom = int((scores < threshold).sum())
        n_total = len(scores)
        
        # Binomial standard error for anomalous_fraction
        p = anomalous_fraction
        se = np.sqrt(p * (1 - p) / n_total) if n_total > 0 else 0.0
        
        # Confidence interval for anomalous fraction (95% CI)
        ci_lower = max(0.0, p - 1.96 * se)
        ci_upper = min(1.0, p + 1.96 * se)
        
        # Uncertainty level categorization
        if threshold_distance_sigma > 3.0:
            uncertainty_level = "LOW"  # Very clear decision
        elif threshold_distance_sigma > 2.0:
            uncertainty_level = "MEDIUM"  # Somewhat clear
        elif threshold_distance_sigma > 1.0:
            uncertainty_level = "HIGH"  # Borderline
        else:
            uncertainty_level = "VERY_HIGH"  # Very uncertain
        
        # Decision stability (coefficient of variation)
        cv = std_score / (abs(mean_score) + 1e-10)
        
        return {
            "mean_score": mean_score,
            "std_score": std_score,
            "threshold_distance": threshold_distance,
            "threshold_distance_sigma": threshold_distance_sigma,
            "anomalous_fraction_ci_lower": ci_lower,
            "anomalous_fraction_ci_upper": ci_upper,
            "anomalous_fraction_se": se,
            "uncertainty_level": uncertainty_level,
            "decision_stability": float(1.0 / (1.0 + cv)),  # Higher = more stable
            "n_windows": n_total,
        }
    
    def estimate_fault_classification_uncertainty(
        self,
        probabilities: np.ndarray,
        predicted_class: int,
        top_k: int = 3
    ) -> Dict[str, float]:
        """
        Estimate uncertainty in fault classification.
        
        Args:
            probabilities: Class probability distribution
            predicted_class: Index of predicted class
            top_k: Number of top classes to consider
            
        Returns:
            Dict with uncertainty metrics
        """
        # Main prediction confidence
        max_prob = float(probabilities[predicted_class])
        
        # Margin (difference between top 2 classes)
        sorted_probs = np.sort(probabilities)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
        
        # Entropy (uncertainty across all classes)
        # Higher entropy = more uncertain
        probs_nonzero = probabilities[probabilities > 0]
        entropy = float(-np.sum(probs_nonzero * np.log(probs_nonzero + 1e-10)))
        
        # Normalized entropy (0 = certain, 1 = maximum uncertainty)
        n_classes = len(probabilities)
        max_entropy = np.log(n_classes)
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        
        # Gini impurity
        gini = float(1.0 - np.sum(probabilities ** 2))
        
        # Top-k confidence (sum of top k probabilities)
        topk_confidence = float(np.sum(sorted_probs[:top_k]))
        
        # Confidence interval using Wilson score interval
        n_samples = 1000  # Assuming this comes from aggregating many windows
        z = 1.96  # 95% confidence
        
        p = max_prob
        ci_lower = (p + z**2/(2*n_samples) - z*np.sqrt(p*(1-p)/n_samples + z**2/(4*n_samples**2))) / (1 + z**2/n_samples)
        ci_upper = (p + z**2/(2*n_samples) + z*np.sqrt(p*(1-p)/n_samples + z**2/(4*n_samples**2))) / (1 + z**2/n_samples)
        
        ci_lower = max(0.0, ci_lower)
        ci_upper = min(1.0, ci_upper)
        ci_width = ci_upper - ci_lower
        
        # Uncertainty level based on multiple factors
        if max_prob > 0.90 and margin > 0.15 and normalized_entropy < 0.3:
            uncertainty_level = "LOW"
        elif max_prob > 0.75 and margin > 0.10:
            uncertainty_level = "MEDIUM"
        elif max_prob > 0.60:
            uncertainty_level = "HIGH"
        else:
            uncertainty_level = "VERY_HIGH"
        
        return {
            "confidence": max_prob,
            "confidence_ci_lower": ci_lower,
            "confidence_ci_upper": ci_upper,
            "confidence_ci_width": ci_width,
            "margin": margin,
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "gini_impurity": gini,
            "topk_confidence": topk_confidence,
            "uncertainty_level": uncertainty_level,
        }
    
    def get_recommendation(
        self,
        decision: str,
        anomaly_uncertainty: Dict,
        fault_uncertainty: Dict = None
    ) -> str:
        """
        Generate recommendation based on uncertainty levels.
        
        Args:
            decision: NORMAL or FAULTY
            anomaly_uncertainty: Uncertainty dict from anomaly detection
            fault_uncertainty: Uncertainty dict from fault classification (optional)
            
        Returns:
            Human-readable recommendation string
        """
        anom_level = anomaly_uncertainty["uncertainty_level"]
        
        if decision == "NORMAL":
            if anom_level == "LOW":
                return "✅ High confidence - System is operating normally"
            elif anom_level == "MEDIUM":
                return "⚠️ Medium confidence - Monitor for changes, no immediate action required"
            elif anom_level == "HIGH":
                return "⚠️ Borderline case - Recommend manual inspection or repeat measurement"
            else:
                return "🚨 Very uncertain - Strong recommendation for manual inspection"
        
        else:  # FAULTY
            if fault_uncertainty:
                fault_level = fault_uncertainty["uncertainty_level"]
                
                if anom_level == "LOW" and fault_level == "LOW":
                    return "🚨 High confidence fault detected - Immediate maintenance recommended"
                elif anom_level in ["LOW", "MEDIUM"] and fault_level in ["LOW", "MEDIUM"]:
                    return "⚠️ Fault detected with good confidence - Schedule inspection soon"
                elif anom_level == "HIGH" or fault_level == "HIGH":
                    return "⚠️ Possible fault detected - Recommend verification and additional testing"
                else:
                    return "⚠️ Uncertain fault indication - Manual inspection strongly recommended"
            else:
                if anom_level == "LOW":
                    return "🚨 Fault detected with high confidence - Maintenance required"
                elif anom_level == "MEDIUM":
                    return "⚠️ Fault detected - Recommend inspection"
                else:
                    return "⚠️ Possible fault - Further investigation needed"


# Convenience function
def compute_prediction_uncertainty(
    result: Dict,
) -> Dict:
    """
    Compute uncertainty metrics for a prediction result.
    
    Args:
        result: Prediction result from predict_adaptive
        
    Returns:
        Result dict with added uncertainty information
    """
    estimator = UncertaintyEstimator()
    
    # Anomaly detection uncertainty
    anomaly_uncertainty = estimator.estimate_anomaly_uncertainty(
        scores=result["scores"],
        threshold=result["threshold"],
        anomalous_fraction=result["anomalous_fraction"]
    )
    
    result["anomaly_uncertainty"] = anomaly_uncertainty
    
    # Fault classification uncertainty (if applicable)
    if result["decision"] == "FAULTY" and "fault_prediction" in result:
        fault_pred = result["fault_prediction"]
        
        if "probabilities" in fault_pred and fault_pred["probabilities"] is not None:
            # Get class probabilities
            probs = fault_pred["probabilities"]
            predicted_idx = fault_pred.get("predicted_class_index", 0)
            
            fault_uncertainty = estimator.estimate_fault_classification_uncertainty(
                probabilities=probs,
                predicted_class=predicted_idx
            )
            
            result["fault_uncertainty"] = fault_uncertainty
        else:
            result["fault_uncertainty"] = None
    else:
        result["fault_uncertainty"] = None
    
    # Generate recommendation
    recommendation = estimator.get_recommendation(
        decision=result["decision"],
        anomaly_uncertainty=anomaly_uncertainty,
        fault_uncertainty=result.get("fault_uncertainty")
    )
    
    result["uncertainty_recommendation"] = recommendation
    
    return result
