from __future__ import annotations

"""
Fault classification module for CBPM bearing diagnostics.

Predicts specific fault type for files already flagged as FAULTY by anomaly detector.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

from config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
FAULT_MODEL_DIR = MODELS_DIR / "fault_classifier_v1"


class FaultClassifier:
    """Production-ready fault type classifier with confidence scores."""
    
    def __init__(self, model_dir: Path = FAULT_MODEL_DIR):
        """
        Initialize fault classifier.
        
        Args:
            model_dir: Directory containing fault_classifier.joblib and label_encoder.joblib
        
        Raises:
            FileNotFoundError: If model files are missing
            RuntimeError: If model loading fails
        """
        self.model_dir = model_dir
        self.model = None
        self.label_encoder = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load trained model and label encoder from disk."""
        model_path = self.model_dir / "fault_classifier.joblib"
        le_path = self.model_dir / "label_encoder.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(
                f"Fault classifier model not found at {model_path}.\n"
                f"Run: python train_fault_classifier.py --dataset_roots data_day1 data_day2 data_day3"
            )
        
        if not le_path.exists():
            raise FileNotFoundError(
                f"Label encoder not found at {le_path}.\n"
                f"Run: python train_fault_classifier.py --dataset_roots data_day1 data_day2 data_day3"
            )
        
        try:
            self.model = joblib.load(model_path)
            self.label_encoder = joblib.load(le_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load fault classifier: {e}")
    
    def predict(
        self,
        X: np.ndarray,
        top_k: int = 3,
    ) -> Dict[str, object]:
        """
        Predict fault type from feature matrix.
        
        Args:
            X: Feature matrix (n_windows, n_features) or (n_features,)
            top_k: Return top K predictions with confidence scores
        
        Returns:
            Dict with:
                - predicted_fault: Most likely fault type (str)
                - confidence: Confidence score for top prediction (float)
                - top_predictions: List of (fault_name, confidence) tuples
                - all_probabilities: Dict of {fault_name: probability}
                - probabilities: Array of class probabilities (NEW!)
                - predicted_class_index: Index of predicted class (NEW!)
        
        Raises:
            ValueError: If X has wrong shape or contains invalid values
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        if X.shape[1] != 48:
            raise ValueError(
                f"Expected 48 features, got {X.shape[1]}. "
                f"Ensure features are extracted using extract_features_from_df()."
            )
        
        if not np.isfinite(X).all():
            raise ValueError("Feature matrix contains NaN or infinite values")
        
        # Get probability predictions for all classes
        probabilities = self.model.predict_proba(X)
        
        # Average probabilities across all windows in the file
        avg_probabilities = probabilities.mean(axis=0)
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        # Find predicted class index
        predicted_class_index = int(np.argmax(avg_probabilities))
        
        # Create fault -> probability mapping
        all_probs = {
            fault: float(prob)
            for fault, prob in zip(class_names, avg_probabilities)
        }
        
        # Get top K predictions
        top_indices = np.argsort(avg_probabilities)[-top_k:][::-1]
        top_predictions = [
            (class_names[idx], float(avg_probabilities[idx]))
            for idx in top_indices
        ]
        
        # Most likely fault
        predicted_fault = top_predictions[0][0]
        confidence = top_predictions[0][1]
        
        return {
            "predicted_fault": predicted_fault,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "all_probabilities": all_probs,
            "probabilities": avg_probabilities,  # NEW: Full probability array
            "predicted_class_index": predicted_class_index,  # NEW: Class index
            "n_windows": int(X.shape[0]),
        }
    
    def predict_from_features(
        self,
        X: np.ndarray,
        top_k: int = 3,
    ) -> Dict[str, object]:
        """
        Convenience method - same as predict().
        """
        return self.predict(X, top_k=top_k)


# Global instance for easy imports
_fault_classifier: FaultClassifier | None = None


def get_fault_classifier() -> FaultClassifier:
    """
    Get or create global fault classifier instance (singleton pattern).
    
    Returns:
        FaultClassifier instance
    """
    global _fault_classifier
    if _fault_classifier is None:
        _fault_classifier = FaultClassifier()
    return _fault_classifier


def predict_fault_type(
    X: np.ndarray,
    top_k: int = 3,
) -> Dict[str, object]:
    """
    Quick function to predict fault type from features.
    
    Args:
        X: Feature matrix (n_windows, n_features)
        top_k: Number of top predictions to return
    
    Returns:
        Dict with predicted_fault, confidence, top_predictions, 
        probabilities array, and predicted_class_index
    """
    classifier = get_fault_classifier()
    return classifier.predict(X, top_k=top_k)
