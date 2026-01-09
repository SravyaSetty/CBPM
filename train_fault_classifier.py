from __future__ import annotations

"""
Train a multiclass fault classifier for CBPM bearing vibration data.

This classifier predicts the specific fault type for files already flagged as FAULTY
by the anomaly detector.

Usage:
  python train_fault_classifier.py --dataset_roots data_day1 data_day2 data_day3
  python train_fault_classifier.py --dataset_roots data_day1 --save_path models/fault_classifier_v1
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import PROJECT_ROOT, RANDOM_STATE
from data_loader import EnhancedDataLoader
from features import extract_features_from_df

MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_SAVE_DIR = MODELS_DIR / "fault_classifier_v1"


def load_fault_data(dataset_roots: List[Path]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load fault files from multiple datasets and extract features.
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Labels (n_samples,)
        fault_names: List of fault type names
    """
    X_all = []
    y_all = []
    fault_names_all = []
    
    print("Loading fault data from datasets...")
    
    for dataset_root in dataset_roots:
        print(f"\nProcessing {dataset_root.name}...")
        
        loader = EnhancedDataLoader(data_root=dataset_root)
        faults = loader.load_faults()
        
        for fault_name, df_fault in faults.items():
            print(f"  {fault_name}: ", end="")
            
            # Extract features for this fault type
            X_fault, _ = extract_features_from_df(df_fault)
            
            if X_fault.size == 0:
                print("No features extracted, skipping")
                continue
            
            # Create labels for each window
            y_fault = np.array([fault_name] * len(X_fault))
            
            X_all.append(X_fault)
            y_all.append(y_fault)
            fault_names_all.append(fault_name)
            
            print(f"{len(X_fault)} windows")
    
    if not X_all:
        raise ValueError("No fault data loaded from any dataset")
    
    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    
    print(f"\n✓ Total samples: {len(X)}")
    print(f"✓ Total features: {X.shape[1]}")
    print(f"✓ Unique fault types: {len(set(y))}")
    
    return X, y, list(set(fault_names_all))


def train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    n_estimators: int = 200,
) -> Tuple[RandomForestClassifier, LabelEncoder, Dict]:
    """
    Train Random Forest fault classifier with train/test split.
    
    Returns:
        model: Trained classifier
        label_encoder: Fitted label encoder
        metrics: Dict with accuracy, classification report, confusion matrix
    """
    print(f"\nSplitting data: {100-test_size*100:.0f}% train, {test_size*100:.0f}% test...")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=RANDOM_STATE, stratify=y_encoded
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train Random Forest
    print(f"\nTraining Random Forest ({n_estimators} trees)...")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy: {accuracy:.3f}")
    
    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=le.classes_,
        zero_division=0,
    )
    print("\nClassification Report:")
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Feature importance
    feature_importance = model.feature_importances_
    top_10_features = np.argsort(feature_importance)[-10:][::-1]
    
    print("\nTop 10 Most Important Features:")
    for idx in top_10_features:
        print(f"  Feature {idx}: {feature_importance[idx]:.4f}")
    
    metrics = {
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_classes": int(len(le.classes_)),
        "class_names": le.classes_.tolist(),
        "feature_importance": feature_importance.tolist(),
    }
    
    return model, le, metrics


def save_model(
    model: RandomForestClassifier,
    label_encoder: LabelEncoder,
    metrics: Dict,
    save_dir: Path,
) -> None:
    """Save trained model, label encoder, and metrics."""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = save_dir / "fault_classifier.joblib"
    joblib.dump(model, model_path)
    print(f"\n✓ Model saved to: {model_path}")
    
    # Save label encoder
    le_path = save_dir / "label_encoder.joblib"
    joblib.dump(label_encoder, le_path)
    print(f"✓ Label encoder saved to: {le_path}")
    
    # Save metrics
    metrics_path = save_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Metrics saved to: {metrics_path}")
    
    # Save feature names for reference
    feature_names_path = save_dir / "feature_info.txt"
    with feature_names_path.open("w", encoding="utf-8") as f:
        f.write(f"Total features: {len(metrics['feature_importance'])}\n")
        f.write("Feature importance ranking:\n")
        for idx, importance in enumerate(metrics['feature_importance']):
            f.write(f"  Feature {idx}: {importance:.6f}\n")
    print(f"✓ Feature info saved to: {feature_names_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CBPM fault classifier")
    parser.add_argument(
        "--dataset_roots",
        nargs="+",
        type=str,
        required=True,
        help="Dataset root folders (e.g., data_day1 data_day2 data_day3)",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=str(DEFAULT_SAVE_DIR),
        help="Path to save trained model",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data for testing (default: 0.2)",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=200,
        help="Number of trees in Random Forest (default: 200)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("CBPM Fault Classifier Training")
    print("="*60)
    
    # Convert dataset roots to Path objects
    dataset_roots = [PROJECT_ROOT / ds for ds in args.dataset_roots]
    
    # Validate dataset roots exist
    for root in dataset_roots:
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {root}")
    
    # Load data
    X, y, fault_names = load_fault_data(dataset_roots)
    
    # Train classifier
    model, label_encoder, metrics = train_classifier(
        X, y, test_size=args.test_size, n_estimators=args.n_estimators
    )
    
    # Save model
    save_dir = Path(args.save_path)
    save_model(model, label_encoder, metrics, save_dir)
    
    print("\n" + "="*60)
    print("✓ Fault classifier training complete!")
    print("="*60)
    print(f"\nModel location: {save_dir}")
    print(f"Classes: {len(label_encoder.classes_)}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print("\nNext steps:")
    print("1. Review classification report and confusion matrix")
    print("2. Integrate into prediction pipeline")
    print("3. Test in Streamlit UI")


if __name__ == "__main__":
    main()
