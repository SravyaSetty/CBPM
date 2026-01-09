from __future__ import annotations

"""
Offline validation for CBPM fault classifier.

Tests the fault classifier on all fault files and computes per-fault-type accuracy.

Usage:
  python validate_fault_classifier.py --dataset_roots data_day1 data_day2 data_day3
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import PROJECT_ROOT
from data_loader import EnhancedDataLoader
from features import extract_features_from_df
from fault_classifier_core import get_fault_classifier

LOGS_DIR = PROJECT_ROOT / "logs"


def validate_fault_classifier(dataset_roots: List[Path]) -> Dict[str, object]:
    """
    Validate fault classifier on all fault files across datasets.
    
    Returns:
        Dict with overall accuracy, per-fault accuracy, confusion matrix
    """
    classifier = get_fault_classifier()
    
    X_all = []
    y_true_all = []
    file_names = []
    
    print("Loading fault data for validation...")
    
    for dataset_root in dataset_roots:
        print(f"\nProcessing {dataset_root.name}...")
        
        loader = EnhancedDataLoader(data_root=dataset_root)
        faults = loader.load_faults()
        
        for fault_name, df_fault in faults.items():
            # Get list of individual files in this fault folder
            fault_dir = None
            for d in dataset_root.iterdir():
                if d.is_dir() and d.name == fault_name:
                    fault_dir = d
                    break
            
            if not fault_dir:
                continue
            
            csv_files = sorted(fault_dir.rglob("*.csv"))
            
            for csv_file in csv_files:
                try:
                    df_single = pd.read_csv(csv_file)
                    X_single, _ = extract_features_from_df(df_single)
                    
                    if X_single.size == 0:
                        continue
                    
                    X_all.append(X_single)
                    y_true_all.append(fault_name)
                    file_names.append(f"{dataset_root.name}/{fault_name}/{csv_file.name}")
                
                except Exception as e:
                    print(f"  Warning: Failed to process {csv_file.name}: {e}")
                    continue
    
    if not X_all:
        raise ValueError("No fault files loaded for validation")
    
    print(f"\n✓ Total files: {len(X_all)}")
    print(f"✓ Unique fault types: {len(set(y_true_all))}")
    
    # Predict for each file
    print("\nRunning predictions...")
    y_pred_all = []
    confidences = []
    
    for i, X in enumerate(X_all):
        result = classifier.predict(X, top_k=1)
        y_pred_all.append(result["predicted_fault"])
        confidences.append(result["confidence"])
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(X_all)} files...")
    
    # Compute metrics
    accuracy = accuracy_score(y_true_all, y_pred_all)
    
    print("\n" + "="*60)
    print(f"Overall File-Level Accuracy: {accuracy:.3f}")
    print("="*60)
    
    # Per-fault accuracy
    unique_faults = sorted(set(y_true_all))
    per_fault_accuracy = {}
    
    print("\n=== Per-Fault Accuracy ===")
    for fault in unique_faults:
        indices = [i for i, f in enumerate(y_true_all) if f == fault]
        y_true_fault = [y_true_all[i] for i in indices]
        y_pred_fault = [y_pred_all[i] for i in indices]
        
        acc = accuracy_score(y_true_fault, y_pred_fault)
        per_fault_accuracy[fault] = float(acc)
        
        status = "✓" if acc >= 0.9 else "⚠️" if acc >= 0.7 else "❌"
        print(f"{status} {fault}: {acc:.3f} ({len(y_true_fault)} files)")
    
    # Classification report
    print("\n=== Classification Report ===")
    report = classification_report(y_true_all, y_pred_all, zero_division=0)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_true_all, y_pred_all, labels=unique_faults)
    
    # Average confidence
    avg_confidence = float(np.mean(confidences))
    print(f"\nAverage Confidence: {avg_confidence:.3f}")
    
    # Find misclassifications
    misclassified = [
        (file_names[i], y_true_all[i], y_pred_all[i], confidences[i])
        for i in range(len(y_true_all))
        if y_true_all[i] != y_pred_all[i]
    ]
    
    if misclassified:
        print(f"\n=== Misclassifications ({len(misclassified)} files) ===")
        for file, true_label, pred_label, conf in misclassified[:10]:
            print(f"  {file}")
            print(f"    True: {true_label}")
            print(f"    Predicted: {pred_label} (confidence: {conf:.3f})")
        if len(misclassified) > 10:
            print(f"  ... and {len(misclassified) - 10} more")
    
    # Save results
    results = {
        "overall_accuracy": float(accuracy),
        "average_confidence": avg_confidence,
        "n_files": len(X_all),
        "n_fault_types": len(unique_faults),
        "per_fault_accuracy": per_fault_accuracy,
        "n_misclassified": len(misclassified),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "fault_types": unique_faults,
    }
    
    out_path = LOGS_DIR / "fault_classifier_validation.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {out_path}")
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CBPM fault classifier")
    parser.add_argument(
        "--dataset_roots",
        nargs="+",
        type=str,
        required=True,
        help="Dataset root folders (e.g., data_day1 data_day2 data_day3)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("CBPM Fault Classifier Validation")
    print("="*60)
    
    dataset_roots = [PROJECT_ROOT / ds for ds in args.dataset_roots]
    
    for root in dataset_roots:
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {root}")
    
    validate_fault_classifier(dataset_roots)
    
    print("\n" + "="*60)
    print("✓ Validation complete!")
    print("="*60)


if __name__ == "__main__":
    main()
