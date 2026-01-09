from __future__ import annotations

"""
Offline validation script using adaptive prediction mode.
"""

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from config import PROJECT_ROOT, DATASET_THRESHOLDS, ANOMALY_FRACTION_LIMIT
from predict_adaptive import predict_adaptive
from predict_core import run_prediction


LOGS_DIR = PROJECT_ROOT / "logs"


def evaluate_files_adaptive(dataset_root: Path) -> Dict[str, object]:
    """
    Run evaluation comparing standard vs adaptive prediction.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    if dataset_root.name in DATASET_THRESHOLDS:
        threshold = DATASET_THRESHOLDS[dataset_root.name]
    else:
        threshold = -0.12
    
    # Collect normal files
    normal_folders = []
    for folder in dataset_root.iterdir():
        if folder.is_dir() and "normal" in folder.name.lower():
            normal_folders.append(folder)
    
    normal_files = []
    for folder in normal_folders:
        normal_files.extend(list(folder.rglob("*.csv")))
    
    # Collect fault files
    fault_folders = [
        f for f in dataset_root.iterdir()
        if f.is_dir() and "normal" not in f.name.lower()
    ]
    
    fault_files = []
    fault_labels = {}
    for folder in fault_folders:
        files = list(folder.rglob("*.csv"))
        for f in files:
            fault_files.append(f)
            fault_labels[f] = folder.name
    
    # Standard prediction metrics
    tp_std, tn_std, fp_std, fn_std = 0, 0, 0, 0
    
    # Adaptive prediction metrics
    tp_adp, tn_adp, fp_adp, fn_adp = 0, 0, 0, 0
    
    # Per-fault recall
    per_fault_recall_std = {}
    per_fault_recall_adp = {}
    per_fault_counts = {}
    
    # Process normal files
    print("Processing normal files...")
    for csv_path in normal_files:
        try:
            df = pd.read_csv(csv_path)
            
            # Standard
            std_result = run_prediction(
                df=df,
                file_name=csv_path.name,
                dataset_name=dataset_root.name,
                threshold=threshold,
                include_fault_classification=False,
            )
            
            # Adaptive
            adp_result = predict_adaptive(
                df=df,
                file_name=csv_path.name,
                dataset_name=dataset_root.name,
                threshold=threshold,
            )
            
            # Standard
            if std_result["decision"] == "NORMAL":
                tn_std += 1
            else:
                fp_std += 1
            
            # Adaptive
            if adp_result["decision"] == "NORMAL":
                tn_adp += 1
            else:
                fp_adp += 1
                
        except Exception as e:
            print(f"  Error processing {csv_path.name}: {e}")
    
    # Process fault files
    print("Processing fault files...")
    for csv_path in fault_files:
        fault_type = fault_labels[csv_path]
        
        if fault_type not in per_fault_counts:
            per_fault_counts[fault_type] = 0
            per_fault_recall_std[fault_type] = 0
            per_fault_recall_adp[fault_type] = 0
        
        per_fault_counts[fault_type] += 1
        
        try:
            df = pd.read_csv(csv_path)
            
            # Standard
            std_result = run_prediction(
                df=df,
                file_name=csv_path.name,
                dataset_name=dataset_root.name,
                threshold=threshold,
                include_fault_classification=False,
            )
            
            # Adaptive
            adp_result = predict_adaptive(
                df=df,
                file_name=csv_path.name,
                dataset_name=dataset_root.name,
                threshold=threshold,
            )
            
            # Standard
            if std_result["decision"] == "FAULTY":
                tp_std += 1
                per_fault_recall_std[fault_type] += 1
            else:
                fn_std += 1
            
            # Adaptive
            if adp_result["decision"] == "FAULTY":
                tp_adp += 1
                per_fault_recall_adp[fault_type] += 1
            else:
                fn_adp += 1
                
        except Exception as e:
            print(f"  Error processing {csv_path.name}: {e}")
    
    # Compute metrics
    def compute_metrics(tp, tn, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate_on_normals": fpr,
        }
    
    std_metrics = compute_metrics(tp_std, tn_std, fp_std, fn_std)
    adp_metrics = compute_metrics(tp_adp, tn_adp, fp_adp, fn_adp)
    
    # Per-fault recall computation
    for fault_type in per_fault_counts:
        count = per_fault_counts[fault_type]
        per_fault_recall_std[fault_type] = per_fault_recall_std[fault_type] / count if count > 0 else 0.0
        per_fault_recall_adp[fault_type] = per_fault_recall_adp[fault_type] / count if count > 0 else 0.0
    
    metrics = {
        "dataset": dataset_root.name,
        "threshold": threshold,
        "n_files": len(normal_files) + len(fault_files),
        "n_normal": len(normal_files),
        "n_fault": len(fault_files),
        "standard_prediction": {
            "tp": tp_std,
            "tn": tn_std,
            "fp": fp_std,
            "fn": fn_std,
            **std_metrics,
        },
        "adaptive_prediction": {
            "tp": tp_adp,
            "tn": tn_adp,
            "fp": fp_adp,
            "fn": fn_adp,
            **adp_metrics,
        },
        "per_fault_recall_standard": per_fault_recall_std,
        "per_fault_recall_adaptive": per_fault_recall_adp,
    }
    
    out_path = LOGS_DIR / f"validation_adaptive_{dataset_root.name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    args = parser.parse_args()
    
    dataset_root = PROJECT_ROOT / args.dataset_root
    
    if not dataset_root.exists():
        print(f"Error: Dataset not found: {dataset_root}")
        return
    
    print(f"\n{'='*60}")
    print("CBPM Adaptive Prediction Validation")
    print(f"Dataset: {args.dataset_root}")
    print(f"{'='*60}\n")
    
    metrics = evaluate_files_adaptive(dataset_root)
    
    # Display results
    print(f"\n{'='*60}")
    print("STANDARD PREDICTION")
    print(f"{'='*60}")
    std = metrics["standard_prediction"]
    print(f"  Precision: {std['precision']:.3f}")
    print(f"  Recall: {std['recall']:.3f}")
    print(f"  F1: {std['f1']:.3f}")
    print(f"  FPR: {std['false_positive_rate_on_normals']:.3f}")
    print(f"  TP: {std['tp']} | TN: {std['tn']} | FP: {std['fp']} | FN: {std['fn']}")
    
    print(f"\n{'='*60}")
    print("ADAPTIVE PREDICTION")
    print(f"{'='*60}")
    adp = metrics["adaptive_prediction"]
    print(f"  Precision: {adp['precision']:.3f}")
    print(f"  Recall: {adp['recall']:.3f}")
    print(f"  F1: {adp['f1']:.3f}")
    print(f"  FPR: {adp['false_positive_rate_on_normals']:.3f}")
    print(f"  TP: {adp['tp']} | TN: {adp['tn']} | FP: {adp['fp']} | FN: {adp['fn']}")
    
    improvement_recall = adp['recall'] - std['recall']
    improvement_fn = std['fn'] - adp['fn']
    
    print(f"\n{'='*60}")
    print("IMPROVEMENT")
    print(f"{'='*60}")
    print(f"  Recall: +{improvement_recall:.1%}")
    print(f"  False Negatives Fixed: {improvement_fn}")
    
    print(f"\n✓ Results saved to: logs/validation_adaptive_{dataset_root.name}.json")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
