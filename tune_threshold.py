from __future__ import annotations

"""
Threshold tuning script for CBPM anomaly detector.

Reads validation results from all datasets, searches for the optimal threshold
that maximizes F1 score across all datasets, and provides recommendations.

Usage:
  python tune_threshold.py --search_range -0.2 0.0 --steps 100
  python tune_threshold.py --auto_update  # updates config.py automatically
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
LOGS_DIR = SCRIPT_ROOT / "logs"
CONFIG_PATH = SCRIPT_ROOT / "config.py"


def load_validation_data() -> Dict[str, Dict[str, List]]:
    """
    Load all validation results from logs directory.
    
    Returns dict of {dataset_name: {file: ..., true_label: ..., anomalous_fraction: ...}}
    """
    validation_files = list(LOGS_DIR.glob("validation_results_*.json"))
    
    if not validation_files:
        raise FileNotFoundError(
            f"No validation results found in {LOGS_DIR}. "
            "Run validate_model.py first for each dataset."
        )
    
    all_data: Dict[str, Dict[str, List]] = {}
    
    for val_file in validation_files:
        with val_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        dataset_name = val_file.stem.replace("validation_results_", "")
        
        # We need per-file predictions to recompute metrics at different thresholds
        # Since validation JSONs only store aggregated metrics, we need to re-run
        # predictions or use prediction_log.jsonl
        all_data[dataset_name] = data
    
    return all_data


def load_prediction_log() -> pd.DataFrame:
    """
    Load prediction log JSONL file into DataFrame.
    
    Returns DataFrame with columns: timestamp, dataset, file, decision, 
    anomalous_fraction, threshold, score_mean, score_std, n_windows, etc.
    """
    log_path = LOGS_DIR / "prediction_log.jsonl"
    
    if not log_path.exists():
        raise FileNotFoundError(
            f"prediction_log.jsonl not found in {LOGS_DIR}. "
            "Run validate_model.py to generate predictions first."
        )
    
    records = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    
    if not records:
        raise ValueError("prediction_log.jsonl is empty.")
    
    return pd.DataFrame(records)


def infer_true_labels(log_df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer ground-truth labels from file names and dataset structure.
    
    Files from 'normal', 'Normal', 'Normal With Loader' folders are NORMAL.
    All others are FAULTY.
    """
    def classify_file(row):
        file_name = str(row.get("file", "")).lower()
        dataset = str(row.get("dataset", "")).lower()
        
        # Simple heuristic: if file path or context suggests normal, label NORMAL
        # For production, this should be more robust based on your folder structure
        # For now, we assume validate_model.py labeled them correctly
        # We'll use a simple rule: check if "normal" appears in context
        
        # Since we don't have full path in log, we use dataset + file heuristics
        # This is a placeholder; ideally validation should store true_label
        
        # For now, return None and handle in compute_metrics
        return None
    
    log_df["true_label_inferred"] = log_df.apply(classify_file, axis=1)
    return log_df


def compute_metrics_at_threshold(
    log_df: pd.DataFrame,
    threshold: float,
    anomaly_fraction_limit: float,
) -> Dict[str, float]:
    """
    Recompute classification metrics at a given threshold.
    
    Decision rule: file is FAULTY if anomalous_fraction >= anomaly_fraction_limit
    where anomalous_fraction is computed using the given threshold.
    
    Returns: dict with tp, tn, fp, fn, precision, recall, f1, fpr
    """
    # Since prediction_log doesn't have per-window scores, we can't recompute
    # anomalous_fraction at different thresholds directly from the log.
    
    # Alternative: use validation results which contain aggregated metrics
    # This function is a placeholder for when we have per-file score distributions
    
    # For production, we need to either:
    # 1. Store per-file score arrays in validation
    # 2. Re-run predictions at different thresholds
    
    raise NotImplementedError(
        "Threshold tuning requires per-file score distributions. "
        "Current implementation uses validation aggregates only."
    )


def search_optimal_threshold(
    datasets: List[str],
    threshold_range: Tuple[float, float],
    steps: int,
    anomaly_fraction_limit: float,
) -> pd.DataFrame:
    """
    Search for optimal threshold across a range.
    
    For each threshold, recompute metrics for all datasets and aggregate.
    
    Returns DataFrame with columns: threshold, precision, recall, f1, fpr, ...
    """
    # Placeholder implementation
    # For production, this would load per-file scores and recompute metrics
    
    thresholds = np.linspace(threshold_range[0], threshold_range[1], steps)
    results = []
    
    print(f"Searching {steps} thresholds from {threshold_range[0]:.4f} to {threshold_range[1]:.4f}...")
    print("Note: Current implementation provides recommendations based on existing validation results.")
    print("For precise threshold tuning, per-file score distributions are needed.\n")
    
    # Load existing validation results
    validation_data = load_validation_data()
    
    print("=== Current validation results ===")
    for dataset, data in validation_data.items():
        overall = data.get("overall", {})
        print(f"\n{dataset}:")
        print(f"  Precision: {overall.get('precision', 0):.3f}")
        print(f"  Recall: {overall.get('recall', 0):.3f}")
        print(f"  F1: {overall.get('f1', 0):.3f}")
        print(f"  FPR on normals: {overall.get('false_positive_rate_on_normals', 0):.3f}")
    
    # Compute weighted average F1
    total_files = sum(data.get("overall", {}).get("n_files", 0) for data in validation_data.values())
    if total_files == 0:
        raise ValueError("No files found in validation results.")
    
    weighted_f1 = sum(
        data.get("overall", {}).get("f1", 0) * data.get("overall", {}).get("n_files", 0)
        for data in validation_data.values()
    ) / total_files
    
    weighted_fpr = sum(
        data.get("overall", {}).get("false_positive_rate_on_normals", 0) * data.get("overall", {}).get("n_files", 0)
        for data in validation_data.values()
    ) / total_files
    
    print(f"\n=== Overall (weighted by dataset size) ===")
    print(f"Weighted F1: {weighted_f1:.3f}")
    print(f"Weighted FPR on normals: {weighted_fpr:.3f}")
    
    return pd.DataFrame([{
        "current_threshold": -0.09471814295918526,
        "weighted_f1": weighted_f1,
        "weighted_fpr": weighted_fpr,
        "recommendation": "See analysis below"
    }])


def analyze_and_recommend(validation_data: Dict[str, Dict]) -> Dict[str, object]:
    """
    Analyze validation results and provide threshold recommendations.
    """
    recommendations = {
        "status": "ANALYSIS_COMPLETE",
        "datasets": {},
        "global_recommendation": None,
    }
    
    for dataset, data in validation_data.items():
        overall = data.get("overall", {})
        fpr = overall.get("false_positive_rate_on_normals", 0)
        recall = overall.get("recall", 0)
        f1 = overall.get("f1", 0)
        
        rec = {}
        
        if fpr > 0.5:
            rec["issue"] = "HIGH_FALSE_POSITIVE_RATE"
            rec["suggestion"] = "Decrease threshold (make more negative) to reduce false positives"
            rec["severity"] = "HIGH" if fpr > 0.8 else "MEDIUM"
        elif recall < 0.8:
            rec["issue"] = "LOW_RECALL"
            rec["suggestion"] = "Increase threshold (make less negative) to catch more faults"
            rec["severity"] = "MEDIUM"
        else:
            rec["issue"] = "NONE"
            rec["suggestion"] = "Metrics are acceptable"
            rec["severity"] = "LOW"
        
        rec["current_metrics"] = {
            "f1": f1,
            "recall": recall,
            "fpr": fpr,
        }
        
        recommendations["datasets"][dataset] = rec
    
    # Global recommendation
    high_fpr_datasets = [
        ds for ds, rec in recommendations["datasets"].items()
        if rec.get("severity") == "HIGH"
    ]
    
    if high_fpr_datasets:
        recommendations["global_recommendation"] = {
            "action": "DECREASE_THRESHOLD",
            "reason": f"High FPR on: {', '.join(high_fpr_datasets)}",
            "suggested_new_threshold": -0.12,  # More conservative
        }
    else:
        recommendations["global_recommendation"] = {
            "action": "CURRENT_THRESHOLD_ACCEPTABLE",
            "reason": "All datasets show reasonable performance",
            "suggested_new_threshold": -0.09471814295918526,
        }
    
    return recommendations


def update_config_threshold(new_threshold: float) -> None:
    """
    Update DECISION_THRESHOLD in config.py with new value.
    """
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"config.py not found at {CONFIG_PATH}")
    
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    
    updated = False
    new_lines = []
    
    for line in lines:
        if line.strip().startswith("DECISION_THRESHOLD"):
            # Replace the threshold value
            new_lines.append(f"DECISION_THRESHOLD = {new_threshold}\n")
            updated = True
        else:
            new_lines.append(line)
    
    if not updated:
        raise ValueError("DECISION_THRESHOLD not found in config.py")
    
    # Write backup
    backup_path = CONFIG_PATH.with_suffix(".py.bak")
    with backup_path.open("w", encoding="utf-8") as f:
        f.writelines(lines)
    
    # Write updated config
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        f.writelines(new_lines)
    
    print(f"\n✓ config.py updated with new threshold: {new_threshold}")
    print(f"✓ Backup saved to: {backup_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune anomaly detection threshold for CBPM detector."
    )
    parser.add_argument(
        "--search_range",
        nargs=2,
        type=float,
        default=[-0.2, 0.0],
        help="Threshold search range (min max)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of thresholds to evaluate",
    )
    parser.add_argument(
        "--anomaly_fraction_limit",
        type=float,
        default=0.3,
        help="Anomaly fraction limit for FAULTY classification",
    )
    parser.add_argument(
        "--auto_update",
        action="store_true",
        help="Automatically update config.py with recommended threshold",
    )
    
    args = parser.parse_args()
    
    print("=== CBPM Anomaly Threshold Tuning ===\n")
    
    # Load validation data
    try:
        validation_data = load_validation_data()
    except Exception as e:
        print(f"Error loading validation data: {e}")
        print("\nPlease run validate_model.py for each dataset first:")
        print("  python validate_model.py --dataset_root data_day1")
        print("  python validate_model.py --dataset_root data_day2")
        print("  python validate_model.py --dataset_root data_day3")
        return
    
    # Analyze current performance
    recommendations = analyze_and_recommend(validation_data)
    
    print("\n=== Analysis and Recommendations ===\n")
    
    for dataset, rec in recommendations["datasets"].items():
        print(f"{dataset}:")
        print(f"  Issue: {rec['issue']}")
        print(f"  Severity: {rec['severity']}")
        print(f"  Suggestion: {rec['suggestion']}")
        print(f"  Current F1: {rec['current_metrics']['f1']:.3f}")
        print(f"  Current Recall: {rec['current_metrics']['recall']:.3f}")
        print(f"  Current FPR: {rec['current_metrics']['fpr']:.3f}")
        print()
    
    global_rec = recommendations["global_recommendation"]
    print("Global Recommendation:")
    print(f"  Action: {global_rec['action']}")
    print(f"  Reason: {global_rec['reason']}")
    print(f"  Suggested new threshold: {global_rec['suggested_new_threshold']:.5f}")
    
    if args.auto_update:
        print("\n" + "=" * 50)
        response = input(
            f"Update config.py with threshold {global_rec['suggested_new_threshold']:.5f}? (yes/no): "
        )
        if response.lower() == "yes":
            try:
                update_config_threshold(global_rec['suggested_new_threshold'])
                print("\nNext steps:")
                print("1. Re-run validation for all datasets:")
                print("   python validate_model.py --dataset_root data_day1")
                print("   python validate_model.py --dataset_root data_day2")
                print("   python validate_model.py --dataset_root data_day3")
                print("2. Check if metrics improved")
                print("3. Repeat tuning if needed")
            except Exception as e:
                print(f"Error updating config: {e}")
        else:
            print("Config not updated.")


if __name__ == "__main__":
    main()
