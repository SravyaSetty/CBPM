from __future__ import annotations

"""
Offline validation script for the CBPM Isolation Forest anomaly detector.

Usage examples:
  python validate_model.py --dataset_root data_day1
  python validate_model.py --dataset_root data_day2
  python validate_model.py --dataset_root data_day3

For each run it:
- Loads all normal and fault CSVs under <dataset_root>.
- Runs run_prediction() per file.
- Computes:
  - False positive rate on normal files.
  - Recall on fault files (overall and per fault type).
  - Overall precision, recall, F1.
- Saves metrics to logs/validation_results_<dataset_root>.json.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from predict_core import run_prediction

LOGS_DIR = PROJECT_ROOT / "logs"


@dataclass(frozen=True)
class FileEvalResult:
    file_name: str
    dataset_name: str
    fault_type: str  # Added to track which fault type this file belongs to
    true_label: str
    predicted_label: str
    anomalous_fraction: float
    threshold: float


def evaluate_files(dataset_root: Path) -> Dict[str, object]:
    """
    Run evaluation on all normal and fault files for a given dataset root.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if dataset_root.name == "data_day2":
        normal_dirs = [
            dataset_root / "Normal",
            dataset_root / "Normal With Loader",
        ]
    else:
        normal_dirs = [dataset_root / "normal"]

    normal_files: List[Path] = []
    for nd in normal_dirs:
        if nd.exists():
            normal_files.extend(sorted(nd.rglob("*.csv")))

    fault_files_by_type: Dict[str, List[Path]] = {}
    for fault_dir in sorted(d for d in dataset_root.iterdir() if d.is_dir()):
        if fault_dir in normal_dirs:
            continue
        files = sorted(fault_dir.rglob("*.csv"))
        if files:
            fault_files_by_type[fault_dir.name] = files

    if not normal_files:
        raise FileNotFoundError(f"No normal CSV files found under: {normal_dirs}")
    if not fault_files_by_type:
        raise FileNotFoundError(f"No fault CSV files found under: {dataset_root}")

    all_results: List[FileEvalResult] = []
    dataset_name = dataset_root.name

    # Evaluate normal files
    print(f"Evaluating {len(normal_files)} normal files...")
    for path in normal_files:
        try:
            df = pd.read_csv(path)
            result = run_prediction(df=df, file_name=path.name, dataset_name=dataset_name)
            all_results.append(
                FileEvalResult(
                    file_name=path.name,
                    dataset_name=dataset_name,
                    fault_type="normal",
                    true_label="NORMAL",
                    predicted_label=result["decision"],
                    anomalous_fraction=float(result["anomalous_fraction"]),
                    threshold=float(result["threshold"]),
                )
            )
        except Exception as e:
            print(f"  Warning: Failed to process {path.name}: {e}")
            continue

    # Evaluate fault files per fault type
    total_fault_files = sum(len(files) for files in fault_files_by_type.values())
    print(f"Evaluating {total_fault_files} fault files across {len(fault_files_by_type)} fault types...")
    
    skipped_files: List[str] = []
    for fault_name, files in fault_files_by_type.items():
        for path in files:
            try:
                df = pd.read_csv(path)
                result = run_prediction(df=df, file_name=path.name, dataset_name=dataset_name)
                all_results.append(
                    FileEvalResult(
                        file_name=path.name,
                        dataset_name=dataset_name,
                        fault_type=fault_name,  # Track the fault type
                        true_label="FAULTY",
                        predicted_label=result["decision"],
                        anomalous_fraction=float(result["anomalous_fraction"]),
                        threshold=float(result["threshold"]),
                    )
                )
            except Exception as e:
                skipped_files.append(f"{fault_name}/{path.name}: {str(e)[:80]}")
                continue

    if skipped_files:
        print(f"\nWarning: Skipped {len(skipped_files)} files due to errors:")
        for skip in skipped_files[:5]:
            print(f"  {skip}")
        if len(skipped_files) > 5:
            print(f"  ... and {len(skipped_files) - 5} more")

    # Compute overall metrics
    y_true = np.array([r.true_label for r in all_results])
    y_pred = np.array([r.predicted_label for r in all_results])

    tp = int(((y_true == "FAULTY") & (y_pred == "FAULTY")).sum())
    tn = int(((y_true == "NORMAL") & (y_pred == "NORMAL")).sum())
    fp = int(((y_true == "NORMAL") & (y_pred == "FAULTY")).sum())
    fn = int(((y_true == "FAULTY") & (y_pred == "NORMAL")).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fp_rate_normals = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Compute per-fault recall using fault_type field
    per_fault_recall: Dict[str, Dict[str, float]] = {}
    for fault_name in fault_files_by_type.keys():
        # Get all results for this specific fault type
        fault_results = [r for r in all_results if r.fault_type == fault_name]
        if fault_results:
            tp_f = sum(1 for r in fault_results if r.predicted_label == "FAULTY")
            fn_f = sum(1 for r in fault_results if r.predicted_label == "NORMAL")
            total_f = len(fault_results)
            recall_f = float(tp_f / (tp_f + fn_f)) if (tp_f + fn_f) > 0 else 0.0
            
            per_fault_recall[fault_name] = {
                "recall": recall_f,
                "n_files": total_f,
                "tp": tp_f,
                "fn": fn_f,
            }

    # Create simplified per-fault recall for JSON output (just recall values)
    per_fault_recall_simple = {k: v["recall"] for k, v in per_fault_recall.items()}

    metrics: Dict[str, object] = {
        "dataset_root": str(dataset_root),
        "overall": {
            "n_files": len(all_results),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate_on_normals": fp_rate_normals,
        },
        "per_fault_recall": per_fault_recall_simple,
        "per_fault_details": per_fault_recall,  # Detailed breakdown
    }

    out_path = LOGS_DIR / f"validation_results_{dataset_root.name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline validation for CBPM anomaly detector.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Relative path under project root (e.g. data_day1, data_day2, data_day3).",
    )
    args = parser.parse_args()

    dataset_root = PROJECT_ROOT / args.dataset_root
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    print(f"\n{'='*60}")
    print(f"CBPM Anomaly Detection Validation")
    print(f"Dataset: {dataset_root.name}")
    print(f"{'='*60}\n")

    metrics = evaluate_files(dataset_root)

    print("\n" + "="*60)
    print("=== Overall Validation Metrics ===")
    print("="*60)
    overall = metrics["overall"]
    print(f"Total files:     {overall['n_files']}")
    print(f"True Positives:  {overall['tp']}")
    print(f"True Negatives:  {overall['tn']}")
    print(f"False Positives: {overall['fp']}")
    print(f"False Negatives: {overall['fn']}")
    print(f"\nPrecision:       {overall['precision']:.3f}")
    print(f"Recall:          {overall['recall']:.3f}")
    print(f"F1 Score:        {overall['f1']:.3f}")
    print(f"FPR on Normals:  {overall['false_positive_rate_on_normals']:.3f}")
    
    print("\n" + "="*60)
    print("=== Per-Fault Type Recall ===")
    print("="*60)
    per_fault_details = metrics.get("per_fault_details", {})
    if per_fault_details:
        # Sort by recall ascending to highlight low-performing faults
        sorted_faults = sorted(per_fault_details.items(), key=lambda x: x[1]["recall"])
        
        for fault_name, details in sorted_faults:
            recall_val = details["recall"]
            n_files = details["n_files"]
            tp_f = details["tp"]
            fn_f = details["fn"]
            
            # Status indicator
            if recall_val < 0.6:
                status = "❌"
                severity = "CRITICAL"
            elif recall_val < 0.7:
                status = "⚠️ "
                severity = "WARNING"
            else:
                status = "✓ "
                severity = "OK"
            
            print(f"{status} {fault_name}")
            print(f"    Recall: {recall_val:.3f} | Files: {n_files} | Detected: {tp_f}/{n_files} | {severity}")
    else:
        print("  No per-fault data available")
    
    print("\n" + "="*60)
    print(f"✓ Results saved to: logs/validation_results_{dataset_root.name}.json")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
