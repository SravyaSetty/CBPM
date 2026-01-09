from __future__ import annotations

"""
Test adaptive prediction on all fault files to measure improvement.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import PROJECT_ROOT, DATASET_THRESHOLDS
from data_loader import EnhancedDataLoader
from predict_adaptive import predict_adaptive
from predict_core import run_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_roots", nargs="+", required=True)
    args = parser.parse_args()
    
    all_results = []
    total_files = 0
    total_fn_standard = 0
    total_fn_adaptive = 0
    
    for dataset_root in args.dataset_roots:
        dataset_path = PROJECT_ROOT / dataset_root
        
        if not dataset_path.exists():
            print(f"⚠️  Dataset not found: {dataset_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing: {dataset_root}")
        print(f"Threshold: {DATASET_THRESHOLDS.get(dataset_root, -0.12)}")
        print(f"{'='*60}\n")
        
        # Load fault files
        fault_folders = [f for f in dataset_path.iterdir() 
                        if f.is_dir() and f.name.lower() != "normal" 
                        and "normal" not in f.name.lower()]
        
        for fault_folder in sorted(fault_folders):
            # Handle nested structure (some faults have subfolders)
            csv_files = list(fault_folder.rglob("*.csv"))
            
            for csv_path in csv_files:
                try:
                    df = pd.read_csv(csv_path)
                    
                    # Run standard prediction
                    standard_result = run_prediction(
                        df=df,
                        file_name=csv_path.name,
                        dataset_name=dataset_root,
                        include_fault_classification=False,  # Faster
                    )
                    
                    # Run adaptive prediction
                    adaptive_result = predict_adaptive(
                        df=df,
                        file_name=csv_path.name,
                        dataset_name=dataset_root,
                    )
                    
                    standard_decision = standard_result["decision"]
                    adaptive_decision = adaptive_result["decision"]
                    
                    total_files += 1
                    if standard_decision == "NORMAL":
                        total_fn_standard += 1
                    if adaptive_decision == "NORMAL":
                        total_fn_adaptive += 1
                    
                    # Log if adaptive fixed a false negative
                    if standard_decision == "NORMAL" and adaptive_decision == "FAULTY":
                        all_results.append({
                            "dataset": dataset_root,
                            "fault_type": fault_folder.name,
                            "file": csv_path.name,
                            "standard_decision": standard_decision,
                            "adaptive_decision": adaptive_decision,
                            "anomalous_fraction": adaptive_result["anomalous_fraction"],
                            "fault_confidence": adaptive_result["fault_prediction"]["confidence"],
                            "predicted_fault": adaptive_result["fault_prediction"]["predicted_fault"],
                            "override_reason": adaptive_result.get("override_reason", "N/A"),
                        })
                    
                except Exception as e:
                    print(f"❌ Error processing {csv_path}: {e}")
    
    # Summary
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}\n")
    
    print(f"Total fault files tested: {total_files}")
    print(f"\nStandard Prediction:")
    print(f"  False Negatives: {total_fn_standard}/{total_files} ({total_fn_standard/total_files*100:.1f}%)")
    print(f"  Detection Rate: {(total_files - total_fn_standard)/total_files*100:.1f}%")
    
    print(f"\nAdaptive Prediction:")
    print(f"  False Negatives: {total_fn_adaptive}/{total_files} ({total_fn_adaptive/total_files*100:.1f}%)")
    print(f"  Detection Rate: {(total_files - total_fn_adaptive)/total_files*100:.1f}%")
    
    improvement = total_fn_standard - total_fn_adaptive
    print(f"\n✅ Improvement: Fixed {improvement} false negatives ({improvement/total_fn_standard*100:.1f}% of original FNs)")
    
    # Save detailed report
    if all_results:
        df_results = pd.DataFrame(all_results)
        report_path = PROJECT_ROOT / "logs" / "adaptive_improvements.csv"
        df_results.to_csv(report_path, index=False)
        print(f"\n✓ Detailed report saved: {report_path}")


if __name__ == "__main__":
    main()
