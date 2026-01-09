from __future__ import annotations

"""
Diagnose false negatives: faulty files incorrectly classified as NORMAL.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from config import PROJECT_ROOT, DATASET_THRESHOLDS, ANOMALY_FRACTION_LIMIT
from data_loader import EnhancedDataLoader
from predict_core import run_prediction

def diagnose_dataset(dataset_root: Path, dataset_name: str) -> Dict:
    """
    Test all fault files and identify false negatives.
    """
    loader = EnhancedDataLoader(data_root=dataset_root)
    faults = loader.load_faults()
    
    false_negatives = []
    results = []
    
    print(f"\n{'='*60}")
    print(f"Testing: {dataset_name}")
    print(f"Threshold: {DATASET_THRESHOLDS.get(dataset_name, -0.12)}")
    print(f"Anomaly Fraction Limit: {ANOMALY_FRACTION_LIMIT}")
    print(f"{'='*60}\n")
    
    for fault_name, df_fault in faults.items():
        # Find individual CSV files
        fault_dir = None
        for d in dataset_root.iterdir():
            if d.is_dir() and d.name == fault_name:
                fault_dir = d
                break
        
        if not fault_dir:
            continue
        
        csv_files = sorted(fault_dir.rglob("*.csv"))
        
        print(f"\nTesting: {fault_name} ({len(csv_files)} files)")
        
        for csv_file in tqdm(csv_files, desc=f"  {fault_name}"):
            try:
                df_single = pd.read_csv(csv_file)
                
                result = run_prediction(
                    df=df_single,
                    file_name=csv_file.name,
                    dataset_name=dataset_name,
                    include_fault_classification=False,  # Faster
                )
                
                decision = result["decision"]
                anom_frac = result["anomalous_fraction"]
                threshold = result["threshold"]
                
                result_entry = {
                    "dataset": dataset_name,
                    "fault_type": fault_name,
                    "file": csv_file.name,
                    "decision": decision,
                    "anomalous_fraction": anom_frac,
                    "threshold": threshold,
                    "n_windows": result["n_windows"],
                }
                
                results.append(result_entry)
                
                # False Negative: Should be FAULTY but detected as NORMAL
                if decision == "NORMAL":
                    false_negatives.append(result_entry)
                    print(f"    ❌ FALSE NEGATIVE: {csv_file.name}")
                    print(f"       Anomalous fraction: {anom_frac:.3f} (threshold: {ANOMALY_FRACTION_LIMIT})")
                
            except Exception as e:
                print(f"    ⚠️  Error processing {csv_file.name}: {e}")
                continue
    
    return {
        "false_negatives": false_negatives,
        "all_results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose false negatives")
    parser.add_argument(
        "--dataset_roots",
        nargs="+",
        type=str,
        required=True,
        help="Dataset folders (e.g., data_day1 data_day2)",
    )
    
    args = parser.parse_args()
    
    all_false_negatives = []
    all_results = []
    
    for ds_name in args.dataset_roots:
        dataset_root = PROJECT_ROOT / ds_name
        
        if not dataset_root.exists():
            print(f"⚠️  Dataset not found: {dataset_root}")
            continue
        
        result = diagnose_dataset(dataset_root, ds_name)
        all_false_negatives.extend(result["false_negatives"])
        all_results.extend(result["all_results"])
    
    print(f"\n{'='*60}")
    print(f"DIAGNOSIS SUMMARY")
    print(f"{'='*60}")
    print(f"Total fault files tested: {len(all_results)}")
    print(f"False negatives (FAULTY → NORMAL): {len(all_false_negatives)}")
    print(f"Detection rate: {(1 - len(all_false_negatives)/len(all_results))*100:.1f}%")
    
    if all_false_negatives:
        print(f"\n{'='*60}")
        print(f"FALSE NEGATIVES BY FAULT TYPE")
        print(f"{'='*60}\n")
        
        # Group by fault type
        fn_by_fault = {}
        for fn in all_false_negatives:
            fault = fn["fault_type"]
            if fault not in fn_by_fault:
                fn_by_fault[fault] = []
            fn_by_fault[fault].append(fn)
        
        for fault, fns in sorted(fn_by_fault.items()):
            print(f"\n{fault}: {len(fns)} false negatives")
            
            # Show anomalous fraction distribution
            fracs = [fn["anomalous_fraction"] for fn in fns]
            avg_frac = sum(fracs) / len(fracs)
            max_frac = max(fracs)
            min_frac = min(fracs)
            
            print(f"  Anomalous fraction range: {min_frac:.3f} - {max_frac:.3f}")
            print(f"  Average: {avg_frac:.3f} (threshold: {ANOMALY_FRACTION_LIMIT})")
            
            # Show first 3 examples
            for fn in fns[:3]:
                print(f"    - {fn['file']}: anom_frac={fn['anomalous_fraction']:.3f}")
        
        print(f"\n{'='*60}")
        print(f"RECOMMENDATIONS")
        print(f"{'='*60}\n")
        
        # Calculate optimal anomaly fraction limit
        all_fracs = [fn["anomalous_fraction"] for fn in all_false_negatives]
        suggested_limit = max(all_fracs) * 0.9  # 10% margin
        
        print(f"1. LOWER ANOMALY_FRACTION_LIMIT:")
        print(f"   Current: {ANOMALY_FRACTION_LIMIT}")
        print(f"   Suggested: {suggested_limit:.3f}")
        print(f"   (This will catch {len([f for f in all_fracs if f >= suggested_limit])} more faults)\n")
        
        print(f"2. ADJUST THRESHOLDS:")
        print(f"   Some datasets may need lower (more negative) thresholds")
        print(f"   Run: python tune_threshold.py --auto_update\n")
        
        print(f"3. RETRAIN MODEL:")
        print(f"   Add more diverse normal samples if available\n")
    
    # Save detailed report
    df_results = pd.DataFrame(all_results)
    report_path = PROJECT_ROOT / "logs" / "false_negative_report.csv"
    df_results.to_csv(report_path, index=False)
    print(f"\n✓ Detailed report saved: {report_path}")


if __name__ == "__main__":
    main()

