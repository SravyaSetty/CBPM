# run_batch_with_alerts.py
"""
Batch prediction with KPI monitoring and alert system.
Processes multiple CSV files and generates alert reports.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Dict, Any
from datetime import datetime
import json

from predict_core import predict_csv
from alerts import AlertSystem


def process_batch_with_alerts(
    data_folder: Path,
    dataset_name: str,
    file_pattern: str = "*.csv",
    include_fault_classification: bool = True,
    recursive: bool = True,
) -> Dict[str, Any]:
    """
    Process all CSV files in a folder with KPI and alert monitoring.
    
    Args:
        data_folder: Path to folder containing CSV files
        dataset_name: Dataset identifier (e.g., "Day 1", "Day 2")
        file_pattern: Glob pattern for files (default: "*.csv")
        include_fault_classification: Whether to run fault classifier
        recursive: If True, search subfolders recursively (default: True)
    
    Returns:
        Dict with summary statistics and alert information
    """
    
    # Initialize alert system
    alert_system = AlertSystem()
    
    # Find all CSV files (recursive or not)
    if recursive:
        csv_files = sorted(list(data_folder.rglob(file_pattern)))
    else:
        csv_files = sorted(list(data_folder.glob(file_pattern)))
    
    if not csv_files:
        print(f"❌ No CSV files found in {data_folder}")
        if recursive:
            print(f"   (Searched recursively in all subfolders)")
        return {}
    
    print("=" * 70)
    print(f"🚀 CBPM Batch Processing with Alert Monitoring")
    print("=" * 70)
    print(f"📁 Folder: {data_folder}")
    print(f"📊 Dataset: {dataset_name}")
    print(f"📄 Files found: {len(csv_files)}")
    print(f"🔍 Recursive search: {'Yes' if recursive else 'No'}")
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print()
    
    # Track results
    results = []
    critical_alerts = []
    warning_alerts = []
    normal_files = 0
    faulty_files = 0
    errors = []
    
    # Process each file
    for i, csv_path in enumerate(csv_files, 1):
        try:
            # Show relative path for nested files
            try:
                rel_path = csv_path.relative_to(data_folder)
            except ValueError:
                rel_path = csv_path.name
            
            print(f"[{i}/{len(csv_files)}] {rel_path}...", end=" ")
            
            # Run prediction
            result = predict_csv(
                csv_path=csv_path,
                dataset_name=dataset_name,
                include_fault_classification=include_fault_classification
            )
            
            results.append(result)
            
            # Count decisions
            if result["decision"] == "NORMAL":
                normal_files += 1
                print("✅ NORMAL", end="")
            else:
                faulty_files += 1
                print("🔴 FAULTY", end="")
            
            # Check for alerts
            if result.get("alerts"):
                has_critical = any(a["severity"] == "CRITICAL" for a in result["alerts"])
                has_warning = any(a["severity"] == "WARNING" for a in result["alerts"])
                
                if has_critical:
                    print(" | 🚨 CRITICAL", end="")
                    for alert in result["alerts"]:
                        if alert["severity"] == "CRITICAL":
                            critical_alerts.append((str(rel_path), alert))
                
                if has_warning:
                    print(" | ⚠️ WARNING", end="")
                    for alert in result["alerts"]:
                        if alert["severity"] == "WARNING":
                            warning_alerts.append((str(rel_path), alert))
            
            # Show health indicator
            health = result["kpis"]["health_indicator"]["health_index"]
            print(f" | Health: {health:.1f}%")
            
        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
            errors.append((str(rel_path) if 'rel_path' in locals() else csv_path.name, str(e)))
    
    print()
    print("=" * 70)
    print("📊 PROCESSING SUMMARY")
    print("=" * 70)
    print(f"✅ Total files processed: {len(results)}")
    print(f"🟢 Normal: {normal_files}")
    print(f"🔴 Faulty: {faulty_files}")
    print(f"❌ Errors: {len(errors)}")
    print()
    
    # Alert summary
    print("=" * 70)
    print("🚨 ALERT SUMMARY")
    print("=" * 70)
    print(f"🚨 Critical Alerts: {len(critical_alerts)}")
    print(f"⚠️  Warnings: {len(warning_alerts)}")
    print()
    
    # Show critical alerts in detail
    if critical_alerts:
        print("🔴 CRITICAL FILES REQUIRING IMMEDIATE ATTENTION:")
        print("-" * 70)
        for file_name, alert in critical_alerts[:10]:  # Show first 10
            print(f"\n📁 File: {file_name}")
            print(f"   {alert['icon']} {alert['message']}")
            print(f"   ➤ Action: {alert['action']}")
        if len(critical_alerts) > 10:
            print(f"\n   ... and {len(critical_alerts) - 10} more critical alerts")
        print()
    
    # Show warnings
    if warning_alerts:
        print("⚠️  WARNING FILES (Monitor Closely):")
        print("-" * 70)
        for file_name, alert in warning_alerts[:10]:  # Show first 10
            print(f"   • {file_name}: {alert['message']}")
        if len(warning_alerts) > 10:
            print(f"   ... and {len(warning_alerts) - 10} more warnings")
        print()
    
    # Show errors
    if errors:
        print("❌ PROCESSING ERRORS:")
        print("-" * 70)
        for file_name, error in errors[:5]:  # Show first 5
            print(f"   • {file_name}: {error}")
        if len(errors) > 5:
            print(f"   ... and {len(errors) - 5} more errors")
        print()
    
    # No alerts case
    if not critical_alerts and not warning_alerts:
        print("✅ All systems normal - No alerts triggered")
        print()
    
    print("=" * 70)
    print(f"⏰ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📝 Logs saved to: logs/prediction_log.jsonl")
    print(f"🚨 Alerts logged to: logs/alerts.jsonl")
    print("=" * 70)
    
    # Return summary
    return {
        "total_files": len(results),
        "normal_files": normal_files,
        "faulty_files": faulty_files,
        "critical_alerts": len(critical_alerts),
        "warning_alerts": len(warning_alerts),
        "errors": len(errors),
        "results": results,
    }


if __name__ == "__main__":
    """
    Example usage - Update paths for your dataset
    """
    
    ROOT = Path(__file__).resolve().parent
    
    # ===== CONFIGURATION =====
    # Update these paths to match your data structure
    
    # Example 1: Process all data in Day 1 (recursive)
    DATA_FOLDER = ROOT / "data_day1"
    DATASET_NAME = "Day 1 - All Data"
    RECURSIVE = True  # Search in all subfolders
    
    # Example 2: Process only Normal folder
    # DATA_FOLDER = ROOT / "data_day1" / "Normal"
    # DATASET_NAME = "Day 1 - Normal Only"
    # RECURSIVE = False
    
    # Example 3: Process specific fault type
    # DATA_FOLDER = ROOT / "data_day1" / "Inner Race Fault with Loader"
    # DATASET_NAME = "Day 1 - Inner Race Fault"
    # RECURSIVE = True
    
    # ===== RUN BATCH PROCESSING =====
    if DATA_FOLDER.exists():
        summary = process_batch_with_alerts(
            data_folder=DATA_FOLDER,
            dataset_name=DATASET_NAME,
            file_pattern="*.csv",
            include_fault_classification=True,
            recursive=RECURSIVE
        )
        
        # Optional: Save summary to JSON
        summary_path = ROOT / "logs" / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_path, "w") as f:
            # Remove results array (too large), keep only stats
            summary_json = {k: v for k, v in summary.items() if k != "results"}
            json.dump(summary_json, f, indent=2)
        print(f"\n📄 Summary saved to: {summary_path}")
        
    else:
        print(f"❌ Error: Folder not found: {DATA_FOLDER}")
        print(f"\n💡 Please update DATA_FOLDER path in the script")
        print(f"   Current path attempted: {DATA_FOLDER.absolute()}")
        print(f"\n📂 Expected structure:")
        print(f"   {ROOT}/")
        print(f"   ├── data_day1/")
        print(f"   │   ├── Normal/*.csv")
        print(f"   │   ├── Cocked Bearing with loader/*.csv")
        print(f"   │   └── Inner Race Fault with Loader/*.csv")
        print(f"   ├── data_day2/")
        print(f"   └── data_day3/")
