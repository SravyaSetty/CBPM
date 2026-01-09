# run_batch_with_timeseries_kpis.py
"""
Enhanced batch processing with time-series KPI tracking.
Implements KPIs 3, 5, 6, 7 that require historical data.
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timedelta
import json
import pandas as pd
from typing import List, Dict, Any
from tqdm import tqdm

from predict_core import predict_csv
from state_tracker import StateTracker
from kpi_calculator import KPICalculator
from alerts import AlertSystem

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_day1"
LOGS_DIR = ROOT / "logs"

# Initialize trackers
state_tracker = StateTracker(
    window_minutes=30,
    history_file=LOGS_DIR / "state_history.jsonl"
)
kpi_calc = KPICalculator()
alert_system = AlertSystem()


def process_with_timeseries_kpis(
    files: List[Path],
    dataset_name: str = "Day 1 - All Data"
):
    """
    Process files with full time-series KPI tracking.
    
    Simulates streaming by processing files sequentially and
    maintaining state history for time-series KPIs.
    """
    
    print()
    print("=" * 80)
    print("🚀 BATCH PROCESSING WITH TIME-SERIES KPI TRACKING")
    print("=" * 80)
    print(f"📁 Files to process: {len(files)}")
    print(f"📊 Dataset: {dataset_name}")
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()
    
    # Track metrics
    health_history = []
    timestamps = []
    decisions = []
    predictions_history = []
    
    # Simulate streaming with timestamp increments
    base_time = datetime.now()
    time_increment = timedelta(minutes=5)  # Each file = 5 minutes apart
    
    results = []
    
    for i, csv_file in enumerate(tqdm(files, desc="Processing files")):
        current_time = base_time + (i * time_increment)
        
        try:
            # Run prediction
            result = predict_csv(
                csv_path=csv_file,
                dataset_name=dataset_name,
                include_fault_classification=True
            )
            
            # Extract key metrics
            health = result["kpis"]["health_indicator"]["health_index"]
            decision = result["decision"]
            anomaly_rate = result["kpis"]["rolling_anomaly_rate"]["anomaly_rate_pct"]
            
            # Get fault prediction
            predicted_fault = "Unknown"
            fault_confidence = 0.0
            if result.get("fault_prediction") and "error" not in result["fault_prediction"]:
                predicted_fault = result["fault_prediction"]["predicted_fault"]
                fault_confidence = result["fault_prediction"]["confidence"]
            
            # Update state tracker
            state_tracker.add_state(
                timestamp=current_time,
                health_index=health,
                decision=decision,
                predicted_fault=predicted_fault,
                fault_confidence=fault_confidence,
                anomaly_rate=anomaly_rate
            )
            
            # Add to history
            health_history.append(health)
            timestamps.append(current_time)
            decisions.append(decision)
            predictions_history.append(predicted_fault)
            
            # ================================================================
            # CALCULATE TIME-SERIES KPIs
            # ================================================================
            
            timeseries_kpis = {}
            
            # KPI 3: Time in Current State
            if len(health_history) >= 2:
                time_in_state = state_tracker.get_time_in_current_state(current_time)
                timeseries_kpis["time_in_current_state"] = time_in_state
            
            # KPI 5: Minimum Health (30 Minutes)
            if len(health_history) >= 5:
                min_health = kpi_calc.calculate_minimum_health(
                    health_history, timestamps, window_minutes=30
                )
                timeseries_kpis["minimum_health_30min"] = min_health
            
            # KPI 6: Daily Anomaly Event Count
            if len(decisions) >= 3:
                event_count = kpi_calc.calculate_daily_anomaly_events(
                    decisions, hours=24
                )
                timeseries_kpis["daily_anomaly_events"] = event_count
            
            # KPI 7: Degradation Slope
            if len(health_history) >= 10:
                degradation = kpi_calc.calculate_degradation_slope(
                    health_history, timestamps
                )
                timeseries_kpis["degradation_slope"] = degradation
            
            # Part B: Diagnosis Stability
            if len(predictions_history) >= 5:
                stability = kpi_calc.calculate_diagnosis_stability(
                    predictions_history, window=10
                )
                timeseries_kpis["diagnosis_stability"] = stability
            
            # Add time-series KPIs to result
            result["timeseries_kpis"] = timeseries_kpis
            
            # Store result
            results.append({
                "file": str(csv_file.relative_to(ROOT)),
                "timestamp": current_time.isoformat(),
                "decision": decision,
                "health": health,
                "predicted_fault": predicted_fault,
                "fault_confidence": fault_confidence,
                "timeseries_kpis": timeseries_kpis
            })
            
        except Exception as e:
            print(f"\n❌ Error processing {csv_file.name}: {e}")
            continue
    
    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    
    print()
    print("=" * 80)
    print("💾 SAVING RESULTS")
    print("=" * 80)
    
    # Save detailed results
    output_file = LOGS_DIR / f"timeseries_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Detailed results saved to: {output_file}")
    
    # Generate summary report
    generate_summary_report(results)
    
    print()
    print("=" * 80)
    print("⏰ Completed:", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print("=" * 80)


def generate_summary_report(results: List[Dict[str, Any]]):
    """Generate summary report of time-series KPIs."""
    
    print()
    print("=" * 80)
    print("📊 TIME-SERIES KPI SUMMARY")
    print("=" * 80)
    print()
    
    # Count results with each KPI
    kpi3_count = sum(1 for r in results if "time_in_current_state" in r.get("timeseries_kpis", {}))
    kpi5_count = sum(1 for r in results if "minimum_health_30min" in r.get("timeseries_kpis", {}))
    kpi6_count = sum(1 for r in results if "daily_anomaly_events" in r.get("timeseries_kpis", {}))
    kpi7_count = sum(1 for r in results if "degradation_slope" in r.get("timeseries_kpis", {}))
    stability_count = sum(1 for r in results if "diagnosis_stability" in r.get("timeseries_kpis", {}))
    
    print(f"Total Files Processed: {len(results)}")
    print()
    print(f"KPI 3 (Time in Current State): {kpi3_count} files")
    print(f"KPI 5 (Minimum Health 30min): {kpi5_count} files")
    print(f"KPI 6 (Daily Anomaly Events): {kpi6_count} files")
    print(f"KPI 7 (Degradation Slope): {kpi7_count} files")
    print(f"Part B (Diagnosis Stability): {stability_count} files")
    print()
    
    # Show last result's KPIs (most complete)
    if results:
        print("=" * 80)
        print("📋 FINAL STATE (Last File Processed)")
        print("=" * 80)
        print()
        
        last = results[-1]
        ts_kpis = last.get("timeseries_kpis", {})
        
        print(f"File: {last['file']}")
        print(f"Decision: {last['decision']}")
        print(f"Health: {last['health']:.1f}%")
        print()
        
        if "time_in_current_state" in ts_kpis:
            kpi3 = ts_kpis["time_in_current_state"]
            print(f"KPI 3 - Time in State: {kpi3['duration_minutes']:.1f} min ({kpi3['state']})")
            if kpi3['alert']:
                print(f"  ⚠️ {kpi3['message']}")
            print()
        
        if "minimum_health_30min" in ts_kpis:
            kpi5 = ts_kpis["minimum_health_30min"]
            print(f"KPI 5 - Min Health (30min): {kpi5['min_health']:.1f}% ({kpi5['severity']})")
            print(f"  {kpi5['message']}")
            print()
        
        if "daily_anomaly_events" in ts_kpis:
            kpi6 = ts_kpis["daily_anomaly_events"]
            print(f"KPI 6 - Anomaly Events: {kpi6['event_count']} events")
            print(f"  {kpi6['message']}")
            print()
        
        if "degradation_slope" in ts_kpis:
            kpi7 = ts_kpis["degradation_slope"]
            print(f"KPI 7 - Degradation Slope: {kpi7['slope_per_hour']:.4f} points/hour")
            print(f"  Trend: {kpi7['trend']}")
            print(f"  R²: {kpi7['r_squared']:.3f}")
            if kpi7.get('predictions'):
                print(f"  Predicted Health:")
                for timepoint, health in kpi7['predictions'].items():
                    print(f"    {timepoint}: {health:.1f}%")
            print()
        
        if "diagnosis_stability" in ts_kpis:
            stability = ts_kpis["diagnosis_stability"]
            print(f"Part B - Diagnosis Stability: {stability['stability_pct']:.1f}%")
            print(f"  Status: {stability['status']}")
            print(f"  Most Common: {stability['most_common_fault']}")
            print()


if __name__ == "__main__":
    # Find all CSV files
    all_files = sorted(DATA_DIR.rglob("*.csv"))
    
    if not all_files:
        print("❌ No CSV files found in data_day1/")
        exit(1)
    
    # Process with time-series tracking
    process_with_timeseries_kpis(all_files, dataset_name="Day 1 - All Data")
