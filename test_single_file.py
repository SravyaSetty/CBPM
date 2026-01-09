# test_single_file.py
"""
Complete test script showing ALL 8 KPIs + Fault Classification KPIs.
"""

import sys
from pathlib import Path
from predict_core import predict_csv
from alerts import AlertSystem

ROOT = Path(__file__).resolve().parent

def test_file(file_path: str, dataset_name: str = "Test"):
    """Test prediction on a single file with complete KPI display."""
    
    csv_path = ROOT / file_path
    
    if not csv_path.exists():
        print(f"❌ File not found: {csv_path}")
        return
    
    print("=" * 80)
    print("🧪 CBPM ANOMALY DETECTION - COMPLETE KPI TEST")
    print("=" * 80)
    print(f"📁 File: {csv_path.relative_to(ROOT)}")
    print(f"📊 Dataset: {dataset_name}")
    print("=" * 80)
    print()
    
    # Run prediction
    result = predict_csv(
        csv_path=csv_path,
        dataset_name=dataset_name,
        include_fault_classification=True
    )
    
    # Print results
    print("🔍 PREDICTION RESULTS")
    print("-" * 80)
    print(f"Decision: {result['decision']}")
    print(f"Anomalous Windows: {result['anomalous_fraction']:.1%} ({int(result['anomalous_fraction'] * result['n_windows'])}/{result['n_windows']})")
    print(f"Threshold Used: {result['threshold']:.3f}")
    print(f"Avg Anomaly Score: {result['score_mean']:.3f} ± {result['score_std']:.3f}")
    print()
    
    # ========================================================================
    # PART A: ANOMALY DETECTION KPIs (8 Total)
    # ========================================================================
    
    print("=" * 80)
    print("📊 PART A: ANOMALY DETECTION KPIs")
    print("=" * 80)
    print()
    
    kpis = result["kpis"]
    
    # KPI 1: Health Indicator
    print("KPI 1: Health Indicator")
    print("-" * 80)
    health = kpis["health_indicator"]
    print(f"  Health Index: {health['health_index']:.1f}%")
    print(f"  State: {health['state']}")
    print(f"  Action: {health['action']}")
    print()
    
    # KPI 2: Anomaly State Pattern
    print("KPI 2: Anomaly State Pattern")
    print("-" * 80)
    pattern = kpis["anomaly_state_pattern"]
    print(f"  Pattern: {pattern['pattern']}")
    print(f"  Severity: {pattern['severity']}")
    print(f"  Anomaly Rate: {pattern['anomaly_rate']:.1f}%")
    print(f"  Max Streak: {pattern['max_streak']} windows")
    print(f"  Number of Streaks: {pattern['num_streaks']}")
    print()
    
    # KPI 3: Time in Current State (Not implemented in single-file mode)
    print("KPI 3: Time in Current State")
    print("-" * 80)
    print(f"  ⏸️  Requires streaming/batch mode with state tracking")
    print()
    
    # KPI 4: Rolling Anomaly Rate
    print("KPI 4: Rolling Anomaly Rate")
    print("-" * 80)
    anomaly_rate = kpis["rolling_anomaly_rate"]
    print(f"  Rate: {anomaly_rate['anomaly_rate_pct']:.1f}%")
    print(f"  Trend: {anomaly_rate['trend']}")
    print()
    
    # KPI 5: Minimum Health (Not implemented in single-file mode)
    print("KPI 5: Minimum Health (30 Minutes)")
    print("-" * 80)
    print(f"  ⏸️  Requires time-series history")
    print()
    
    # KPI 6: Daily Anomaly Event Count (Not implemented in single-file mode)
    print("KPI 6: Daily Anomaly Event Count")
    print("-" * 80)
    print(f"  ⏸️  Requires time-series history")
    print()
    
    # KPI 7: Degradation Slope (Not implemented in single-file mode)
    print("KPI 7: Degradation Slope")
    print("-" * 80)
    print(f"  ⏸️  Requires time-series history")
    print()
    
    # KPI 8: Feature Drift Analysis
    print("KPI 8: Feature Drift Analysis")
    print("-" * 80)
    drift = kpis["feature_drift"]
    print(f"  Drift Detected: {'Yes' if drift['drift_detected'] else 'No'}")
    print(f"  Overall Severity: {drift['overall_severity']}")
    print(f"  Max Z-Score: {drift['max_z_score']:.2f}")
    print(f"  Message: {drift['message']}")
    
    if drift.get('severity_counts'):
        counts = drift['severity_counts']
        total_drifted = counts['Critical'] + counts['High'] + counts['Medium']
        if total_drifted > 0:
            print(f"  Features with Drift:")
            if counts['Critical'] > 0:
                print(f"    - Critical: {counts['Critical']}")
            if counts['High'] > 0:
                print(f"    - High: {counts['High']}")
            if counts['Medium'] > 0:
                print(f"    - Medium: {counts['Medium']}")
    print()
    
    # ========================================================================
    # PART B: FAULT CLASSIFICATION KPIs
    # ========================================================================
    
    print("=" * 80)
    print("🔧 PART B: FAULT CLASSIFICATION KPIs")
    print("=" * 80)
    print()
    
    if result.get("fault_prediction"):
        fault = result["fault_prediction"]
        if "error" not in fault:
            print("Predicted Fault Type")
            print("-" * 80)
            print(f"  Fault: {fault['predicted_fault']}")
            print(f"  Confidence: {fault['confidence']:.1%}")
            print()
            
            if fault.get("top_predictions"):
                print("Top 3 Predictions:")
                for i, pred in enumerate(fault["top_predictions"][:3], 1):
                    # Handle both dict and tuple formats
                    if isinstance(pred, dict):
                        print(f"  {i}. {pred['fault_type']}: {pred['probability']:.1%}")
                    else:
                        # pred is a tuple: (fault_type, probability)
                        print(f"  {i}. {pred[0]}: {pred[1]:.1%}")
                print()
            
            print("Diagnosis Stability")
            print("-" * 80)
            print(f"  ⏸️  Requires multiple predictions over time")
            print()
            
            print("Fault Event Count")
            print("-" * 80)
            print(f"  ⏸️  Requires time-series tracking")
            print()
            
            print("Fault Severity Distribution")
            print("-" * 80)
            print(f"  ⏸️  Requires historical fault data")
            print()
    
    # ========================================================================
    # ALERTS
    # ========================================================================
    
    print("=" * 80)
    print("🚨 ALERT STATUS")
    print("=" * 80)
    
    if result.get("alerts"):
        alert_system = AlertSystem()
        print(alert_system.format_alerts(result["alerts"]))
    else:
        print("✅ No alerts - System operating normally")
    
    print()
    print("=" * 80)
    print("📝 Result logged to: logs/prediction_log.jsonl")
    print("=" * 80)
    print()
    print("💡 NOTE: KPIs 3, 5, 6, 7 and some Part B KPIs require streaming/batch")
    print("   mode with time-series history. Run batch processing to see them.")
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_single_file.py <csv_path> [dataset_name]")
        print("\nExample:")
        print("  python test_single_file.py \"data_day1/Normal/1200 rpm/1.csv\"")
        print("  python test_single_file.py \"data_day1/Cocked Bearing with loader/1.csv\" Test")
        sys.exit(1)
    
    file_path = sys.argv[1]
    dataset_name = sys.argv[2] if len(sys.argv) > 2 else "Test"
    
    test_file(file_path, dataset_name)
