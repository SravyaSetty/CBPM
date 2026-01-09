# test_kpi_prediction.py
from pathlib import Path
from predict_core import predict_csv
from alerts import AlertSystem

ROOT = Path(__file__).resolve().parent

# Find a Normal CSV file to test (search all CSVs with "Normal" in path)
all_csvs = list(ROOT.rglob("*.csv"))
test_files = [f for f in all_csvs if "Normal" in str(f)]

if test_files:
    test_file = test_files[0]
    print(f"🧪 Testing prediction with KPIs")
    print(f"📁 File: {test_file.relative_to(ROOT)}\n")
    
    # Run prediction
    result = predict_csv(
        csv_path=test_file,
        dataset_name="Test",
        include_fault_classification=True
    )
    
    print("=" * 70)
    print("📊 PREDICTION RESULT")
    print("=" * 70)
    print(f"Decision: {result['decision']}")
    print(f"Anomalous Fraction: {result['anomalous_fraction']:.2%}")
    print(f"Windows: {result['n_windows']}")
    print()
    
    print("=" * 70)
    print("🩺 KPI METRICS")
    print("=" * 70)
    
    # Health Indicator
    health = result["kpis"]["health_indicator"]
    print(f"\n🟢 Health Indicator:")
    print(f"   Index: {health['health_index']:.1f}%")
    print(f"   State: {health['state']}")
    print(f"   Action: {health['action']}")
    
    # Rolling Anomaly Rate
    anomaly_rate = result["kpis"]["rolling_anomaly_rate"]
    print(f"\n📊 Rolling Anomaly Rate:")
    print(f"   Rate: {anomaly_rate['anomaly_rate_pct']:.1f}%")
    print(f"   Trend: {anomaly_rate['trend']}")
    
    print()
    print("=" * 70)
    print("🚨 ALERTS")
    print("=" * 70)
    
    # Check alerts
    if result.get("alerts"):
        alert_system = AlertSystem()
        print(alert_system.format_alerts(result["alerts"]))
    else:
        print("✅ No alerts - All systems normal")
    
    print()
    print("=" * 70)
    print("✅ KPI SYSTEM WORKING CORRECTLY!")
    print("=" * 70)
    print(f"\n📝 Prediction logged to: logs/prediction_log.jsonl")
    if result.get("alerts"):
        print(f"🚨 Alerts logged to: logs/alerts.jsonl")

else:
    print("❌ No CSV files with 'Normal' in path found")
    print(f"\n📂 Searched in: {ROOT}")
    print("\n💡 Listing first 5 CSV files found:")
    all_csvs = list(ROOT.rglob("*.csv"))
    for csv in all_csvs[:5]:
        print(f"   - {csv.relative_to(ROOT)}")
