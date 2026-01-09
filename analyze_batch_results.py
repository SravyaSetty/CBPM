# analyze_batch_results.py
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent

# Load prediction log with error handling
prediction_log = ROOT / "logs" / "prediction_log.jsonl"
predictions = []

print(f"📖 Reading predictions from: {prediction_log}")
print(f"File size: {prediction_log.stat().st_size / (1024*1024):.2f} MB")
print()

with open(prediction_log, 'r', encoding='utf-8') as f:
    for line_num, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        
        try:
            pred = json.loads(line)
            predictions.append(pred)
        except json.JSONDecodeError as e:
            if line_num <= 5:
                print(f"⚠️  Skipping malformed line {line_num}: {str(e)[:50]}...")
            continue

print(f"✅ Successfully loaded {len(predictions)} predictions")
print()

if not predictions:
    print("❌ No valid predictions found in log file")
    exit(1)

# Debug: Show first file path structure
if predictions:
    first_file = predictions[0].get("file", "")  # Changed to "file"
    print(f"🔍 Sample file path: {first_file}")
    print()

# Analyze by fault type
fault_stats = defaultdict(lambda: {
    "count": 0,
    "normal": 0,
    "faulty": 0,
    "avg_health": [],
    "avg_anomaly_rate": [],
    "critical_alerts": 0,
    "warnings": 0
})

for pred in predictions:
    # The field is called "file" in the log
    file_path = pred.get("file", "")
    
    # Parse fault type from file path
    parts = Path(file_path).parts
    fault_type = "Unknown"
    
    if "data_day1" in parts:
        idx = parts.index("data_day1")
        if idx + 1 < len(parts):
            fault_type = parts[idx + 1]
    
    fault_stats[fault_type]["count"] += 1
    
    # Get KPIs
    health = pred.get("kpis", {}).get("health_indicator", {}).get("health_index", 0)
    anomaly_rate = pred.get("kpis", {}).get("rolling_anomaly_rate", {}).get("anomaly_rate_pct", 0)
    
    fault_stats[fault_type]["avg_health"].append(health)
    fault_stats[fault_type]["avg_anomaly_rate"].append(anomaly_rate)
    
    if pred.get("decision") == "NORMAL":
        fault_stats[fault_type]["normal"] += 1
    else:
        fault_stats[fault_type]["faulty"] += 1
    
    # Count alerts - check if alert fields exist
    alert_count = pred.get("alert_count", 0)
    alert_severity = pred.get("alert_severity", "")
    
    if alert_severity == "CRITICAL":
        fault_stats[fault_type]["critical_alerts"] += alert_count
    elif alert_severity == "WARNING":
        fault_stats[fault_type]["warnings"] += alert_count
    elif alert_count > 0:
        # If there are alerts but severity not specified, count as warnings
        fault_stats[fault_type]["warnings"] += alert_count

# Calculate averages and convert to dict
summary_data = {}
for fault_type, stats in fault_stats.items():
    if stats["avg_health"]:  # Only if we have data
        summary_data[fault_type] = {
            "Files": stats["count"],
            "Normal": stats["normal"],
            "Faulty": stats["faulty"],
            "Avg Health %": round(sum(stats["avg_health"]) / len(stats["avg_health"]), 1),
            "Avg Anomaly %": round(sum(stats["avg_anomaly_rate"]) / len(stats["avg_anomaly_rate"]), 1),
            "Critical Alerts": stats["critical_alerts"],
            "Warnings": stats["warnings"]
        }

# Convert to DataFrame
df = pd.DataFrame.from_dict(summary_data, orient="index")
df = df.sort_values("Avg Health %", ascending=False)

print("=" * 110)
print("📊 FAULT TYPE ANALYSIS - Day 1 Data")
print("=" * 110)
print(df.to_string())
print()

# Health distribution
print("=" * 110)
print("🏥 HEALTH DISTRIBUTION")
print("=" * 110)
print(f"{'Category':<50} {'Avg Health %':<15} {'Status'}")
print("-" * 110)

for fault_type in df.index:
    health = df.loc[fault_type, "Avg Health %"]
    
    if health >= 85:
        status = "✅ Excellent"
    elif health >= 75:
        status = "⚠️  Minor Issues"
    elif health >= 65:
        status = "🟠 Degraded"
    else:
        status = "🔴 Critical"
    
    print(f"{fault_type:<50} {health:<15.1f} {status}")

print()

# Save to CSV
output_file = ROOT / "logs" / "fault_type_summary.csv"
df.to_csv(output_file)
print(f"✅ Summary saved to: {output_file}")
print()

# Overall statistics
print("=" * 110)
print("📈 OVERALL STATISTICS")
print("=" * 110)
print(f"Total Files Analyzed: {len(predictions)}")
print(f"Total Fault Types: {len(df)}")
print(f"Average System Health: {df['Avg Health %'].mean():.1f}%")
print(f"Total Critical Alerts: {df['Critical Alerts'].sum()}")
print(f"Total Warnings: {df['Warnings'].sum()}")
print(f"Normal vs Faulty Ratio: {df['Normal'].sum()}:{df['Faulty'].sum()}")
print("=" * 110)

