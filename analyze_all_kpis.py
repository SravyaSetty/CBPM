# analyze_all_kpis.py
"""
Complete KPI analysis across all fault types.
Shows all 8 Anomaly Detection KPIs + Fault Classification KPIs.
"""

from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def analyze_all_kpis():
    """Analyze all KPIs from time-series batch results."""
    
    # Find latest time-series batch result
    batch_files = sorted(LOGS_DIR.glob("timeseries_batch_*.json"))
    
    if not batch_files:
        print("❌ No time-series batch results found. Run run_batch_with_timeseries_kpis.py first.")
        return
    
    latest_batch = batch_files[-1]
    
    print("=" * 100)
    print("📊 COMPLETE KPI ANALYSIS - ALL FAULT TYPES")
    print("=" * 100)
    print(f"📁 Source: {latest_batch.name}")
    print("=" * 100)
    print()
    
    # Load results
    with open(latest_batch, 'r') as f:
        results = json.load(f)
    
    # Group by fault type
    fault_groups = defaultdict(list)
    
    for r in results:
        # Extract fault type from file path
        file_path = r['file']
        parts = file_path.split('\\')
        
        if 'data_day1' in parts:
            idx = parts.index('data_day1')
            if idx + 1 < len(parts):
                fault_type = parts[idx + 1]
            else:
                fault_type = "Unknown"
        else:
            fault_type = "Unknown"
        
        fault_groups[fault_type].append(r)
    
    # Analyze each fault type
    summary_data = []
    
    for fault_type, fault_results in sorted(fault_groups.items()):
        analysis = analyze_fault_type(fault_type, fault_results)
        summary_data.append(analysis)
    
    # Create summary DataFrame
    df = pd.DataFrame(summary_data)
    
    # Reorder columns for better readability
    column_order = [
        'Fault Type',
        'Files',
        'Avg Health',
        'Min Health (30m)',
        'Degradation Slope',
        'Trend',
        'Anomaly Events',
        'Diagnosis Stability',
        'Most Common Pattern',
        'Avg Anomaly Rate'
    ]
    
    df = df[column_order]
    
    # Display summary
    print("=" * 100)
    print("📈 FAULT TYPE KPI SUMMARY")
    print("=" * 100)
    print()
    print(df.to_string(index=False))
    print()
    
    # Save to CSV
    output_csv = LOGS_DIR / "complete_kpi_analysis.csv"
    df.to_csv(output_csv, index=False)
    print(f"✅ Summary saved to: {output_csv}")
    print()
    
    # Detailed breakdown
    print("=" * 100)
    print("📋 DETAILED KPI BREAKDOWN")
    print("=" * 100)
    print()
    
    for analysis in summary_data:
        print(f"\n{'='*80}")
        print(f"🔧 {analysis['Fault Type']}")
        print(f"{'='*80}")
        print(f"Files: {analysis['Files']}")
        print(f"\nKPI 1 - Health Indicator:")
        print(f"  Average: {analysis['Avg Health']:.1f}%")
        print(f"  Range: {analysis.get('Health Range', 'N/A')}")
        
        print(f"\nKPI 2 - Anomaly State Pattern:")
        print(f"  Most Common: {analysis['Most Common Pattern']}")
        
        print(f"\nKPI 4 - Rolling Anomaly Rate:")
        print(f"  Average: {analysis['Avg Anomaly Rate']:.1f}%")
        
        print(f"\nKPI 5 - Minimum Health (30 min):")
        print(f"  Average: {analysis['Min Health (30m)']:.1f}%")
        
        print(f"\nKPI 6 - Daily Anomaly Events:")
        print(f"  Average: {analysis['Anomaly Events']:.1f} events")
        
        print(f"\nKPI 7 - Degradation Slope:")
        print(f"  Average Slope: {analysis['Degradation Slope']:.4f} points/hour")
        print(f"  Trend: {analysis['Trend']}")
        
        print(f"\nPart B - Diagnosis Stability:")
        print(f"  Average: {analysis['Diagnosis Stability']:.1f}%")
    
    print()
    print("=" * 100)


def analyze_fault_type(fault_type: str, results: list) -> dict:
    """Analyze all KPIs for a specific fault type."""
    
    health_values = [r['health'] for r in results]
    
    # KPI metrics
    min_healths = []
    degradation_slopes = []
    anomaly_events = []
    diagnosis_stabilities = []
    patterns = []
    anomaly_rates = []
    trends = []
    
    for r in results:
        ts_kpis = r.get('timeseries_kpis', {})
        
        # Extract KPI 5
        if 'minimum_health_30min' in ts_kpis:
            min_healths.append(ts_kpis['minimum_health_30min']['min_health'])
        
        # Extract KPI 6
        if 'daily_anomaly_events' in ts_kpis:
            anomaly_events.append(ts_kpis['daily_anomaly_events']['event_count'])
        
        # Extract KPI 7
        if 'degradation_slope' in ts_kpis:
            degradation_slopes.append(ts_kpis['degradation_slope']['slope_per_hour'])
            trends.append(ts_kpis['degradation_slope']['trend'])
        
        # Extract Part B
        if 'diagnosis_stability' in ts_kpis:
            diagnosis_stabilities.append(ts_kpis['diagnosis_stability']['stability_pct'])
    
    # Load prediction log for KPI 2 and 4
    pred_log = LOGS_DIR / "prediction_log.jsonl"
    if pred_log.exists():
        with open(pred_log, 'r') as f:
            for line in f:
                try:
                    pred = json.loads(line)
                    if fault_type in pred.get('file', ''):
                        kpis = pred.get('kpis', {})
                        
                        if 'anomaly_state_pattern' in kpis:
                            patterns.append(kpis['anomaly_state_pattern']['pattern'])
                        
                        if 'rolling_anomaly_rate' in kpis:
                            anomaly_rates.append(kpis['rolling_anomaly_rate']['anomaly_rate_pct'])
                except:
                    continue
    
    # Calculate averages
    avg_health = sum(health_values) / len(health_values) if health_values else 0
    avg_min_health = sum(min_healths) / len(min_healths) if min_healths else 0
    avg_slope = sum(degradation_slopes) / len(degradation_slopes) if degradation_slopes else 0
    avg_events = sum(anomaly_events) / len(anomaly_events) if anomaly_events else 0
    avg_stability = sum(diagnosis_stabilities) / len(diagnosis_stabilities) if diagnosis_stabilities else 0
    avg_anomaly_rate = sum(anomaly_rates) / len(anomaly_rates) if anomaly_rates else 0
    
    # Most common pattern and trend
    most_common_pattern = max(set(patterns), key=patterns.count) if patterns else "N/A"
    most_common_trend = max(set(trends), key=trends.count) if trends else "N/A"
    
    health_range = f"{min(health_values):.1f}% - {max(health_values):.1f}%" if health_values else "N/A"
    
    return {
        'Fault Type': fault_type,
        'Files': len(results),
        'Avg Health': avg_health,
        'Health Range': health_range,
        'Min Health (30m)': avg_min_health,
        'Degradation Slope': avg_slope,
        'Trend': most_common_trend,
        'Anomaly Events': avg_events,
        'Diagnosis Stability': avg_stability,
        'Most Common Pattern': most_common_pattern,
        'Avg Anomaly Rate': avg_anomaly_rate
    }


if __name__ == "__main__":
    analyze_all_kpis()
