# create_baseline_stats.py
"""
Generate baseline statistics from Normal data for Feature Drift Analysis (KPI 8).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from features import extract_features_from_df

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_day1" / "Normal"
MODELS_DIR = ROOT / "models"

def create_baseline():
    """Create baseline statistics from all Normal data files."""
    
    print("=" * 80)
    print("🔧 CREATING BASELINE STATISTICS FOR FEATURE DRIFT ANALYSIS")
    print("=" * 80)
    print()
    
    # Find all normal files
    normal_files = list(DATA_DIR.rglob("*.csv"))
    
    if not normal_files:
        print("❌ No normal files found!")
        return
    
    print(f"📁 Found {len(normal_files)} normal files")
    print()
    
    # Extract features from all normal files
    all_features = []
    
    for csv_file in normal_files:
        try:
            df = pd.read_csv(csv_file)
            X, _ = extract_features_from_df(df)
            all_features.append(X)
        except Exception as e:
            print(f"⚠️ Skipping {csv_file.name}: {e}")
    
    # Concatenate all features
    all_features = np.vstack(all_features)
    
    print(f"✅ Extracted {all_features.shape[0]} feature vectors")
    print(f"   Feature dimensions: {all_features.shape[1]}")
    print()
    
    # Calculate statistics
    feature_means = {}
    feature_stds = {}
    
    for i in range(all_features.shape[1]):
        feature_name = f"feature_{i}"
        feature_means[feature_name] = float(np.mean(all_features[:, i]))
        feature_stds[feature_name] = float(np.std(all_features[:, i]))
    
    baseline_stats = {
        "feature_means": feature_means,
        "feature_stds": feature_stds,
        "n_samples": int(all_features.shape[0]),
        "n_features": int(all_features.shape[1]),
        "created_at": pd.Timestamp.now().isoformat()
    }
    
    # Save baseline
    output_file = MODELS_DIR / "baseline_stats.json"
    with open(output_file, 'w') as f:
        json.dump(baseline_stats, f, indent=2)
    
    print(f"✅ Baseline statistics saved to: {output_file}")
    print(f"   Samples: {baseline_stats['n_samples']}")
    print(f"   Features: {baseline_stats['n_features']}")
    print()
    print("=" * 80)
    print("🎯 KPI 8 (Feature Drift) is now ready to use!")
    print("=" * 80)

if __name__ == "__main__":
    create_baseline()
