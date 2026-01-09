# compute_baseline_stats.py
"""
Compute baseline statistics from Normal data for KPI drift analysis.
Run this script once on your normal/healthy data to establish baseline.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
import json
from features import extract_features_from_df


def compute_baseline(
    root_folder: Path,
    output_path: Path,
    max_files: int = None
) -> Dict[str, Dict[str, float]]:
    """
    Compute mean and std for each feature from all Normal CSV files.
    
    Args:
        root_folder: Root path to search for Normal CSVs
        output_path: Where to save baseline_stats.json
        max_files: Limit number of files processed (None = all)
    
    Returns:
        Dictionary with feature statistics
    """
    print(f"🔍 Searching for Normal CSV files in {root_folder}...")
    
    # Find all CSV files with "Normal" in path
    all_csvs = list(root_folder.rglob("*.csv"))
    normal_csvs = [f for f in all_csvs if "Normal" in str(f)]
    
    if not normal_csvs:
        raise FileNotFoundError(f"No Normal CSV files found in {root_folder}")
    
    print(f"✅ Found {len(normal_csvs)} Normal CSV files")
    
    if max_files:
        normal_csvs = normal_csvs[:max_files]
        print(f"   (Using first {max_files} files for testing)")
    
    print(f"📊 Processing {len(normal_csvs)} files...")
    
    # Extract features from all normal files
    all_features = []
    processed = 0
    
    for i, csv_path in enumerate(normal_csvs, 1):
        try:
            df = pd.read_csv(csv_path)
            X, _ = extract_features_from_df(df)
            all_features.append(X)
            processed += 1
            
            if i % 20 == 0:
                print(f"   Processed {i}/{len(normal_csvs)} files...")
        except Exception as e:
            print(f"⚠️  Warning: Failed to process {csv_path.name}: {e}")
            continue
    
    if not all_features:
        raise ValueError("No features extracted from any file!")
    
    # Stack all features into single array
    X_all = np.vstack(all_features)
    print(f"✅ Extracted features shape: {X_all.shape}")
    print(f"   Total windows: {X_all.shape[0]}")
    print(f"   Features per window: {X_all.shape[1]}")
    
    # Compute mean and std per feature
    baseline = {}
    n_features = X_all.shape[1]
    
    for i in range(n_features):
        feature_values = X_all[:, i]
        baseline[f"feature_{i}"] = {
            "mean": float(np.mean(feature_values)),
            "std": float(np.std(feature_values)),
            "min": float(np.min(feature_values)),
            "max": float(np.max(feature_values)),
        }
    
    # Save to JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(baseline, f, indent=2)
    
    print(f"\n💾 Baseline stats saved to: {output_path}")
    print(f"📈 Total features: {len(baseline)}")
    print(f"📁 Files used: {processed}/{len(normal_csvs)}")
    
    return baseline


if __name__ == "__main__":
    # Configure paths
    ROOT = Path(__file__).resolve().parent
    
    # ===== CONFIGURATION =====
    # Search for ALL Normal files in data_day1 folder
    ROOT_FOLDER = ROOT / "data_day1"
    
    # Output path
    OUTPUT_PATH = ROOT / "models" / "baseline_stats.json"
    
    # ===== RUN BASELINE COMPUTATION =====
    try:
        print("=" * 70)
        print("🚀 CBPM Baseline Statistics Computation")
        print("=" * 70)
        
        baseline = compute_baseline(
            root_folder=ROOT_FOLDER,
            output_path=OUTPUT_PATH,
            max_files=None  # Use all Normal files (set to 50 for quick testing)
        )
        
        print("\n" + "=" * 70)
        print("✨ Baseline computation complete!")
        print("=" * 70)
        print(f"📊 This baseline will be used for KPI drift analysis")
        print(f"🔧 File location: {OUTPUT_PATH}")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(f"\n💡 Current search path: {ROOT_FOLDER}")
        print(f"   Make sure this folder contains subdirectories with Normal CSV files")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
