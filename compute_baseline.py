"""
Compute and save baseline statistics for explainability.
Run this once to create baseline from normal data.
"""

from pathlib import Path
from explainer import FaultExplainer
from config import PROJECT_ROOT


def main():
    print("="*60)
    print("Computing Baseline Statistics")
    print("="*60)
    
    explainer = FaultExplainer()
    
    # Use Day 1 normal data as baseline
    normal_path = PROJECT_ROOT / "data_day1" / "Normal"
    
    if not normal_path.exists():
        print(f"❌ Normal data not found at: {normal_path}")
        return
    
    print(f"\n📂 Loading normal files from: {normal_path}")
    
    explainer.compute_baseline(normal_path)
    
    # Save baseline
    baseline_path = PROJECT_ROOT / "models" / "baseline_stats.joblib"
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    
    explainer.save_baseline(baseline_path)
    
    print(f"\n✅ Baseline statistics saved to: {baseline_path}")
    print("\nYou can now use explainability features!")
    print("="*60)


if __name__ == "__main__":
    main()
