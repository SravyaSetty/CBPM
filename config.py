from pathlib import Path

# Project root is the package folder itself
PROJECT_ROOT = Path(__file__).resolve().parents[0]

# Data is inside cbpm_anomaly_pkg\data
DATA_ROOT = PROJECT_ROOT / "data"

NORMAL_DIR = DATA_ROOT / "normal"   # rpm subfolders inside this
FAULTS_DIR = DATA_ROOT              # all fault folders directly under data

SAMPLING_INTERVAL = 0.00025
WINDOW_SECONDS = 1.0
WINDOW_OVERLAP = 0.5

RANDOM_STATE = 42

# Default threshold (used when dataset not in DATASET_THRESHOLDS)
DECISION_THRESHOLD = -0.12

# Dataset-specific thresholds (handles different score distributions per dataset)
DATASET_THRESHOLDS = {
    "Day 1": -0.12,
    "data_day1": -0.12,
    "Day 2": -0.172,
    "data_day2": -0.172,
    "Day 3": -0.12,
    "data_day3": -0.12,
}


ANOMALY_FRACTION_LIMIT = 0.3
