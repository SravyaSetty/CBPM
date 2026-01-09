from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd

from config import DECISION_THRESHOLD, ANOMALY_FRACTION_LIMIT
from features import extract_features_from_df
from model import classify_file_scores

SCRIPT_ROOT = Path(__file__).resolve().parent          # ...\cbpm_anomaly_pkg
MODELS_DIR = SCRIPT_ROOT / "models"
MODEL_DIR = MODELS_DIR / "isoforest_v1_small"
DATA_ROOT = SCRIPT_ROOT / "data"  
def load_model() -> Tuple[object, object]:
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    model = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    return model, scaler


def predict_csv(
    csv_path: Path,
    threshold: float = DECISION_THRESHOLD,
    anomaly_fraction_limit: float = ANOMALY_FRACTION_LIMIT,
) -> dict:
    model, scaler = load_model()

    # If path is relative (like "data/..."), make it relative to CBPM root
    if not csv_path.is_absolute():
        csv_path = SCRIPT_ROOT / csv_path

    df = pd.read_csv(csv_path)
    X, meta = extract_features_from_df(df)
    if X.size == 0:
        raise ValueError("No features extracted from input file.")

    X_scaled = scaler.transform(X)
    scores = model.decision_function(X_scaled)

    result = classify_file_scores(scores, threshold, anomaly_fraction_limit)
    result["n_windows"] = len(scores)
    result["csv_path"] = str(csv_path)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CBPM anomaly detector")
    parser.add_argument("csv_path", type=str, help="Path to vibration CSV file")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument(
        "--anom_frac",
        type=float,
        default=ANOMALY_FRACTION_LIMIT,
        help="Min fraction of anomalous windows to label file FAULTY",
    )
    args = parser.parse_args()

    out = predict_csv(Path(args.csv_path), args.threshold, args.anom_frac)
    print(out)

