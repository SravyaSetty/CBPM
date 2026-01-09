from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
from logging_utils import append_jsonl  # reuse logger
from datetime import datetime


import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE
from features import extract_features_from_df


def train_isolation_forest(
    normal_df: pd.DataFrame,
    model_dir: Path,
) -> Tuple[IsolationForest, StandardScaler]:
    """
    Train Isolation Forest on windowed features extracted from normal_df.
    """
    model_dir.mkdir(parents=True, exist_ok=True)

    X_normal, _ = extract_features_from_df(normal_df)
    if X_normal.size == 0:
        raise ValueError("No features extracted from normal data.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_normal)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,   # tune later
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    joblib.dump(scaler, model_dir / "scaler.joblib")
    joblib.dump(model, model_dir / "isolation_forest.joblib")

    return model, scaler


def score_fault_sets(
    faults: Dict[str, pd.DataFrame],
    model: IsolationForest,
    scaler: StandardScaler,
) -> Dict[str, np.ndarray]:
    """
    For each fault type, compute window-level anomaly scores.
    Higher score = more normal, lower = more anomalous.
    """
    scores_by_fault: Dict[str, np.ndarray] = {}

    for fault_name, df in faults.items():
        X_fault, _ = extract_features_from_df(df)
        if X_fault.size == 0:
            continue

        X_scaled = scaler.transform(X_fault)
        scores = model.decision_function(X_scaled)
        scores_by_fault[fault_name] = scores

    return scores_by_fault


def get_normal_score_stats(
    normal_df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
) -> dict:
    """
    Compute decision-function score statistics on normal data.
    """
    X_normal, _ = extract_features_from_df(normal_df)
    X_scaled = scaler.transform(X_normal)
    scores = model.decision_function(X_scaled)

    return {
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "q05": float(np.quantile(scores, 0.05)),
        "q10": float(np.quantile(scores, 0.10)),
        "q15": float(np.quantile(scores, 0.15)),
    }


def classify_file_scores(
    scores: np.ndarray,
    threshold: float,
    anomaly_fraction_limit: float = 0.3,
) -> dict:
    """
    Turn window-level scores for one file into a NORMAL/FAULTY decision.
    """
    is_anom = scores < threshold
    frac_anom = float(is_anom.mean())
    decision = "FAULTY" if frac_anom >= anomaly_fraction_limit else "NORMAL"

    return {
        "decision": decision,
        "anomalous_fraction": frac_anom,
        "threshold": threshold,
    }
def log_feature_drift(
    dataset_name: str,
    X: np.ndarray,
    scores: np.ndarray,
    log_path: Path,
) -> None:
    """
    Log simple feature and score statistics for drift monitoring.

    X: feature matrix (n_samples, n_features)
    scores: decision_function scores for those samples
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "dataset": dataset_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_q05": float(np.quantile(scores, 0.05)),
        "score_q95": float(np.quantile(scores, 0.95)),
    }

    append_jsonl(log_path, record)

