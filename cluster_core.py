from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import DECISION_THRESHOLD
from data_loader import EnhancedDataLoader
from features import extract_features_from_df

SCRIPT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_ROOT / "models"
MODEL_DIR = MODELS_DIR / "isoforest_v1_small"


@dataclass
class ClusterData:
    X: np.ndarray
    scores: np.ndarray
    labels: List[str]
    is_anom: np.ndarray


def _load_model():
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    model = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    return model, scaler


@st.cache_resource(show_spinner="Computing features for all files in dataset...")
def build_cluster_data(data_root: Path) -> ClusterData:
    """
    Compute features and scores for all windows in the given dataset folder.

    data_root: path to a folder that contains 'Normal' (or 'normal') plus
               multiple fault subfolders with CSV files.
    """
    # Use string representation of data_root in cache key
    return _build_cluster_data_impl(str(data_root))


def _build_cluster_data_impl(data_root_str: str) -> ClusterData:
    """Internal implementation that Streamlit can cache correctly."""
    data_root = Path(data_root_str)
    loader = EnhancedDataLoader(data_root=data_root)

    normal_df = loader.load_normal()
    faults = loader.load_faults()

    model, scaler = _load_model()

    X_all = []
    scores_all = []
    labels_all: List[str] = []

    # Normal windows
    X_norm, _ = extract_features_from_df(normal_df)
    if X_norm.size > 0:
        X_norm_scaled = scaler.transform(X_norm)
        scores_norm = model.decision_function(X_norm_scaled)
        X_all.append(X_norm)
        scores_all.append(scores_norm)
        labels_all.extend(["normal"] * len(scores_norm))

    # Fault windows
    for fault_name, df_fault in faults.items():
        X_fault, _ = extract_features_from_df(df_fault)
        if X_fault.size == 0:
            continue
        X_fault_scaled = scaler.transform(X_fault)
        scores_fault = model.decision_function(X_fault_scaled)
        X_all.append(X_fault)
        scores_all.append(scores_fault)
        labels_all.extend([fault_name] * len(scores_fault))

    if not X_all:
        raise RuntimeError("No windows found to build cluster data.")

    X = np.vstack(X_all)
    scores = np.concatenate(scores_all)

    is_anom = scores < DECISION_THRESHOLD

    return ClusterData(
        X=X,
        scores=scores,
        labels=labels_all,
        is_anom=is_anom,
    )
