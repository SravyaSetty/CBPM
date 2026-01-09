# validation.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np
import pandas as pd


ValidationStatus = Literal["ok", "warning", "error"]


@dataclass(frozen=True)
class ValidationResult:
    status: ValidationStatus
    issues: List[str]
    stats: Dict[str, float]


def validate_data(
    df: pd.DataFrame,
    *,
    file_name: str,
    dataset_name: str,
    time_column: str = "Time",
    required_columns: List[str] | None = None,
    expected_dt: float = 0.1,
    dt_tolerance: float = 0.02,
    outlier_iqr_factor: float = 5.0,
) -> ValidationResult:
    """
    Validate a raw vibration CSV before windowing / feature extraction.

    Checks:
    - Required columns present.
    - Time column monotonic and sampling interval close to expected_dt.
    - Missing values in required channels.
    - All-zero or constant channels.
    - Extreme outliers based on IQR.
    """
    issues: List[str] = []
    stats: Dict[str, float] = {}

    # ---- basic shape ----
    n_rows, n_cols = df.shape
    stats["n_rows"] = float(n_rows)
    stats["n_cols"] = float(n_cols)

    if n_rows == 0:
        issues.append("Empty dataframe (0 rows).")
        return ValidationResult(status="error", issues=issues, stats=stats)

    # ---- required columns ----
    if required_columns is None:
        required_columns = [c for c in df.columns if c not in ("__source_file__",)]

    missing_required = [c for c in required_columns if c not in df.columns]
    if missing_required:
        issues.append(f"Missing required columns: {missing_required}")
        return ValidationResult(status="error", issues=issues, stats=stats)

    # ---- time column checks ----
    if time_column not in df.columns:
        issues.append(f"Missing time column '{time_column}'.")
        return ValidationResult(status="error", issues=issues, stats=stats)

    time_values = pd.to_numeric(df[time_column], errors="coerce")
    if time_values.isna().any():
        n_time_nans = int(time_values.isna().sum())
        issues.append(f"Time column has {n_time_nans} NaN values.")
        stats["n_time_nans"] = float(n_time_nans)

    time_diff = np.diff(time_values.values.astype("float64"))
    if (time_diff <= 0).any():
        issues.append("Time column is not strictly increasing.")
    median_dt = float(np.nanmedian(time_diff))
    stats["median_dt"] = median_dt

    if expected_dt > 0:
        if not (expected_dt * (1 - dt_tolerance) <= median_dt <= expected_dt * (1 + dt_tolerance)):
            issues.append(
                f"Sampling interval median_dt={median_dt:.5f} "
                f"outside tolerance around expected_dt={expected_dt:.5f}."
            )

    # ---- missing values in channels ----
    n_missing_total = int(df[required_columns].isna().sum().sum())
    stats["n_missing_total"] = float(n_missing_total)
    if n_missing_total > 0:
        issues.append(f"Found {n_missing_total} missing values in required channels.")

    # ---- constant / all-zero channels ----
    constant_channels: List[str] = []
    zero_channels: List[str] = []
    for col in required_columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().all():
            constant_channels.append(col)
            continue
        col_min = float(series.min())
        col_max = float(series.max())
        if np.isclose(col_min, col_max, rtol=0.0, atol=1e-9):
            constant_channels.append(col)
        if np.isclose(col_min, 0.0, atol=1e-9) and np.isclose(col_max, 0.0, atol=1e-9):
            zero_channels.append(col)

    stats["n_constant_channels"] = float(len(constant_channels))
    stats["n_zero_channels"] = float(len(zero_channels))
    if zero_channels:
        issues.append(f"All-zero channels: {zero_channels}")
    if constant_channels:
        issues.append(f"Constant-value channels: {constant_channels}")

    # ---- extreme outliers (IQR) ----
    extreme_outlier_count = 0
    numeric_cols = df[required_columns].select_dtypes(include=["number"]).columns.tolist()

    for col in numeric_cols:
        series = df[col].astype("float64")
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - outlier_iqr_factor * iqr
        upper = q3 + outlier_iqr_factor * iqr
        mask = (series < lower) | (series > upper)
        extreme_outlier_count += int(mask.sum())

    stats["n_extreme_outliers"] = float(extreme_outlier_count)
    if extreme_outlier_count > 0:
        issues.append(f"Detected {extreme_outlier_count} extreme outlier values across channels.")

    # ---- derive status ----
    status: ValidationStatus = "ok"
    # hard errors
    hard_error_conditions = [
        n_rows == 0,
        bool(missing_required),
        "Missing time column" in " ".join(issues),
        "Time column is not strictly increasing." in issues,
    ]
    if any(hard_error_conditions):
        status = "error"
    else:
        # if there are issues but no hard errors, downgrade to warning
        if issues:
            status = "warning"

    stats["status_flag"] = {"ok": 0.0, "warning": 1.0, "error": 2.0}[status]
    stats["dataset_name"] = dataset_name
    stats["file_name"] = file_name

    return ValidationResult(status=status, issues=issues, stats=stats)
