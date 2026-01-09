from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy import stats

from config import SAMPLING_INTERVAL, WINDOW_SECONDS, WINDOW_OVERLAP

# Columns to use (must match your CSV headers)
CHANNEL_COLUMNS = [
    "DEV (mm/s)",
    "DE H (mm/s)",
    "DE A (mm/s)",
    "NDE V (mm/s)",
    "NDE H (mm/s)",
    "NDE A (mm/s)",
]


@dataclass(frozen=True)
class WindowMetadata:
    source_file: str
    start_index: int
    end_index: int


def _compute_window_indices(n_samples: int) -> List[Tuple[int, int]]:
    """Compute start/end indices for fixed-length, overlapping windows."""
    win_len = int(WINDOW_SECONDS / SAMPLING_INTERVAL)
    if win_len <= 0:
        raise ValueError("WINDOW_SECONDS or SAMPLING_INTERVAL invalid")

    step = int(win_len * (1.0 - WINDOW_OVERLAP))
    step = max(step, 1)

    indices: List[Tuple[int, int]] = []
    start = 0
    while start + win_len <= n_samples:
        indices.append((start, start + win_len))
        start += step
    return indices


def _band_energy(freqs: np.ndarray, psd: np.ndarray,
                 f_low: float, f_high: float) -> float:
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def extract_features_from_df(df: pd.DataFrame) -> tuple[np.ndarray, List[WindowMetadata]]:
    """
    Extract windowed vibration features from a single aligned DataFrame.

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape (n_windows, n_features).
    metadata : List[WindowMetadata]
        Per-window info: source file and sample indices.
    """
    missing = [c for c in CHANNEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected channels: {missing}")

    # Coerce all channel columns to numeric, turning bad strings into NaN
    df_num = df.copy()
    for col in CHANNEL_COLUMNS:
        df_num[col] = pd.to_numeric(df_num[col], errors="coerce")

    n_samples = len(df_num)
    indices = _compute_window_indices(n_samples)
    if not indices:
        return np.empty((0, len(CHANNEL_COLUMNS) * 8), dtype="float64"), []

    fs = 1.0 / SAMPLING_INTERVAL

    features: List[np.ndarray] = []
    metadata: List[WindowMetadata] = []

    for start, end in indices:
        segment = df_num.iloc[start:end]
        row_feats: List[float] = []

        for col in CHANNEL_COLUMNS:
            x = segment[col].to_numpy(dtype="float64")

            # If all values are NaN, skip this window entirely
            if np.all(~np.isfinite(x)):
                row_feats.extend([0.0] * 8)
                continue

            # Replace remaining NaNs/Infs with the finite mean (or 0 if none)
            finite_mask = np.isfinite(x)
            if not finite_mask.all():
                if finite_mask.any():
                    mean_val = float(np.mean(x[finite_mask]))
                else:
                    mean_val = 0.0
                x[~finite_mask] = mean_val

            # detrend
            x = x - np.mean(x)

            # time-domain stats
            rms = float(np.sqrt(np.mean(x ** 2)))
            std = float(np.std(x))
            p2p = float(np.ptp(x))
            skew = float(stats.skew(x, bias=False))
            kurt = float(stats.kurtosis(x, fisher=True, bias=False))

            # frequency-domain via Welch PSD
            freqs, psd = signal.welch(
                x,
                fs=fs,
                nperseg=min(len(x), 1024),
                noverlap=None,
                detrend="constant",
            )
            total_energy = float(np.trapz(psd, freqs))
            energy_0_100 = _band_energy(freqs, psd, 0.0, 100.0)
            energy_100_500 = _band_energy(freqs, psd, 100.0, 500.0)

            row_feats.extend(
                [
                    rms,
                    std,
                    p2p,
                    skew,
                    kurt,
                    total_energy,
                    energy_0_100,
                    energy_100_500,
                ]
            )

        features.append(np.asarray(row_feats, dtype="float64"))
        metadata.append(
            WindowMetadata(
                source_file=str(segment["__source_file__"].iloc[0])
                if "__source_file__" in segment.columns
                else "",
                start_index=start,
                end_index=end,
            )
        )

    X = np.vstack(features).astype("float64")
    return X, metadata
