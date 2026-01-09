from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from config import NORMAL_DIR, FAULTS_DIR
from validation import ValidationResult, validate_data
from logging_utils import log_data_validation


@dataclass(frozen=True)
class LoadedDataSummary:
    normal_shape: Tuple[int, int]
    normal_columns: List[str]
    fault_shapes: Dict[str, Tuple[int, int]]
    fault_columns: Dict[str, List[str]]


class EnhancedDataLoader:
    """
    Robust loader for CBPM vibration CSV data.

    - Baseline (normal): Normal directory under the chosen data root.
    - Fault / anomalous: All subdirectories under the chosen faults root.
    - Adds `__source_file__` to trace origin of each row.
    """

    def __init__(
        self,
        normal_dir: Path | None = None,
        faults_dir: Path | None = None,
        data_root: Path | None = None,
    ) -> None:
        """
        Parameters
        ----------
        normal_dir:
            Path to the normal-data directory. If None, it is derived from
            data_root or NORMAL_DIR from config.
        faults_dir:
            Path whose subdirectories contain fault CSVs. If None, it is
            derived from data_root or FAULTS_DIR from config.
        data_root:
            Optional root folder for a dataset (e.g. data_day1, data_day2).
            If provided, normal_dir and faults_dir are derived from it unless
            explicitly passed.
        """
        # Base root: either explicit data_root or the parent of NORMAL_DIR
        if data_root is not None:
            base_root = Path(data_root)
        else:
            # Backwards-compatible: use config paths as before
            base_root = NORMAL_DIR.parent

        # Normal directory: explicit > derived from data_root > config.NORMAL_DIR
        if normal_dir is not None:
            self._normal_dir = Path(normal_dir)
        else:
            # If data_root is given, expect a "Normal" folder under it
            if data_root is not None:
                self._normal_dir = base_root / Path(NORMAL_DIR.name)
            else:
                self._normal_dir = NORMAL_DIR

        # Faults directory: explicit > derived from data_root > config.FAULTS_DIR
        if faults_dir is not None:
            self._faults_dir = Path(faults_dir)
        else:
            if data_root is not None:
                # By convention, all fault folders live directly under the root
                self._faults_dir = base_root
            else:
                self._faults_dir = FAULTS_DIR

        self._normal_data: pd.DataFrame | None = None
        self._abnormal_data: Dict[str, pd.DataFrame] = {}

    # ------------- internal helpers -------------

    @staticmethod
    def _find_csv_recursive(directory: Path) -> List[Path]:
        if not directory.exists():
            return []
        return sorted(directory.rglob("*.csv"))

    @staticmethod
    def _read_csv_safely(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        df["__source_file__"] = path.name
        return df

    # ------------- public API -------------

    def load_normal(self) -> pd.DataFrame:
        """
        Load and validate all normal CSV files, concatenating into a single DataFrame.

        Files that fail hard validation (missing required columns, bad time axis, etc.)
        are skipped and logged. If all files fail validation, an error is raised.
        """
        csv_files = self._find_csv_recursive(self._normal_dir)
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in normal dir: {self._normal_dir}")

        frames: List[pd.DataFrame] = []

        for p in csv_files:
            df = self._read_csv_safely(p)

            result: ValidationResult = validate_data(
                df,
                file_name=p.name,
                dataset_name=self._normal_dir.name,
                time_column="Time",
                required_columns=[
                    "Time",
                    "DEV (mm/s)",
                    "DE H (mm/s)",
                    "DE A (mm/s)",
                    "NDE V (mm/s)",
                    "NDE H (mm/s)",
                    "NDE A (mm/s)",
                ],
                expected_dt=0.1,
                dt_tolerance=0.02,
            )

            log_data_validation(
                {
                    "dataset": "NORMAL",
                    "dataset_dir": str(self._normal_dir),
                    "file": p.name,
                    "status": result.status,
                    "issues": result.issues,
                    **result.stats,
                }
            )

            if result.status == "error":
                # Skip this file entirely; it is not suitable for prediction.
                continue

            frames.append(df)

        if not frames:
            raise RuntimeError(f"All normal CSVs failed validation in dir: {self._normal_dir}")

        self._normal_data = pd.concat(frames, ignore_index=True)
        return self._normal_data

    def load_faults(self) -> Dict[str, pd.DataFrame]:
        """
        Load and validate all fault CSV files, grouped by fault subdirectory name.

        Files that fail hard validation are skipped and logged. If no fault files
        pass validation, an error is raised.
        """
        if not self._faults_dir.exists():
            raise FileNotFoundError(f"Faults dir not found: {self._faults_dir}")

        self._abnormal_data.clear()

        for fault_dir in sorted(d for d in self._faults_dir.iterdir() if d.is_dir()):
            # Skip the normal directory itself if it lives under the same root
            if fault_dir.resolve() == self._normal_dir.resolve():
                continue

            fault_name = fault_dir.name
            csv_files = self._find_csv_recursive(fault_dir)
            if not csv_files:
                continue

            fault_frames: List[pd.DataFrame] = []

            for p in csv_files:
                df = self._read_csv_safely(p)

                result: ValidationResult = validate_data(
                    df,
                    file_name=p.name,
                    dataset_name=fault_name,
                    time_column="Time",
                    required_columns=[
                        "Time",
                        "DEV (mm/s)",
                        "DE H (mm/s)",
                        "DE A (mm/s)",
                        "NDE V (mm/s)",
                        "NDE H (mm/s)",
                        "NDE A (mm/s)",
                    ],
                    expected_dt=0.1,
                    dt_tolerance=0.02,
                )

                log_data_validation(
                    {
                        "dataset": fault_name,
                        "dataset_dir": str(fault_dir),
                        "file": p.name,
                        "status": result.status,
                        "issues": result.issues,
                        **result.stats,
                    }
                )

                if result.status == "error":
                    # Skip clearly broken files, but keep others in this fault class.
                    continue

                fault_frames.append(df)

            if fault_frames:
                self._abnormal_data[fault_name] = pd.concat(
                    fault_frames, ignore_index=True
                )

        if not self._abnormal_data:
            raise RuntimeError(f"No fault CSVs passed validation under: {self._faults_dir}")

        return self._abnormal_data

    def summary(self) -> LoadedDataSummary:
        if self._normal_data is None:
            raise RuntimeError("Normal data not loaded yet. Call `load_normal()` first.")

        fault_shapes = {k: v.shape for k, v in self._abnormal_data.items()}
        fault_cols = {k: list(v.columns) for k, v in self._abnormal_data.items()}

        return LoadedDataSummary(
            normal_shape=self._normal_data.shape,
            normal_columns=list(self._normal_data.columns),
            fault_shapes=fault_shapes,
            fault_columns=fault_cols,
        )

    def align(
        self,
    ) -> tuple[pd.DataFrame, Dict[str, pd.DataFrame], List[str]]:
        """
        Align normal and fault DataFrames to have identical columns in the same order.
        """
        if self._normal_data is None:
            raise RuntimeError("Normal data not loaded yet. Call `load_normal()` first.")

        all_columns = set(self._normal_data.columns)
        for df in self._abnormal_data.values():
            all_columns.update(df.columns)

        ordered_cols = sorted(all_columns)

        def _align_df(df: pd.DataFrame) -> pd.DataFrame:
            aligned = df.copy()
            for col in ordered_cols:
                if col not in aligned.columns:
                    aligned[col] = 0.0
            return aligned[ordered_cols]

        aligned_normal = _align_df(self._normal_data)
        aligned_faults = {name: _align_df(df) for name, df in self._abnormal_data.items()}

        return aligned_normal, aligned_faults, ordered_cols
