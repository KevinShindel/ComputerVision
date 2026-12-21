from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SynchronizationReport:
    camera_frames: int
    first_camera_timestamp: float
    last_camera_timestamp: float
    accelerator_samples: int
    gyroscope_samples: int
    imu_start: float
    imu_end: float
    camera_imu_start_error: float
    camera_imu_end_error: float
    ground_truth_positions: int
    matched_ground_truth_frames: int
    missing_camera_images: int
    duplicate_camera_timestamps: int


class DatasetSynchronizer:
    """Utilities for timestamp-based synchronization and nearest-sample lookup."""

    @staticmethod
    def validate_timestamps(timestamps: np.ndarray, name: str) -> np.ndarray:
        timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if timestamps.size == 0:
            raise ValueError(f"{name} contains no timestamps")
        if not np.all(np.isfinite(timestamps)):
            raise ValueError(f"{name} contains non-finite timestamps")
        if np.any(np.diff(timestamps) < 0.0):
            raise ValueError(f"{name} timestamps are not sorted")
        return timestamps

    @staticmethod
    def duplicate_count(timestamps: np.ndarray) -> int:
        timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if timestamps.size < 2:
            return 0
        return int(np.count_nonzero(np.diff(timestamps) == 0.0))

    @staticmethod
    def nearest_indices(
        source_timestamps: np.ndarray, target_timestamps: np.ndarray
    ) -> np.ndarray:
        source = DatasetSynchronizer.validate_timestamps(
            source_timestamps, "source timestamps"
        )
        target = np.asarray(target_timestamps, dtype=np.float64).reshape(-1)
        if target.size == 0:
            return np.empty(0, dtype=np.int64)
        if not np.all(np.isfinite(target)):
            raise ValueError("target timestamps contain non-finite values")

        # Find the indices of the closest source timestamps to each target timestamp
        idxs = np.searchsorted(source, target, side="left")
        idxs = np.clip(idxs, 0, source.size - 1)

        # For each target, check if the previous index is closer
        mask = (idxs > 0) & (
            np.abs(target - source[idxs - 1]) <= np.abs(source[idxs] - target)
        )
        idxs[mask] -= 1

        return idxs

    @staticmethod
    def nearest_interpolation_errors(
        source_timestamps: np.ndarray, target_timestamps: np.ndarray
    ) -> np.ndarray:
        source = np.asarray(source_timestamps, dtype=np.float64).reshape(-1)
        target = np.asarray(target_timestamps, dtype=np.float64).reshape(-1)
        indices = DatasetSynchronizer.nearest_indices(source, target)
        if indices.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.abs(source[indices] - target)
