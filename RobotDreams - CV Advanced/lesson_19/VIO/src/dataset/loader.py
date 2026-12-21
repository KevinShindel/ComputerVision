from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from src.dataset.models import (
    TIMESTAMP_SCALE,
    CameraCalibration,
    CameraFrame,
    IMUData,
    PoseData,
)
from src.dataset.synchronizer import DatasetSynchronizer, SynchronizationReport


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the configured Zurich dataset directory is missing."""


class ZurichMAVDataset:

    def __init__(self, root: str | Path):
        self.root = Path(root)

        self.log_path = self.root / "Log Files"
        self.image_path = self.root / "MAV Images"

        if not self.root.exists():
            raise DatasetNotFoundError(
                f"Dataset directory does not exist: {self.root}\n"
                "Download the demo dataset by running:\n"
                "  python fetch_data.py demo"
            )

        if not self.log_path.exists():
            raise FileNotFoundError(f"Log directory does not exist: {self.log_path}")

        if not self.image_path.exists():
            raise FileNotFoundError(
                f"MAV Images directory does not exist: {self.image_path}"
            )

        self._image_paths_cache: tuple[Path, ...] | None = None

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def load_calibration(self) -> CameraCalibration:
        path = self.root / "calibration_data.npz"

        if not path.exists():
            raise FileNotFoundError(path)

        data = np.load(path)

        return CameraCalibration(
            intrinsic_matrix=data["intrinsic_matrix"],
            distortion_coefficients=data["distCoeff"],
        )

    # ------------------------------------------------------------------
    # Accelerometer
    # ------------------------------------------------------------------

    def load_accelerometer(self) -> IMUData:
        path = self.log_path / "RawAccel.csv"

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()  # Strip whitespace from column names

        timestamps = df["Timpstemp"].to_numpy(dtype=np.float64) * TIMESTAMP_SCALE

        values = df[["x", "y", "z"]].to_numpy(dtype=np.float64)

        return IMUData(
            timestamps=timestamps,
            values=values,
        )

    # ------------------------------------------------------------------
    # Gyroscope
    # ------------------------------------------------------------------

    def load_gyroscope(self) -> IMUData:
        path = self.log_path / "RawGyro.csv"

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()  # Strip whitespace from column names

        timestamps = df["Timpstemp"].to_numpy(dtype=np.float64) * TIMESTAMP_SCALE

        values = df[["x", "y", "z"]].to_numpy(dtype=np.float64)

        return IMUData(
            timestamps=timestamps,
            values=values,
        )

    def load_ground_truth_agl(self) -> pd.DataFrame:
        gt_path = self.log_path / "GroundTruthAGL.csv"

        if not gt_path.exists():
            raise FileNotFoundError(f"Ground Truth file not found:\n{gt_path}")

        gt_df = pd.read_csv(gt_path)

        # Normalize column names.
        gt_df.columns = gt_df.columns.str.strip()

        required_columns = [
            "imgid",
            "x_gt",
            "y_gt",
            "z_gt",
        ]

        missing_columns = [
            column for column in required_columns if column not in gt_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Ground Truth is missing required columns: {missing_columns}"
            )

        # Normalize the required columns to predictable dtypes.
        gt_df["imgid"] = gt_df["imgid"].astype(int)

        for column in ["x_gt", "y_gt", "z_gt"]:
            gt_df[column] = gt_df[column].astype(float)

        return gt_df

    # ------------------------------------------------------------------
    # Reference pose
    # ------------------------------------------------------------------

    def load_pose(self) -> PoseData:
        path = self.log_path / "OnboardPose.csv"

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()  # Strip whitespace from column names

        timestamps = df["Timpstemp"].to_numpy(dtype=np.float64) * TIMESTAMP_SCALE

        orientation = df[
            [
                "Attitude_w",
                "Attitude_x",
                "Attitude_y",
                "Attitude_z",
            ]
        ].to_numpy(dtype=np.float64)

        velocity = df[
            [
                "Vel_x",
                "Vel_y",
                "Vel_z",
            ]
        ].to_numpy(dtype=np.float64)

        angular_velocity = df[
            [
                "Omega_x",
                "Omega_y",
                "Omega_z",
            ]
        ].to_numpy(dtype=np.float64)

        acceleration = df[
            [
                "Accel_x",
                "Accel_y",
                "Accel_z",
            ]
        ].to_numpy(dtype=np.float64)

        return PoseData(
            timestamps=timestamps,
            orientation=orientation,
            velocity=velocity,
            angular_velocity=angular_velocity,
            acceleration=acceleration,
        )

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------

    def get_image_paths(self) -> list[Path]:
        if self._image_paths_cache is None:
            self._image_paths_cache = tuple(sorted(self.image_path.glob("*.jpg")))
        return list(self._image_paths_cache)

    def get_image(self, index: int) -> np.ndarray:

        image_paths = self.get_image_paths()

        if index < 0 or index >= len(image_paths):
            raise IndexError(
                f"Image index {index} out of range " f"[0, {len(image_paths) - 1}]"
            )

        return self.get_image_from_path(image_paths[index])

    def get_image_from_path(self, image_path: str | Path) -> np.ndarray:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise OSError(f"Could not read image: {image_path}")

        return image

    # ------------------------------------------------------------------
    # Dataset information
    # ------------------------------------------------------------------

    def num_images(self) -> int:
        return len(self.get_image_paths())

    def __repr__(self) -> str:
        return (
            f"ZurichMAVDataset(" f"root='{self.root}', " f"images={self.num_images()})"
        )

    def load_camera_frames(self, strict: bool = False) -> list[CameraFrame]:
        gps_path = self.log_path / "OnboardGPS.csv"

        df = pd.read_csv(gps_path)

        # Remove whitespace from CSV column names.
        df.columns = df.columns.str.strip()

        required = {"Timpstemp", "imgid"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"OnboardGPS.csv missing columns: {sorted(missing)}")

        frames = []
        missing_images = []
        seen_image_ids = set()

        for _, row in df.iterrows():
            image_id = int(row["imgid"])

            image_path = self.image_path / f"{image_id:05d}.jpg"

            if not image_path.exists():
                missing_images.append(image_id)
                continue

            if image_id in seen_image_ids:
                if strict:
                    raise ValueError(
                        f"Duplicate camera image ID in GPS data: {image_id}"
                    )
                continue

            seen_image_ids.add(image_id)
            frames.append(
                CameraFrame(
                    timestamp=float(row["Timpstemp"]) * TIMESTAMP_SCALE,
                    image_id=image_id,
                    image_path=image_path,
                )
            )

        frames.sort(key=lambda frame: frame.timestamp)

        timestamps = np.array([frame.timestamp for frame in frames], dtype=np.float64)
        if timestamps.size:
            DatasetSynchronizer.validate_timestamps(timestamps, "camera timestamps")

        if strict and missing_images:
            raise FileNotFoundError(
                f"Missing camera images for GPS rows: {missing_images[:10]}"
            )

        return frames

    # ------------------------------------------------------------------
    # Synchronization and validation
    # ------------------------------------------------------------------

    def load_onboard_gps(self) -> pd.DataFrame:
        """Load onboard GPS; these values are estimates, not evaluation ground truth."""
        path = self.log_path / "OnboardGPS.csv"
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        required = {"Timpstemp", "imgid", "lat", "lon", "alt"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"OnboardGPS.csv missing columns: {sorted(missing)}")

        df["timestamp"] = df["Timpstemp"].to_numpy(dtype=np.float64) * TIMESTAMP_SCALE
        df["imgid"] = df["imgid"].astype(int)
        return df

    def load_ground_truth_by_image_id(self) -> pd.DataFrame:
        """Load evaluation ground truth keyed by image ID. No onboard GPS is blended in."""
        return self.load_ground_truth_agl()

    def synchronize_ground_truth_to_frames(
        self,
        camera_frames: list[CameraFrame] | None = None,
        tolerance_seconds: float = 0.0,
    ) -> pd.DataFrame:
        """
        Match sparse image-based ground truth to camera frames by exact imgid.

        When an image ID is absent, no row is fabricated. With tolerance_seconds
        > 0, an exact match must still exist; this parameter is retained for
        callers and documented but timestamp-nearest matching is intentionally
        not used for image-ID ground truth.
        """
        if tolerance_seconds < 0.0:
            raise ValueError("tolerance_seconds must be non-negative")

        if camera_frames is None:
            camera_frames = self.load_camera_frames()

        gt = self.load_ground_truth_by_image_id()
        camera_ids = {
            int(frame.image_id): float(frame.timestamp) for frame in camera_frames
        }
        matched = gt[gt["imgid"].isin(camera_ids.keys())].copy()
        matched["camera_timestamp"] = matched["imgid"].map(camera_ids)
        matched = matched.sort_values("imgid").reset_index(drop=True)
        return matched

    def load_ground_truth_agm(self) -> pd.DataFrame:
        path = self.log_path / "GroundTruthAGM.csv"
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        required = {"Timpstemp", "imgid", "svid_1", "svid_2", "svid_3"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"GroundTruthAGM.csv missing columns: {sorted(missing)}")

        df = df[["Timpstemp", "imgid", "svid_1", "svid_2", "svid_3"]].copy()
        df["timestamp"] = df["Timpstemp"].to_numpy(dtype=np.float64) * TIMESTAMP_SCALE
        df["imgid"] = df["imgid"].astype(int)
        return df

    def validate_dataset(self) -> SynchronizationReport:
        camera_frames = self.load_camera_frames()
        accelerator = self.load_accelerometer()
        gyroscope = self.load_gyroscope()
        gt = self.load_ground_truth_agl()

        calibration = self.load_calibration()
        if calibration.intrinsic_matrix.shape != (3, 3):
            raise ValueError("Camera intrinsic matrix must have shape (3, 3)")
        if not np.all(np.isfinite(calibration.intrinsic_matrix)):
            raise ValueError("Camera intrinsic matrix contains non-finite values")

        gt_numeric = gt[["x_gt", "y_gt", "z_gt"]].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(gt_numeric)):
            raise ValueError("Ground-truth position values contain non-finite samples")

        camera_timestamps = DatasetSynchronizer.validate_timestamps(
            np.array([frame.timestamp for frame in camera_frames], dtype=np.float64),
            "camera timestamps",
        )
        accel_timestamps = DatasetSynchronizer.validate_timestamps(
            accelerator.timestamps, "accelerometer timestamps"
        )
        gyro_timestamps = DatasetSynchronizer.validate_timestamps(
            gyroscope.timestamps, "gyroscope timestamps"
        )

        if accel_timestamps.size != accelerator.values.shape[0]:
            raise ValueError("Accelerometer timestamp/value count mismatch")
        if gyro_timestamps.size != gyroscope.values.shape[0]:
            raise ValueError("Gyroscope timestamp/value count mismatch")
        if not np.all(np.isfinite(accelerator.values)):
            raise ValueError("Accelerometer values contain non-finite samples")
        if not np.all(np.isfinite(gyroscope.values)):
            raise ValueError("Gyroscope values contain non-finite samples")

        gps = self.load_onboard_gps()
        gps_ids = set(gps["imgid"].astype(int).tolist())
        missing_camera_images = sum(
            1
            for frame_id in gps_ids
            if not (self.image_path / f"{frame_id:05d}.jpg").exists()
        )

        matched_gt = self.synchronize_ground_truth_to_frames(camera_frames)

        return SynchronizationReport(
            camera_frames=len(camera_frames),
            first_camera_timestamp=float(camera_timestamps[0]),
            last_camera_timestamp=float(camera_timestamps[-1]),
            accelerator_samples=len(accel_timestamps),
            gyroscope_samples=len(gyro_timestamps),
            imu_start=min(float(accel_timestamps[0]), float(gyro_timestamps[0])),
            imu_end=max(float(accel_timestamps[-1]), float(gyro_timestamps[-1])),
            camera_imu_start_error=float(
                abs(camera_timestamps[0] - accel_timestamps[0])
            ),
            camera_imu_end_error=float(
                abs(camera_timestamps[-1] - accel_timestamps[-1])
            ),
            ground_truth_positions=len(gt),
            matched_ground_truth_frames=len(matched_gt),
            missing_camera_images=missing_camera_images,
            duplicate_camera_timestamps=DatasetSynchronizer.duplicate_count(
                camera_timestamps
            ),
        )

    def validate_camera_frame_coverage(
        self,
        camera_frames: list[CameraFrame] | None = None,
    ) -> dict:
        if camera_frames is None:
            camera_frames = self.load_camera_frames()

        timestamps = np.array(
            [frame.timestamp for frame in camera_frames], dtype=np.float64
        )
        timestamps = DatasetSynchronizer.validate_timestamps(
            timestamps, "camera timestamps"
        )

        accelerator = self.load_accelerometer()
        gyroscope = self.load_gyroscope()
        accel_coverage = (
            timestamps[0] >= accelerator.timestamps[0]
            and timestamps[-1] <= accelerator.timestamps[-1]
        )
        gyro_coverage = (
            timestamps[0] >= gyroscope.timestamps[0]
            and timestamps[-1] <= gyroscope.timestamps[-1]
        )

        missing_between_frames = 0
        for frame in camera_frames:
            path = Path(frame.image_path)
            if not path.exists():
                missing_between_frames += 1

        return {
            "camera_count": len(camera_frames),
            "first_timestamp": float(timestamps[0]),
            "last_timestamp": float(timestamps[-1]),
            "accelerometer_full_coverage": accel_coverage,
            "gyroscope_full_coverage": gyro_coverage,
            "missing_camera_images": missing_between_frames,
            "duplicate_timestamps": DatasetSynchronizer.duplicate_count(timestamps),
        }
