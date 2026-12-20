from __future__ import annotations

import cv2
import numpy as np

from src.dataset.models import IMUData, IMUPreintegration


class IMUPreintegrator:
    """
    IMU preintegrator for raw accelerometer and gyroscope measurements.

    Baseline assumptions:
    - accelerometer contains gravity and is NOT gravity-corrected here;
    - no accelerometer / gyroscope bias correction;
    - timestamps are irregular and actual dt is always used;
    - rotation is integrated on SO(3);
    - velocity and position increments are expressed in the
      initial IMU/body frame of the integration interval.

    This module intentionally does not perform VIO fusion.
    """

    def __init__(
        self,
        accelerometer: IMUData,
        gyroscope: IMUData,
    ):
        self.accelerometer = accelerometer
        self.gyroscope = gyroscope

        self._validate_input()

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def integrate(
        self,
        start_timestamp: float,
        end_timestamp: float,
    ) -> IMUPreintegration:
        """
        Integrate IMU measurements over [start_timestamp, end_timestamp].

        No extrapolation is performed.

        The requested interval must be completely covered by both
        accelerometer and gyroscope streams.
        """

        start_timestamp = float(start_timestamp)
        end_timestamp = float(end_timestamp)

        if end_timestamp <= start_timestamp:
            raise ValueError(
                "end_timestamp must be greater than start_timestamp"
            )

        self._check_coverage(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        timestamps, accel_values, gyro_values = self._build_common_grid(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        delta_time = end_timestamp - start_timestamp

        delta_rotation = np.eye(3, dtype=np.float64)
        delta_velocity = np.zeros(3, dtype=np.float64)
        delta_position = np.zeros(3, dtype=np.float64)

        # Number of actual source samples participating in the interval.
        accel_samples = self._count_samples(
            self.accelerometer.timestamps,
            start_timestamp,
            end_timestamp,
        )

        gyro_samples = self._count_samples(
            self.gyroscope.timestamps,
            start_timestamp,
            end_timestamp,
        )

        for k in range(len(timestamps) - 1):
            t0 = timestamps[k]
            t1 = timestamps[k + 1]

            dt = float(t1 - t0)

            if dt <= 0.0:
                raise RuntimeError(
                    "Common IMU timestamp grid is not strictly increasing"
                )

            # Midpoint measurements.
            accel_mid = 0.5 * (
                accel_values[k] + accel_values[k + 1]
            )

            gyro_mid = 0.5 * (
                gyro_values[k] + gyro_values[k + 1]
            )

            # ----------------------------------------------------------
            # 1. Rotation increment
            # ----------------------------------------------------------

            dtheta = gyro_mid * dt

            dR = self._so3_exp(dtheta)

            # Current convention:
            #
            #   delta_rotation
            #
            # maps vectors from the current local IMU frame
            # into the initial IMU frame.
            #
            # Therefore:
            #
            #   R_new = R_old @ Exp(dtheta)
            #
            delta_rotation = delta_rotation @ dR

            # ----------------------------------------------------------
            # 2. Acceleration in initial frame
            # ----------------------------------------------------------

            accel_initial = delta_rotation @ accel_mid

            # ----------------------------------------------------------
            # 3. Position / velocity integration
            # ----------------------------------------------------------

            delta_position += (
                delta_velocity * dt
                + 0.5 * accel_initial * dt * dt
            )

            delta_velocity += accel_initial * dt

        return IMUPreintegration(
            delta_rotation=delta_rotation,
            delta_velocity=delta_velocity,
            delta_position=delta_position,
            delta_time=delta_time,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            accel_samples=accel_samples,
            gyro_samples=gyro_samples,
        )

    # ------------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------------

    def _validate_input(self) -> None:
        """Validate raw IMU arrays before integration."""

        self._validate_stream(
            self.accelerometer,
            name="accelerometer",
        )

        self._validate_stream(
            self.gyroscope,
            name="gyroscope",
        )

    @staticmethod
    def _validate_stream(
        imu_data: IMUData,
        name: str,
    ) -> None:
        timestamps = np.asarray(
            imu_data.timestamps,
            dtype=np.float64,
        )

        values = np.asarray(
            imu_data.values,
            dtype=np.float64,
        )

        if timestamps.ndim != 1:
            raise ValueError(
                f"{name}.timestamps must be 1D"
            )

        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(
                f"{name}.values must have shape (N, 3)"
            )

        if len(timestamps) != len(values):
            raise ValueError(
                f"{name}: timestamp/value length mismatch"
            )

        if len(timestamps) < 2:
            raise ValueError(
                f"{name}: at least two samples are required"
            )

        if not np.all(np.isfinite(timestamps)):
            raise ValueError(
                f"{name}: timestamps contain non-finite values"
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{name}: values contain non-finite values"
            )

        dt = np.diff(timestamps)

        if np.any(dt <= 0.0):
            raise ValueError(
                f"{name}: timestamps must be strictly increasing"
            )

    def _check_coverage(
        self,
        start_timestamp: float,
        end_timestamp: float,
    ) -> None:
        """Ensure both IMU streams fully cover the requested interval."""

        accel_start = float(self.accelerometer.timestamps[0])
        accel_end = float(self.accelerometer.timestamps[-1])

        gyro_start = float(self.gyroscope.timestamps[0])
        gyro_end = float(self.gyroscope.timestamps[-1])

        if start_timestamp < accel_start or end_timestamp > accel_end:
            raise ValueError(
                "Requested interval is outside accelerometer coverage: "
                f"[{start_timestamp:.6f}, {end_timestamp:.6f}] vs "
                f"[{accel_start:.6f}, {accel_end:.6f}]"
            )

        if start_timestamp < gyro_start or end_timestamp > gyro_end:
            raise ValueError(
                "Requested interval is outside gyroscope coverage: "
                f"[{start_timestamp:.6f}, {end_timestamp:.6f}] vs "
                f"[{gyro_start:.6f}, {gyro_end:.6f}]"
            )

    # ------------------------------------------------------------------
    # COMMON TIME GRID
    # ------------------------------------------------------------------

    def _build_common_grid(
        self,
        start_timestamp: float,
        end_timestamp: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build a common timestamp grid for accelerometer and gyroscope.

        Grid contains:
        - interval start;
        - all accel timestamps inside interval;
        - all gyro timestamps inside interval;
        - interval end.

        Values for both sensors are linearly interpolated on this grid.
        """

        accel_t = np.asarray(
            self.accelerometer.timestamps,
            dtype=np.float64,
        )

        accel_v = np.asarray(
            self.accelerometer.values,
            dtype=np.float64,
        )

        gyro_t = np.asarray(
            self.gyroscope.timestamps,
            dtype=np.float64,
        )

        gyro_v = np.asarray(
            self.gyroscope.values,
            dtype=np.float64,
        )

        accel_inside = accel_t[
            (accel_t > start_timestamp)
            & (accel_t < end_timestamp)
        ]

        gyro_inside = gyro_t[
            (gyro_t > start_timestamp)
            & (gyro_t < end_timestamp)
        ]

        timestamps = np.unique(
            np.concatenate(
                [
                    np.array(
                        [start_timestamp, end_timestamp],
                        dtype=np.float64,
                    ),
                    accel_inside,
                    gyro_inside,
                ]
            )
        )

        accel_interp = np.column_stack(
            [
                np.interp(
                    timestamps,
                    accel_t,
                    accel_v[:, axis],
                )
                for axis in range(3)
            ]
        )

        gyro_interp = np.column_stack(
            [
                np.interp(
                    timestamps,
                    gyro_t,
                    gyro_v[:, axis],
                )
                for axis in range(3)
            ]
        )

        return timestamps, accel_interp, gyro_interp

    @staticmethod
    def _count_samples(
        timestamps: np.ndarray,
        start_timestamp: float,
        end_timestamp: float,
    ) -> int:
        mask = (
            (timestamps >= start_timestamp)
            & (timestamps <= end_timestamp)
        )

        return int(np.count_nonzero(mask))

    # ------------------------------------------------------------------
    # SO(3)
    # ------------------------------------------------------------------

    @staticmethod
    def _so3_exp(rotation_vector: np.ndarray) -> np.ndarray:
        """
        Exponential map from so(3) to SO(3).

        rotation_vector:
            axis * angle, in radians.
        """

        rotation_vector = np.asarray(
            rotation_vector,
            dtype=np.float64,
        ).reshape(3)

        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector.reshape(3, 1)
        )

        return rotation_matrix.astype(np.float64)