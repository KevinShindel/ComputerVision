from __future__ import annotations

import cv2
import numpy as np

from src.dataset.models import IMUData, IMUPreintegration


class BiasAwareIMUPreintegrator:
    """
    Bias-aware IMU preintegration.

    Measurements are corrected as:

        omega_corrected = omega_measured - gyro_bias
        accel_corrected = accel_measured - accel_bias

    The resulting increments are expressed in the initial IMU frame
    of the integration interval.

    Biases are assumed constant over one integration interval.
    """

    def __init__(
        self,
        accelerometer: IMUData,
        gyroscope: IMUData,
    ):
        self.accelerometer = accelerometer
        self.gyroscope = gyroscope
        self._validate_input()

    def integrate(
        self,
        start_timestamp: float,
        end_timestamp: float,
        accelerometer_bias: np.ndarray | None = None,
        gyroscope_bias: np.ndarray | None = None,
    ) -> IMUPreintegration:

        start_timestamp = float(start_timestamp)
        end_timestamp = float(end_timestamp)

        if end_timestamp <= start_timestamp:
            raise ValueError(
                "end_timestamp must be greater than start_timestamp"
            )

        ba = np.zeros(3, dtype=np.float64) if accelerometer_bias is None \
            else np.asarray(accelerometer_bias, dtype=np.float64)

        bg = np.zeros(3, dtype=np.float64) if gyroscope_bias is None \
            else np.asarray(gyroscope_bias, dtype=np.float64)

        if ba.shape != (3,):
            raise ValueError("accelerometer_bias must have shape (3,)")

        if bg.shape != (3,):
            raise ValueError("gyroscope_bias must have shape (3,)")

        self._check_coverage(
            start_timestamp,
            end_timestamp,
        )

        (
            timestamps,
            accel_values,
            gyro_values,
        ) = self._build_common_grid(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        delta_rotation = np.eye(3, dtype=np.float64)
        delta_velocity = np.zeros(3, dtype=np.float64)
        delta_position = np.zeros(3, dtype=np.float64)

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

            accel_mid = 0.5 * (
                accel_values[k] +
                accel_values[k + 1]
            )

            gyro_mid = 0.5 * (
                gyro_values[k] +
                gyro_values[k + 1]
            )

            # ------------------------------------------------------------------
            # Bias correction
            # ------------------------------------------------------------------

            accel_corrected = accel_mid - ba
            gyro_corrected = gyro_mid - bg

            # ------------------------------------------------------------------
            # Rotation increment
            # ------------------------------------------------------------------

            dtheta = gyro_corrected * dt
            dR = self._so3_exp(dtheta)

            delta_rotation = delta_rotation @ dR

            # ------------------------------------------------------------------
            # Acceleration expressed in initial frame
            # ------------------------------------------------------------------

            accel_initial = (
                delta_rotation @ accel_corrected
            )

            # ------------------------------------------------------------------
            # Position / velocity integration
            # ------------------------------------------------------------------

            delta_position += (
                delta_velocity * dt
                + 0.5 * accel_initial * dt * dt
            )

            delta_velocity += (
                accel_initial * dt
            )

        return IMUPreintegration(
            delta_rotation=delta_rotation,
            delta_velocity=delta_velocity,
            delta_position=delta_position,
            delta_time=end_timestamp - start_timestamp,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            accel_samples=accel_samples,
            gyro_samples=gyro_samples,
        )

    # ==============================================================================================
    # SO(3)
    # ==============================================================================================

    @staticmethod
    def _so3_exp(rotation_vector: np.ndarray) -> np.ndarray:

        rotation_vector = np.asarray(
            rotation_vector,
            dtype=np.float64,
        )

        R, _ = cv2.Rodrigues(
            rotation_vector.reshape(3, 1)
        )

        return R

    # ==============================================================================================
    # Validation / interpolation helpers
    # ==============================================================================================

    def _validate_input(self):

        for timestamps, values, name in (
            (self.accelerometer.timestamps, self.accelerometer.values, "Accelerometer"),
            (self.gyroscope.timestamps, self.gyroscope.values, "Gyroscope"),
        ):
            timestamps = np.asarray(timestamps, dtype=np.float64)
            values = np.asarray(values, dtype=np.float64)
            if timestamps.ndim != 1:
                raise ValueError(f"{name} timestamps must be 1D")
            if timestamps.size == 0:
                raise ValueError(f"{name} timestamps are empty")
            if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values")
            if np.any(np.diff(timestamps) < 0.0):
                raise ValueError(f"{name} timestamps must be sorted")

        if self.accelerometer.timestamps.ndim != 1:
            raise ValueError(
                "Accelerometer timestamps must be 1D"
            )

        if self.gyroscope.timestamps.ndim != 1:
            raise ValueError(
                "Gyroscope timestamps must be 1D"
            )

        if self.accelerometer.values.shape[1] != 3:
            raise ValueError(
                "Accelerometer values must have shape (N, 3)"
            )

        if self.gyroscope.values.shape[1] != 3:
            raise ValueError(
                "Gyroscope values must have shape (N, 3)"
            )

    def _check_coverage(
        self,
        start_timestamp: float,
        end_timestamp: float,
    ):

        if (
            start_timestamp < self.accelerometer.timestamps[0]
            or
            end_timestamp > self.accelerometer.timestamps[-1]
        ):
            raise ValueError(
                "Accelerometer does not cover requested interval"
            )

        if (
            start_timestamp < self.gyroscope.timestamps[0]
            or
            end_timestamp > self.gyroscope.timestamps[-1]
        ):
            raise ValueError(
                "Gyroscope does not cover requested interval"
            )

    def _build_common_grid(
        self,
        start_timestamp: float,
        end_timestamp: float,
    ):

        accel_mask = (
            (self.accelerometer.timestamps > start_timestamp)
            &
            (self.accelerometer.timestamps < end_timestamp)
        )

        gyro_mask = (
            (self.gyroscope.timestamps > start_timestamp)
            &
            (self.gyroscope.timestamps < end_timestamp)
        )

        timestamps = np.unique(
            np.concatenate([
                np.array([
                    start_timestamp,
                    end_timestamp,
                ]),
                self.accelerometer.timestamps[accel_mask],
                self.gyroscope.timestamps[gyro_mask],
            ])
        )

        accel_values = np.column_stack([
            np.interp(
                timestamps,
                self.accelerometer.timestamps,
                self.accelerometer.values[:, axis],
            )
            for axis in range(3)
        ])

        gyro_values = np.column_stack([
            np.interp(
                timestamps,
                self.gyroscope.timestamps,
                self.gyroscope.values[:, axis],
            )
            for axis in range(3)
        ])

        return timestamps, accel_values, gyro_values

    @staticmethod
    def _count_samples(
            timestamps: np.ndarray,
            start_timestamp: float,
            end_timestamp: float,
    ) -> int:
        timestamps = np.asarray(timestamps, dtype=np.float64)
        left = int(np.searchsorted(timestamps, start_timestamp, side="left"))
        right = int(np.searchsorted(timestamps, end_timestamp, side="right"))
        return right - left