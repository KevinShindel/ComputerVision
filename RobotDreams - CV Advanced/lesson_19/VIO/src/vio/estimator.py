from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.dataset.models import BiasAwareVIOState, IMUPreintegration


@dataclass
class VIOEstimatorConfig:
    """
    Configuration for the error-state VIO estimator.

    State:
        position
        velocity
        rotation
        accelerometer bias
        gyroscope bias
    """

    gravity: np.ndarray | None = None

    # Process noise.
    accel_noise: float = 0.10
    gyro_noise: float = 0.01

    # Bias random walk.
    accel_bias_noise: float = 0.001
    gyro_bias_noise: float = 0.0005

    # VO measurement noise and outlier handling.
    vo_position_noise: float = 0.05
    vo_rotation_noise_deg: float = 1.0
    vo_position_scale: float = 1.0
    enable_vo_outlier_rejection: bool = True
    position_gate: float = 7.815
    rotation_gate: float = 7.815

    # Camera-to-IMU extrinsic. Identity is the safe course baseline.
    camera_to_imu_rotation: np.ndarray | None = None

    # Initial covariance.
    initial_position_sigma: float = 0.10
    initial_velocity_sigma: float = 0.50
    initial_rotation_sigma_deg: float = 5.0
    initial_accel_bias_sigma: float = 0.10
    initial_gyro_bias_sigma: float = 0.05


class FullVIOEstimator:
    """
    Error-state VIO estimator.

    Nominal state:

        p  : position
        v  : velocity
        R  : body/IMU -> world rotation
        ba : accelerometer bias
        bg : gyroscope bias

    The estimator performs:

        IMU propagation
            +
        VO pose correction

    The implementation uses a 15-dimensional error state:

        dx = [dp, dv, dtheta, dba, dbg]

    where dtheta is a small-angle rotation error.
    """

    ERROR_STATE_SIZE = 15

    def __init__(
        self,
        config: VIOEstimatorConfig | None = None,
    ):
        self.config = (
            VIOEstimatorConfig()
            if config is None
            else config
        )

        self.gravity = (
            np.array(
                [0.0, 0.0, 9.80665],
                dtype=np.float64,
            )
            if self.config.gravity is None
            else np.asarray(
                self.config.gravity,
                dtype=np.float64,
            )
        )

        if self.gravity.shape != (3,):
            raise ValueError("gravity must have shape (3,)")

        self.state: BiasAwareVIOState | None = None

        self.covariance = np.zeros(
            (self.ERROR_STATE_SIZE, self.ERROR_STATE_SIZE),
            dtype=np.float64,
        )

        if self.config.vo_position_scale <= 0.0:
            raise ValueError("vo_position_scale must be positive")

        if self.config.camera_to_imu_rotation is None:
            self.camera_to_imu_rotation = np.eye(3, dtype=np.float64)
        else:
            self.camera_to_imu_rotation = np.asarray(
                self.config.camera_to_imu_rotation,
                dtype=np.float64,
            ).copy()
            if self.camera_to_imu_rotation.shape != (3, 3):
                raise ValueError("camera_to_imu_rotation must have shape (3, 3)")

        self.last_update_accepted = True
        self.last_update_mahalanobis = 0.0

        self.initialized = False

    # ==============================================================================================
    # Initialization
    # ==============================================================================================

    def initialize(
        self,
        timestamp: float,
        position: np.ndarray,
        velocity: np.ndarray,
        rotation: np.ndarray,
        accelerometer_bias: np.ndarray | None = None,
        gyroscope_bias: np.ndarray | None = None,
    ):
        position = np.asarray(position, dtype=np.float64)
        velocity = np.asarray(velocity, dtype=np.float64)
        rotation = np.asarray(rotation, dtype=np.float64)

        ba = (
            np.zeros(3, dtype=np.float64)
            if accelerometer_bias is None
            else np.asarray(
                accelerometer_bias,
                dtype=np.float64,
            )
        )

        bg = (
            np.zeros(3, dtype=np.float64)
            if gyroscope_bias is None
            else np.asarray(
                gyroscope_bias,
                dtype=np.float64,
            )
        )

        if position.shape != (3,):
            raise ValueError("position must have shape (3,)")

        if velocity.shape != (3,):
            raise ValueError("velocity must have shape (3,)")

        if rotation.shape != (3, 3):
            raise ValueError("rotation must have shape (3,3)")

        if ba.shape != (3,):
            raise ValueError(
                "accelerometer_bias must have shape (3,)"
            )

        if bg.shape != (3,):
            raise ValueError(
                "gyroscope_bias must have shape (3,)"
            )

        self.state = BiasAwareVIOState(
            timestamp=float(timestamp),
            position=position.copy(),
            velocity=velocity.copy(),
            rotation=rotation.copy(),
            accelerometer_bias=ba.copy(),
            gyroscope_bias=bg.copy(),
        )

        self._initialize_covariance()

        self.initialized = True

    def _initialize_covariance(self):
        P = np.zeros(
            (self.ERROR_STATE_SIZE, self.ERROR_STATE_SIZE),
            dtype=np.float64,
        )

        position_sigma = self.config.initial_position_sigma
        velocity_sigma = self.config.initial_velocity_sigma
        rotation_sigma = np.deg2rad(
            self.config.initial_rotation_sigma_deg
        )
        accel_bias_sigma = self.config.initial_accel_bias_sigma
        gyro_bias_sigma = self.config.initial_gyro_bias_sigma

        P[0:3, 0:3] = np.eye(3) * position_sigma**2
        P[3:6, 3:6] = np.eye(3) * velocity_sigma**2
        P[6:9, 6:9] = np.eye(3) * rotation_sigma**2
        P[9:12, 9:12] = np.eye(3) * accel_bias_sigma**2
        P[12:15, 12:15] = np.eye(3) * gyro_bias_sigma**2

        self.covariance = P

    # ==============================================================================================
    # IMU prediction
    # ==============================================================================================

    def predict(
        self,
        preintegration: IMUPreintegration,
    ) -> BiasAwareVIOState:

        if not self.initialized:
            raise RuntimeError(
                "VIO estimator must be initialized before predict()"
            )

        dt = float(preintegration.delta_time)

        if dt <= 0.0:
            raise ValueError(
                "Preintegration delta_time must be positive"
            )

        state = self.state

        R_i = state.rotation
        p_i = state.position
        v_i = state.velocity

        dR = np.asarray(
            preintegration.delta_rotation,
            dtype=np.float64,
        )

        dv = np.asarray(
            preintegration.delta_velocity,
            dtype=np.float64,
        )

        dp = np.asarray(
            preintegration.delta_position,
            dtype=np.float64,
        )

        # Nominal state propagation.
        R_j = R_i @ dR

        v_j = (
            v_i
            + self.gravity * dt
            + R_i @ dv
        )

        p_j = (
            p_i
            + v_i * dt
            + 0.5 * self.gravity * dt * dt
            + R_i @ dp
        )

        self.state = BiasAwareVIOState(
            timestamp=float(
                preintegration.end_timestamp
            ),
            position=p_j,
            velocity=v_j,
            rotation=R_j,
            accelerometer_bias=state.accelerometer_bias.copy(),
            gyroscope_bias=state.gyroscope_bias.copy(),
        )

        self._propagate_covariance(
            R_i=R_i,
            dR=dR,
            dv=dv,
            dp=dp,
            dt=dt,
        )

        return self.state

    # ==============================================================================================
    # Covariance propagation
    # ==============================================================================================

    def _propagate_covariance(
        self,
        R_i: np.ndarray,
        dR: np.ndarray,
        dv: np.ndarray,
        dp: np.ndarray,
        dt: float,
    ):
        """
        First-order discrete error-state covariance propagation.

        State ordering:

            dp
            dv
            dtheta
            dba
            dbg
        """

        F = np.eye(
            self.ERROR_STATE_SIZE,
            dtype=np.float64,
        )

        # dp <- dv
        F[0:3, 3:6] = np.eye(3) * dt

        # Rotation error.
        F[6:9, 6:9] = dR.T

        # Bias random walk.
        F[9:12, 9:12] = np.eye(3)
        F[12:15, 12:15] = np.eye(3)

        # Approximate position / velocity sensitivity to accel bias.
        F[0:3, 9:12] = (
            -0.5
            * R_i
            * dt
            * dt
        )

        F[3:6, 9:12] = (
            -R_i
            * dt
        )

        # Rotation-error sensitivity to the preintegrated velocity.
        dv_skew = np.array([
            [0.0, -dv[2], dv[1]],
            [dv[2], 0.0, -dv[0]],
            [-dv[1], dv[0], 0.0],
        ], dtype=np.float64)
        F[3:6, 6:9] = -R_i @ dv_skew

        # Gyro bias sensitivity.
        F[6:9, 12:15] = -np.eye(3) * dt

        # Discrete process noise.
        Q = np.zeros(
            (self.ERROR_STATE_SIZE, self.ERROR_STATE_SIZE),
            dtype=np.float64,
        )

        accel_var = self.config.accel_noise**2
        gyro_var = self.config.gyro_noise**2

        accel_bias_var = (
            self.config.accel_bias_noise**2
        )

        gyro_bias_var = (
            self.config.gyro_bias_noise**2
        )

        Q[3:6, 3:6] = (
            np.eye(3)
            * accel_var
            * dt**2
        )

        Q[6:9, 6:9] = (
            np.eye(3)
            * gyro_var
            * dt**2
        )

        Q[9:12, 9:12] = (
            np.eye(3)
            * accel_bias_var
            * dt
        )

        Q[12:15, 12:15] = (
            np.eye(3)
            * gyro_bias_var
            * dt
        )

        self.covariance = (
            F
            @ self.covariance
            @ F.T
            + Q
        )

        self.covariance = 0.5 * (
            self.covariance
            + self.covariance.T
        )

    # ==============================================================================================
    # VO update
    # ==============================================================================================

    def update_vo(
        self,
        position: np.ndarray | None = None,
        rotation: np.ndarray | None = None,
        position_noise: float | None = None,
        rotation_noise_deg: float | None = None,
    ) -> BiasAwareVIOState:

        if not self.initialized:
            raise RuntimeError(
                "VIO estimator must be initialized before update_vo()"
            )

        if position is None and rotation is None:
            raise ValueError(
                "At least one VO measurement must be provided"
            )

        if position is not None:
            position = np.asarray(position, dtype=np.float64)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError("position must be finite with shape (3,)")
            position = position * self.config.vo_position_scale

        if rotation is not None:
            rotation = np.asarray(rotation, dtype=np.float64)
            if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
                raise ValueError("rotation must be finite with shape (3,3)")
            rotation = (
                self.camera_to_imu_rotation
                @ rotation
                @ self.camera_to_imu_rotation.T
            )

        if position is not None:
            self._update_position(
                position,
                noise=(
                    self.config.vo_position_noise
                    if position_noise is None
                    else position_noise
                ),
            )

        if rotation is not None:
            self._update_rotation(
                rotation,
                noise_deg=(
                    self.config.vo_rotation_noise_deg
                    if rotation_noise_deg is None
                    else rotation_noise_deg
                ),
            )

        return self.state

    # ==============================================================================================
    # Position update
    # ==============================================================================================

    def _update_position(
        self,
        measured_position: np.ndarray,
        noise: float,
    ):
        H = np.zeros(
            (3, self.ERROR_STATE_SIZE),
            dtype=np.float64,
        )

        H[:, 0:3] = np.eye(3)

        residual = (
            measured_position
            - self.state.position
        )

        R_meas = np.eye(3) * noise**2

        self._kalman_update(
            residual=residual,
            H=H,
            measurement_covariance=R_meas,
            gate_threshold=self.config.position_gate,
        )

    # ==============================================================================================
    # Rotation update
    # ==============================================================================================

    def _update_rotation(
        self,
        measured_rotation: np.ndarray,
        noise_deg: float,
    ):
        R_current = self.state.rotation

        # Error rotation from current estimate to measurement.
        R_error = (
            R_current.T
            @ measured_rotation
        )

        rvec, _ = cv2.Rodrigues(R_error)

        residual = rvec.reshape(3)

        H = np.zeros(
            (3, self.ERROR_STATE_SIZE),
            dtype=np.float64,
        )

        H[:, 6:9] = np.eye(3)

        sigma = np.deg2rad(noise_deg)

        R_meas = np.eye(3) * sigma**2

        self._kalman_update(
            residual=residual,
            H=H,
            measurement_covariance=R_meas,
            gate_threshold=self.config.rotation_gate,
        )

    # ==============================================================================================
    # Kalman update
    # ==============================================================================================

    def _kalman_update(
        self,
        residual: np.ndarray,
        H: np.ndarray,
        measurement_covariance: np.ndarray,
        gate_threshold: float,
    ):
        P = self.covariance

        S = (
            H
            @ P
            @ H.T
            + measurement_covariance
        )

        mahalanobis = 0.0
        if residual.size:
            try:
                innovation = residual.reshape(-1)
                mahalanobis = float(
                    innovation @ np.linalg.solve(S, innovation)
                )
            except np.linalg.LinAlgError:
                S_pinv = np.linalg.pinv(S)
                mahalanobis = float(innovation @ S_pinv @ innovation)

        self.last_update_mahalanobis = mahalanobis
        self.last_update_accepted = (
            not self.config.enable_vo_outlier_rejection
            or mahalanobis <= gate_threshold
        )
        if not self.last_update_accepted:
            return

        PHt = P @ H.T

        try:
            K = np.linalg.solve(
                S,
                PHt.T,
            ).T
        except np.linalg.LinAlgError:
            K = (
                PHt
                @ np.linalg.pinv(S)
            )

        delta_x = K @ residual

        self._inject_error_state(delta_x)

        I = np.eye(
            self.ERROR_STATE_SIZE,
            dtype=np.float64,
        )

        # Joseph form.
        A = I - K @ H

        self.covariance = (
            A
            @ P
            @ A.T
            + K
            @ measurement_covariance
            @ K.T
        )

        self.covariance = 0.5 * (
            self.covariance
            + self.covariance.T
        )

    # ==============================================================================================
    # Error-state injection
    # ==============================================================================================

    def _inject_error_state(
        self,
        delta_x: np.ndarray,
    ):
        dp = delta_x[0:3]
        dv = delta_x[3:6]
        dtheta = delta_x[6:9]
        dba = delta_x[9:12]
        dbg = delta_x[12:15]

        state = self.state

        # Position.
        position = (
            state.position
            + dp
        )

        # Velocity.
        velocity = (
            state.velocity
            + dv
        )

        # Rotation.
        dR = self._so3_exp(dtheta)

        rotation = (
            state.rotation
            @ dR
        )

        # Biases.
        accelerometer_bias = (
            state.accelerometer_bias
            + dba
        )

        gyroscope_bias = (
            state.gyroscope_bias
            + dbg
        )

        self.state = BiasAwareVIOState(
            timestamp=state.timestamp,
            position=position,
            velocity=velocity,
            rotation=rotation,
            accelerometer_bias=accelerometer_bias,
            gyroscope_bias=gyroscope_bias,
        )

    # ==============================================================================================
    # Utilities
    # ==============================================================================================

    @staticmethod
    def _so3_exp(
        rotation_vector: np.ndarray,
    ) -> np.ndarray:
        rotation_vector = np.asarray(
            rotation_vector,
            dtype=np.float64,
        )

        R, _ = cv2.Rodrigues(
            rotation_vector.reshape(3, 1)
        )

        return R

    def reset(self):
        self.state = None
        self.covariance = np.zeros((self.ERROR_STATE_SIZE, self.ERROR_STATE_SIZE), dtype=np.float64)
        self.initialized = False
        self.last_update_accepted = True
        self.last_update_mahalanobis = 0.0

    def get_state(self) -> BiasAwareVIOState:
        if not self.initialized:
            raise RuntimeError(
                "VIO estimator has not been initialized"
            )

        return self.state

    def get_covariance(self) -> np.ndarray:
        return self.covariance.copy()
