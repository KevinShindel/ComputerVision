import cv2
import numpy as np
from src.dataset.models import FeatureTrackingConfig, FeatureTracks


class FeatureTracker:
    def __init__(
        self,
        config: FeatureTrackingConfig | None = None,
    ):
        self.config = config or FeatureTrackingConfig()

    def track(
        self,
        previous_image: np.ndarray,
        current_image: np.ndarray,
        previous_points: np.ndarray,
    ) -> FeatureTracks:

        if previous_image is None:
            raise ValueError("Previous image must not be None.")

        if current_image is None:
            raise ValueError("Current image must not be None.")

        if previous_points is None:
            raise ValueError("Previous points must not be None.")

        if len(previous_points) == 0:
            return self._empty_result()

        previous_gray = self._to_gray(previous_image)
        current_gray = self._to_gray(current_image)

        points = previous_points.astype(
            np.float32
        ).reshape(-1, 1, 2)

        # --------------------------------------------------
        # Forward: previous -> current
        # --------------------------------------------------

        current_points, status, error = (
            self._calc_optical_flow(
                previous_gray,
                current_gray,
                points,
            )
        )

        if current_points is None:
            return self._empty_result()

        current_points = current_points.reshape(-1, 2)
        status = status.reshape(-1)
        error = error.reshape(-1)

        previous_points_flat = points.reshape(-1, 2)

        forward_valid = status == 1

        previous_valid = previous_points_flat[forward_valid]
        current_valid = current_points[forward_valid]
        error_valid = error[forward_valid]

        if len(current_valid) == 0:
            return self._empty_result()

        # --------------------------------------------------
        # Backward: current -> previous
        # --------------------------------------------------

        backward_points, backward_status, _ = (
            self._calc_optical_flow(
                current_gray,
                previous_gray,
                current_valid.reshape(-1, 1, 2),
            )
        )

        if backward_points is None:
            return self._empty_result()

        backward_points = backward_points.reshape(-1, 2)
        backward_status = backward_status.reshape(-1)

        # --------------------------------------------------
        # Forward-backward error
        # --------------------------------------------------

        forward_backward_error = np.linalg.norm(
            previous_valid - backward_points,
            axis=1,
        )

        fb_valid = (
            backward_status == 1
        ) & (
            forward_backward_error
            <= self.config.max_forward_backward_error
        )
        forward_indices = np.flatnonzero(forward_valid)

        return FeatureTracks(
            previous_points=previous_valid[fb_valid],
            current_points=current_valid[fb_valid],
            status=status[forward_valid][fb_valid],
            error=error_valid[fb_valid],
            forward_backward_error=forward_backward_error[fb_valid],
            previous_indices=forward_indices[fb_valid],
        )

    def _calc_optical_flow(
        self,
        source_image: np.ndarray,
        target_image: np.ndarray,
        points: np.ndarray,
    ):
        criteria = (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            self.config.max_iterations,
            self.config.epsilon,
        )

        return cv2.calcOpticalFlowPyrLK(
            source_image,
            target_image,
            points,
            None,
            winSize=self.config.win_size,
            maxLevel=self.config.max_level,
            criteria=criteria,
        )

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image

        if image.ndim == 3:
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

        raise ValueError(
            f"Unsupported image shape: {image.shape}"
        )

    @staticmethod
    def _empty_result() -> FeatureTracks:
        return FeatureTracks(
            previous_points=np.empty(
                (0, 2),
                dtype=np.float32,
            ),
            current_points=np.empty(
                (0, 2),
                dtype=np.float32,
            ),
            status=np.empty(
                (0,),
                dtype=np.uint8,
            ),
            error=np.empty(
                (0,),
                dtype=np.float32,
            ),
            forward_backward_error=np.empty(
                (0,),
                dtype=np.float32,
            ),
            previous_indices=np.empty(
                (0,),
                dtype=np.int64,
            ),
        )
