import cv2
import numpy as np
from src.dataset.models import FeatureDetectionConfig


class FeatureDetector:
    def __init__(self, config: FeatureDetectionConfig | None = None):
        self.config = config or FeatureDetectionConfig()

    def detect(self, image: np.ndarray) -> np.ndarray:
        """
        Detect feature points using Shi-Tomasi corner detection.

        Parameters
        ----------
        image:
            BGR or grayscale image.

        Returns
        -------
        np.ndarray
            Feature points with shape (N, 2).
            Coordinates are represented as (x, y).
        """

        if image is None:
            raise ValueError("Image must not be None.")

        # Convert BGR image to grayscale.
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            raise ValueError(
                f"Unsupported image shape: {image.shape}"
            )

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance,
            blockSize=self.config.block_size,
        )

        if points is None:
            return np.empty((0, 2), dtype=np.float32)

        # OpenCV returns:
        # (N, 1, 2)
        #
        # We simplify this to:
        # (N, 2)
        return points.reshape(-1, 2)