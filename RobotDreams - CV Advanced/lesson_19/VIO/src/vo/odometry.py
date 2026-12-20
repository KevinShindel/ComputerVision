import numpy as np
from src.dataset.models import CameraPose


class MonocularVO:

    def __init__(
        self,
        frame_selector,
        scale: float = 1.0,
        normalize_relative_translation: bool = True,
    ):
        self.frame_selector = frame_selector
        self.scale = float(scale)
        self.normalize_relative_translation = bool(normalize_relative_translation)

        if self.scale <= 0.0:
            raise ValueError("VO scale must be positive")

        self.poses: list[CameraPose] = []

        self.current_frame_id: int | None = None

        self.current_rotation = np.eye(
            3,
            dtype=np.float64,
        )

        self.current_translation = np.zeros(
            3,
            dtype=np.float64,
        )

        self.step_history: list[dict] = []
        self.consecutive_failures = 0

    # ==============================================================================================
    # RESET
    # ==============================================================================================

    def reset(self):

        self.poses.clear()

        self.current_frame_id = None

        self.current_rotation = np.eye(
            3,
            dtype=np.float64,
        )

        self.current_translation = np.zeros(
            3,
            dtype=np.float64,
        )

        self.step_history = []
        self.consecutive_failures = 0

    # ==============================================================================================
    # INITIALIZE
    # ==============================================================================================

    def initialize(
        self,
        frame_id: int,
    ):

        self.reset()

        self.current_frame_id = int(
            frame_id
        )

        initial_pose = CameraPose(
            frame_id=self.current_frame_id,

            rotation=
                self.current_rotation.copy(),

            translation=
                self.current_translation.copy(),
        )

        self.poses.append(
            initial_pose
        )

    # ==============================================================================================
    # INTEGRATE RELATIVE POSE
    # ==============================================================================================

    def integrate_relative_pose(
        self,
        frame_id: int,
        relative_rotation: np.ndarray,
        relative_translation: np.ndarray,
    ):
        R_ji = np.asarray(
            relative_rotation,
            dtype=np.float64,
        )

        t_ji = np.asarray(
            relative_translation,
            dtype=np.float64,
        ).reshape(3)

        if R_ji.shape != (3, 3):

            raise ValueError(
                "relative_rotation must have "
                "shape (3, 3)."
            )

        if not np.all(
            np.isfinite(R_ji)
        ):

            raise ValueError(
                "relative_rotation contains "
                "non-finite values."
            )

        if not np.isclose(np.linalg.det(R_ji), 1.0, atol=1e-6):
            raise ValueError("relative_rotation determinant must be 1")

        if not np.allclose(R_ji.T @ R_ji, np.eye(3), atol=1e-6):
            raise ValueError("relative_rotation must be orthonormal")

        if not np.all(
            np.isfinite(t_ji)
        ):

            raise ValueError(
                "relative_translation contains "
                "non-finite values."
            )

        if self.current_frame_id is None:

            raise RuntimeError(
                "VO is not initialized."
            )

        # Monocular scale handling
        t_ji_scaled = t_ji.copy()
        if self.normalize_relative_translation:
            norm = np.linalg.norm(t_ji_scaled)
            if norm > 0:
                t_ji_scaled = t_ji_scaled / norm
            t_ji_scaled = t_ji_scaled * self.scale
        else:
            t_ji_scaled = t_ji_scaled * self.scale

        R_wi = self.current_rotation
        t_wi = self.current_translation

        R_wj = (
            R_wi
            @ R_ji.T
        )

        t_wj = (
            t_wi
            - R_wj @ t_ji_scaled
        )

        self.current_rotation = R_wj
        self.current_translation = t_wj

        self.current_frame_id = int(
            frame_id
        )

        pose = CameraPose(
            frame_id=self.current_frame_id,

            rotation=
                R_wj.copy(),

            translation=
                t_wj.copy(),
        )

        self.poses.append(
            pose
        )

        return pose

    # ==============================================================================================
    # CURRENT POSE
    # ==============================================================================================

    def get_current_pose(
        self,
    ) -> CameraPose:

        if self.current_frame_id is None:

            raise RuntimeError(
                "VO is not initialized."
            )

        return CameraPose(
            frame_id=
                self.current_frame_id,

            rotation=
                self.current_rotation.copy(),

            translation=
                self.current_translation.copy(),
        )

    # ==============================================================================================
    # TRAJECTORY
    # ==============================================================================================

    def get_trajectory(
        self,
    ) -> np.ndarray:

        if not self.poses:

            return np.empty(
                (0, 3),
                dtype=np.float64,
            )

        return np.asarray(
            [
                pose.translation
                for pose in self.poses
            ],
            dtype=np.float64,
        )

    # ==============================================================================================
    # FRAME IDS
    # ==============================================================================================

    def get_frame_ids(
        self,
    ) -> np.ndarray:

        return np.asarray(
            [
                pose.frame_id
                for pose in self.poses
            ],
            dtype=np.int32,
        )

    # ==============================================================================================
    # NUMBER OF POSES
    # ==============================================================================================

    def num_poses(
        self,
    ) -> int:

        return len(
            self.poses
        )

    # ==============================================================================================
    # STEP
    # ==============================================================================================

    def step(
        self,
        frame_id: int,
        image_shape,
        get_points,
        max_available_frame=None,
    ):
        """
        Process one realtime VO step.

        Parameters
        ----------
        frame_id:
            Current realtime input frame.

        image_shape:
            Current image shape.

        get_points:
            Track correspondence provider.

        max_available_frame:
            Explicit upper boundary for candidate generation.

            In realtime mode this should normally be equal to
            the current input frame_id.

            If omitted, legacy selector behavior is preserved.
        """

        frame_id = int(
            frame_id
        )

        # ==========================================================================================
        # INITIALIZATION
        # ==========================================================================================

        if self.current_frame_id is None:

            self.initialize(
                frame_id
            )

        # ==========================================================================================
        # REALTIME AVAILABILITY BOUNDARY
        #
        # If caller does not explicitly provide one, the current
        # realtime frame is the safest default.
        #
        # This means:
        #
        #     step(frame_id=N)
        #
        # cannot request:
        #
        #     frame_j > N
        #
        # during normal realtime operation.
        # ==========================================================================================

        if max_available_frame is None:

            max_available_frame = frame_id

        max_available_frame = int(
            max_available_frame
        )

        if max_available_frame < frame_id:

            raise ValueError(
                "max_available_frame cannot be "
                "smaller than the current realtime frame_id."
            )

        # ==========================================================================================
        # SELECT
        # ==========================================================================================

        selection = (
            self.frame_selector.select(
                frame_i=
                    self.current_frame_id,

                image_shape=
                    image_shape,

                get_points=
                    get_points,

                max_available_frame=
                    max_available_frame,
            )
        )

        if selection is None:
            self.consecutive_failures += 1
            self.step_history.append({
                "frame_id": frame_id,
                "success": False,
                "reason": "No selection",
                "selection": None,
                "result": None,
                "pose": None,
            })
            return None

        best_candidate = selection.get(
            "best"
        )

        if best_candidate is None:
            self.consecutive_failures += 1
            self.step_history.append({
                "frame_id": frame_id,
                "success": False,
                "reason": "No best candidate",
                "selection": selection,
                "result": None,
                "pose": None,
            })
            return None

        # ==========================================================================================
        # SAFETY CONTRACT
        #
        # A selected frame must never lie beyond the realtime
        # availability boundary.
        # ==========================================================================================

        next_frame_id = int(
            best_candidate.frame_j
        )

        if (
            next_frame_id
            > max_available_frame
        ):

            raise RuntimeError(
                "AdaptiveFrameSelector returned "
                "a candidate beyond max_available_frame."
            )

        result = best_candidate.result

        # ==========================================================================================
        # INTEGRATE
        # ==========================================================================================

        try:
            pose = self.integrate_relative_pose(
                frame_id=
                    next_frame_id,

                relative_rotation=
                    result.rotation,

                relative_translation=
                    result.translation,
            )
            self.consecutive_failures = 0
            self.step_history.append({
                "frame_id": frame_id,
                "success": True,
                "reason": None,
                "selection": selection,
                "result": result,
                "pose": pose,
            })
        except Exception as e:
            self.consecutive_failures += 1
            self.step_history.append({
                "frame_id": frame_id,
                "success": False,
                "reason": str(e),
                "selection": selection,
                "result": result,
                "pose": None,
            })
            return None

        return {
            "pose":
                pose,

            "selection":
                selection,

            "result":
                result,
        }