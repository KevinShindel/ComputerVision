from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.validation import apply_alignment, sim3_align


@dataclass
class RealtimeVIOState:
    frame_id: int
    image_id: int
    timestamp: float

    vio_position: np.ndarray
    gt_position: Optional[np.ndarray]

    position_error: Optional[float]

    vo_updated: bool
    vo_frame_id: Optional[int]


class RealtimeVIO:
    """
    Realtime visualization for the final Zurich MAV VIO pipeline.

    Layout:

        The MAV image fills the window. Current position, ground-truth
        error (after alignment), VO update state, frame/timestamp, and controls are drawn
        directly on the video image.

    The visualization replays the already computed VIO trajectory
    synchronized with the original camera frames.

    Controls
    --------
    SPACE : pause / resume
    RIGHT / D : next frame while paused
    ESC   : exit
    1     : slow playback
    2     : normal playback
    3     : fast playback
    4     : very fast playback
    """

    def __init__(
        self,
        dataset,
        trajectory_positions: np.ndarray,
        trajectory_frame_ids: np.ndarray,
        trajectory_timestamps: np.ndarray,
        gt_positions: np.ndarray,
        gt_timestamps: np.ndarray,
        vo_update_frames: Optional[list[int]] = None,
        playback_delay_ms: int = 33,
        window_name: str = "Zurich MAV Realtime VIO",
        trail_length: Optional[int] = None,
        show_gt: bool = True,
        camera_frames: Optional[list] = None,
    ):
        self.dataset = dataset
        self.camera_frames = camera_frames

        self.trajectory_positions = np.asarray(
            trajectory_positions,
            dtype=np.float64,
        )

        self.trajectory_frame_ids = np.asarray(
            trajectory_frame_ids,
            dtype=np.int64,
        )

        self.trajectory_timestamps = np.asarray(
            trajectory_timestamps,
            dtype=np.float64,
        )

        self.gt_positions = np.asarray(
            gt_positions,
            dtype=np.float64,
        )

        self.gt_timestamps = np.asarray(
            gt_timestamps,
            dtype=np.float64,
        )

        self.vo_update_frames = set(
            int(x) for x in (vo_update_frames or [])
        )

        self.playback_delay_ms = int(playback_delay_ms)
        self.window_name = window_name
        self.trail_length = trail_length
        self.show_gt = show_gt

        self.paused = False
        self.running = False
        self.current_frame = 0

        self.speed_delays = {
            ord("1"): 120,
            ord("2"): 33,
            ord("3"): 15,
            ord("4"): 1,
        }

        self._gt_by_frame = {}
        self._prepare_ground_truth()

        # Alignment for error reporting
        self._alignment = None
        self._aligned_trajectory_positions = None
        self._prepare_alignment()

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    def _prepare_ground_truth(self) -> None:
        """
        Associate each VIO trajectory timestamp with the nearest GT
        timestamp.
        """

        gt_t = self.gt_timestamps
        trajectory_t = self.trajectory_timestamps

        if len(gt_t):
            order = np.argsort(gt_t)
            gt_t = gt_t[order]
            gt_positions = self.gt_positions[order]
            right = np.searchsorted(gt_t, trajectory_t, side="left")
            right = np.clip(right, 0, len(gt_t) - 1)
            left = np.clip(right - 1, 0, len(gt_t) - 1)

            choose_right = np.abs(gt_t[right] - trajectory_t) <= np.abs(trajectory_t - gt_t[left])
            indices = np.where(choose_right, right, left)

            for frame_id, index in zip(self.trajectory_frame_ids, indices):
                self._gt_by_frame[int(frame_id)] = gt_positions[int(index)]

    # ------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------

    def _prepare_alignment(self) -> None:
        """
        Align the VIO trajectory to ground truth for error reporting.
        """
        if len(self.gt_positions) == 0 or len(self.trajectory_positions) == 0:
            self._alignment = None
            self._aligned_trajectory_positions = self.trajectory_positions.copy()
            return

        # Find common frames for alignment
        common_frames = []
        vio_indices = []
        gt_indices = []
        gt_t = self.gt_timestamps
        if len(gt_t):
            gt_order = np.argsort(gt_t)
            sorted_gt_t = gt_t[gt_order]
            sorted_gt_positions = self.gt_positions[gt_order]
            right = np.searchsorted(sorted_gt_t, self.trajectory_timestamps, side="left")
            right = np.clip(right, 0, len(sorted_gt_t) - 1)
            left = np.clip(right - 1, 0, len(sorted_gt_t) - 1)
            choose_right = np.abs(sorted_gt_t[right] - self.trajectory_timestamps) <= np.abs(self.trajectory_timestamps - sorted_gt_t[left])
            nearest_indices = np.where(choose_right, right, left)
        else:
            nearest_indices = np.empty(0, dtype=np.int64)

        for i, frame_id in enumerate(self.trajectory_frame_ids):
            if frame_id in self._gt_by_frame:
                common_frames.append(frame_id)
                vio_indices.append(i)
                gt_indices.append(int(nearest_indices[i]))

        if len(vio_indices) < 3:
            self._alignment = None
            self._aligned_trajectory_positions = self.trajectory_positions.copy()
            return

        vio_traj = self.trajectory_positions[vio_indices]
        gt_traj = sorted_gt_positions[gt_indices]

        r_align, scale, translation = sim3_align(vio_traj, gt_traj)
        self._alignment = (r_align, scale, translation)
        self._aligned_trajectory_positions = apply_alignment(
            self.trajectory_positions,
            r_align,
            scale,
            translation,
        )

    def _get_aligned_vio_position(self, frame_id: int) -> np.ndarray:
        indices = np.where(
            self.trajectory_frame_ids == frame_id
        )[0]

        if len(indices) == 0:
            previous = np.where(
                self.trajectory_frame_ids <= frame_id
            )[0]

            if len(previous) == 0:
                return self._aligned_trajectory_positions[0].copy()

            return self._aligned_trajectory_positions[previous[-1]].copy()

        return self._aligned_trajectory_positions[indices[-1]].copy()

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def _get_vio_position(self, frame_id: int) -> np.ndarray:
        indices = np.where(
            self.trajectory_frame_ids == frame_id
        )[0]

        if len(indices) == 0:
            # Hold the last available VIO state.
            previous = np.where(
                self.trajectory_frame_ids <= frame_id
            )[0]

            if len(previous) == 0:
                return self.trajectory_positions[0].copy()

            return self.trajectory_positions[previous[-1]].copy()

        return self.trajectory_positions[indices[-1]].copy()

    def _get_timestamp(self, frame_id: int) -> float:
        camera_frames = self.camera_frames or self.dataset.load_camera_frames()
        return float(camera_frames[frame_id].timestamp)

    def _get_image(self, frame_id: int):
        camera_frames = self.camera_frames or self.dataset.load_camera_frames()
        frame = camera_frames[frame_id]
        image = __import__("cv2").imread(str(frame.image_path), __import__("cv2").IMREAD_COLOR)
        if image is None:
            return self.dataset.get_image(frame_id)
        return image

    def _get_gt_position(self, frame_id: int):
        return self._gt_by_frame.get(frame_id)

    # ------------------------------------------------------------------
    # Error
    # ------------------------------------------------------------------

    def _calculate_error(
        self,
        aligned_vio_position: np.ndarray,
        gt_position: Optional[np.ndarray],
    ) -> Optional[float]:

        if gt_position is None:
            return None

        return float(
            np.linalg.norm(aligned_vio_position - gt_position)
        )

    # ------------------------------------------------------------------
    # Video overlay
    # ------------------------------------------------------------------

    def _draw_video_overlay(
        self,
        image: np.ndarray,
        state: RealtimeVIOState,
    ) -> np.ndarray:
        """Draw all realtime status and controls directly on the video frame."""
        height, width = image.shape[:2]
        panel_width = min(430, max(330, width // 3))
        panel_x = max(0, width - panel_width)

        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (panel_x, 0),
            (width, height),
            (20, 20, 20),
            thickness=-1,
        )
        cv2.addWeighted(overlay, 0.72, image, 0.28, 0, dst=image)

        error_text = (
            f"{state.position_error:.3f} m"
            if state.position_error is not None
            else "N/A"
        )
        vo_text = "YES" if state.vo_updated else "NO"
        pause_text = "PAUSED" if self.paused else "PLAYING"
        p = state.vio_position

        lines = [
            ("Zurich MAV — Realtime VIO", (255, 255, 255), 0.58),
            (f"Frame: {state.frame_id}  /  Image ID: {state.image_id}", (220, 220, 220), 0.48),
            (f"Timestamp: {state.timestamp:.6f} s", (220, 220, 220), 0.48),
            ("", (255, 255, 255), 0.45),
            (f"Position X: {p[0]: .4f} m", (100, 220, 255), 0.48),
            (f"Position Y: {p[1]: .4f} m", (100, 220, 255), 0.48),
            (f"Position Z: {p[2]: .4f} m", (100, 220, 255), 0.48),
            (f"Alignment error: {error_text}", (255, 180, 100), 0.48),
            (f"VO update: {vo_text}  /  State: {pause_text}", (180, 255, 180), 0.48),
            ("", (255, 255, 255), 0.45),
            ("Controls", (255, 255, 255), 0.52),
            ("SPACE: pause/resume", (220, 220, 220), 0.43),
            ("RIGHT/D: next frame", (220, 220, 220), 0.43),
            ("1/2/3/4: playback speed", (220, 220, 220), 0.43),
            ("ESC: exit", (220, 220, 220), 0.43),
        ]

        y = 32
        x = panel_x + 18
        for text, color, scale in lines:
            if text:
                cv2.putText(
                    image,
                    text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    1 if scale < 0.50 else 2,
                    cv2.LINE_AA,
                )
            y += 31

        return image

    # ------------------------------------------------------------------
    # Main rendering
    # ------------------------------------------------------------------

    def _render_frame(
        self,
        frame_id: int,
    ) -> np.ndarray:

        image = self._get_image(frame_id)

        if image is None:
            raise RuntimeError(
                f"Unable to load camera frame {frame_id}"
            )

        image = image.copy()

        timestamp = self._get_timestamp(frame_id)

        aligned_vio_position = self._get_aligned_vio_position(frame_id)
        gt_position = self._get_gt_position(frame_id)

        error = self._calculate_error(
            aligned_vio_position,
            gt_position,
        )

        vo_updated = (
            frame_id in self.vo_update_frames
        )

        state = RealtimeVIOState(
            frame_id=frame_id,
            image_id=frame_id + 1,
            timestamp=timestamp,
            vio_position=aligned_vio_position,
            gt_position=gt_position,
            position_error=error,
            vo_updated=vo_updated,
            vo_frame_id=frame_id if vo_updated else None,
        )

        # Resize for a single readable video window.
        video_width = image.shape[1]
        if video_width > 1000:
            video_scale = 1000 / video_width
            image = cv2.resize(
                image,
                None,
                fx=video_scale,
                fy=video_scale,
                interpolation=cv2.INTER_AREA,
            )

        return self._draw_video_overlay(image, state)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> None:

        self.running = True

        camera_frames = self.camera_frames or self.dataset.load_camera_frames()

        total_frames = len(camera_frames)

        self.current_frame = 0

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL,
        )

        cv2.resizeWindow(
            self.window_name,
            1800,
            900,
        )

        while self.running:

            frame_id = self.current_frame

            if frame_id >= total_frames:
                break

            dashboard = self._render_frame(
                frame_id
            )

            cv2.imshow(
                self.window_name,
                dashboard,
            )

            delay = self.playback_delay_ms

            if self.paused:
                delay = 0

            key = cv2.waitKey(delay) & 0xFF

            # ESC
            if key == 27:
                self.running = False
                break

            # SPACE
            if key == 32:
                self.paused = not self.paused
                continue

            # RIGHT / D
            if key in (ord("d"), ord("D")):
                if self.paused:
                    self.current_frame = min(
                        self.current_frame + 1,
                        total_frames - 1,
                    )
                continue

            # Playback speed
            if key in self.speed_delays:
                self.playback_delay_ms = (
                    self.speed_delays[key]
                )
                continue

            if not self.paused:
                self.current_frame += 1

        cv2.destroyWindow(
            self.window_name
        )

        self.running = False