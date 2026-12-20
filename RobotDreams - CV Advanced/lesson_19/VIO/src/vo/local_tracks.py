from dataclasses import dataclass
import numpy as np


@dataclass
class FeatureTrack:
    track_id: int
    points: list[np.ndarray]
    frame_ids: list[int]

    @property
    def age(self) -> int:
        return len(self.points)

    @property
    def current_frame_id(self) -> int:
        return self.frame_ids[-1]

    @property
    def current_point(self) -> np.ndarray:
        return self.points[-1]


class LocalTrackManager:
    """
    Persistent local track manager for VO.

    Unlike the original TrackManager, tracks can be created
    at any frame and have different lifetimes.

    Example:

        Track A: 0 1 2 3 4
        Track B:     2 3 4 5
        Track C:         4 5 6

    The manager keeps both active and historical tracks.
    """

    def __init__(self):
        self.tracks: dict[int, FeatureTrack] = {}
        self.active_track_ids: set[int] = set()

        self.next_track_id = 0
        self._frame_indexes: dict[int, dict[int, int]] = {}

    # ------------------------------------------------------------------
    # CREATE
    # ------------------------------------------------------------------

    def add_tracks(
        self,
        points: np.ndarray,
        frame_id: int,
    ) -> np.ndarray:
        """
        Create new tracks starting at frame_id.

        Returns:
            track_ids: IDs of newly created tracks.
        """

        points = np.asarray(points, dtype=np.float32)

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                "points must have shape (N, 2)."
            )

        new_ids = []

        for point in points:
            track_id = self.next_track_id
            self.next_track_id += 1

            self.tracks[track_id] = FeatureTrack(
                track_id=track_id,
                points=[point.copy()],
                frame_ids=[frame_id],
            )

            self.active_track_ids.add(track_id)

            # Maintain frame index map for this track
            self._frame_indexes[track_id] = {frame_id: 0}

            new_ids.append(track_id)

        return np.asarray(
            new_ids,
            dtype=np.int64,
        )

    # ------------------------------------------------------------------
    # UPDATE
    # ------------------------------------------------------------------

    def update_tracks(
        self,
        track_ids: np.ndarray,
        current_points: np.ndarray,
        frame_id: int,
    ):
        """
        Continue existing active tracks into frame_id.

        Tracks not included in track_ids are NOT automatically deleted
        from historical storage. They are simply removed from active set.
        """

        track_ids = np.asarray(
            track_ids,
            dtype=np.int64,
        )

        current_points = np.asarray(
            current_points,
            dtype=np.float32,
        )

        if len(track_ids) != len(current_points):
            raise ValueError(
                "track_ids and current_points must have "
                "the same length."
            )

        new_active_ids = set()

        for track_id, point in zip(
            track_ids,
            current_points,
        ):
            track_id = int(track_id)

            if track_id not in self.tracks:
                continue

            track = self.tracks[track_id]

            track.points.append(
                point.copy()
            )

            track.frame_ids.append(
                frame_id
            )

            # Update frame index map for this track
            self._frame_indexes[track_id][frame_id] = len(track.frame_ids) - 1

            new_active_ids.add(track_id)

        self.active_track_ids = new_active_ids

    # ------------------------------------------------------------------
    # DEACTIVATE
    # ------------------------------------------------------------------

    def deactivate_tracks(
        self,
        track_ids: np.ndarray,
    ):
        """
        Remove tracks from active set.

        Historical track data remains available.
        """

        for track_id in track_ids:
            self.active_track_ids.discard(
                int(track_id)
            )

    # ------------------------------------------------------------------
    # ACTIVE TRACKS
    # ------------------------------------------------------------------

    def get_active_track_ids(self) -> np.ndarray:

        return np.asarray(
            sorted(self.active_track_ids),
            dtype=np.int64,
        )

    def get_active_tracks(self) -> list[FeatureTrack]:

        return [
            self.tracks[track_id]
            for track_id in sorted(
                self.active_track_ids
            )
        ]

    def get_active_points(self) -> np.ndarray:

        tracks = self.get_active_tracks()

        if not tracks:
            return np.empty(
                (0, 2),
                dtype=np.float32,
            )

        return np.asarray(
            [
                track.current_point
                for track in tracks
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # ALL TRACKS
    # ------------------------------------------------------------------

    def get_tracks(self) -> list[FeatureTrack]:

        return list(
            self.tracks.values()
        )

    def num_tracks(self) -> int:

        return len(self.tracks)

    def num_active_tracks(self) -> int:

        return len(
            self.active_track_ids
        )

    # ------------------------------------------------------------------
    # TRACK QUERY
    # ------------------------------------------------------------------

    def get_track(self, track_id: int) -> FeatureTrack:

        return self.tracks[int(track_id)]

    # ------------------------------------------------------------------
    # FRAME PAIRS
    # ------------------------------------------------------------------

    def get_points(
        self,
        frame_i: int,
        frame_j: int,
    ):
        """
        Return corresponding points for frame_i -> frame_j.

        Only tracks that contain BOTH frames are returned.

        This is the critical interface for Adaptive VO.
        """

        previous_points = []
        current_points = []
        track_ids = []

        for track_id, track in self.tracks.items():

            frame_indexes = self._frame_indexes.get(track_id, None)
            if frame_indexes is None:
                continue

            if (
                frame_i not in frame_indexes
                or frame_j not in frame_indexes
            ):
                continue

            index_i = frame_indexes[frame_i]
            index_j = frame_indexes[frame_j]

            previous_points.append(
                track.points[index_i]
            )

            current_points.append(
                track.points[index_j]
            )

            track_ids.append(
                track.track_id
            )

        if not previous_points:
            return None

        return (
            np.asarray(
                previous_points,
                dtype=np.float32,
            ),
            np.asarray(
                current_points,
                dtype=np.float32,
            ),
            np.asarray(
                track_ids,
                dtype=np.int64,
            ),
        )

    # ------------------------------------------------------------------
    # STATISTICS
    # ------------------------------------------------------------------

    def get_track_length_statistics(self):

        lengths = np.asarray(
            [
                track.age
                for track in self.tracks.values()
            ],
            dtype=np.int32,
        )

        if len(lengths) == 0:
            return {
                "count": 0,
                "min": 0,
                "median": 0,
                "max": 0,
            }

        return {
            "count": len(lengths),
            "min": int(lengths.min()),
            "median": float(
                np.median(lengths)
            ),
            "max": int(lengths.max()),
        }


import cv2
import numpy as np


class LocalTrackBuilder:

    def __init__(
        self,
        detector,
        tracker,
        track_manager,
        min_distance=10.0,
        max_features=1000,
    ):
        self.detector = detector
        self.tracker = tracker
        self.track_manager = track_manager

        self.min_distance = float(
            min_distance
        )

        self.max_features = int(
            max_features
        )

    # ------------------------------------------------------------------
    # INITIALIZATION
    # ------------------------------------------------------------------

    def initialize(self, image: np.ndarray, frame_id: int):
        """
        Detect initial features and create local tracks.
        """
        points = self.detector.detect(image)

        self.track_manager.add_tracks(
            points,
            frame_id,
        )

    # ------------------------------------------------------------------
    # UPDATE
    # ------------------------------------------------------------------

    def update(
        self,
        previous_image: np.ndarray,
        current_image: np.ndarray,
        frame_id: int,
    ):
        """
        Track active features from previous frame to current frame,
        then detect replacement features.
        """

        previous_points = self.track_manager.get_active_points()
        previous_track_ids = self.track_manager.get_active_track_ids()

        # --------------------------------------------------------------
        # 1. Track existing features
        # --------------------------------------------------------------

        if len(previous_points) > 0:

            result = self.tracker.track(
                previous_image,
                current_image,
                previous_points,
            )

            current_points = result.current_points
            status = result.status

            # Valid tracked points
            valid = (
                status.astype(bool)
            )

            tracked_points = (
                current_points[valid]
            )

            tracked_track_ids = previous_track_ids[
                result.previous_indices
            ]

        else:

            tracked_points = np.empty(
                (0, 2),
                dtype=np.float32,
            )

            tracked_track_ids = np.empty(
                (0,),
                dtype=np.int64,
            )

        # --------------------------------------------------------------
        # 2. Continue surviving tracks
        # --------------------------------------------------------------

        self.track_manager.update_tracks(
            tracked_track_ids,
            tracked_points,
            frame_id,
        )

        # --------------------------------------------------------------
        # 3. Detect new features
        # --------------------------------------------------------------

        new_points = self.detector.detect(
            current_image
        )

        # --------------------------------------------------------------
        # 4. Remove points too close to existing tracks
        # --------------------------------------------------------------

        new_points = self._filter_new_points(
            new_points,
            tracked_points,
        )

        # --------------------------------------------------------------
        # 5. Limit total active tracks
        # --------------------------------------------------------------

        active_count = (
            self.track_manager.num_active_tracks()
        )

        remaining = (
            self.max_features
            - active_count
        )

        if remaining <= 0:

            new_points = np.empty(
                (0, 2),
                dtype=np.float32,
            )

        elif len(new_points) > remaining:

            new_points = new_points[
                :remaining
            ]

        # --------------------------------------------------------------
        # 6. Create new tracks
        # --------------------------------------------------------------

        if len(new_points) > 0:

            self.track_manager.add_tracks(
                new_points,
                frame_id,
            )

        return {
            "tracked": len(
                tracked_points
            ),
            "new": len(
                new_points
            ),
            "active": (
                self.track_manager
                .num_active_tracks()
            ),
            "total": (
                self.track_manager
                .num_tracks()
            ),
        }

    # ------------------------------------------------------------------
    # NEW FEATURE FILTER
    # ------------------------------------------------------------------

    def _filter_new_points(
        self,
        new_points,
        existing_points,
    ):

        if len(new_points) == 0:
            return new_points

        if len(existing_points) == 0:
            return new_points

        min_distance_sq = self.min_distance ** 2
        new_points = np.asarray(new_points, dtype=np.float32)
        existing_points = np.asarray(existing_points, dtype=np.float32)

        keep_mask = np.ones(len(new_points), dtype=bool)
        chunk_size = 512
        for start in range(0, len(new_points), chunk_size):
            chunk = new_points[start:start + chunk_size]
            diff = chunk[:, np.newaxis, :] - existing_points[np.newaxis, :, :]
            nearest_sq = np.min(np.sum(diff * diff, axis=2), axis=1)
            keep_mask[start:start + chunk_size] = nearest_sq >= min_distance_sq

        if not np.any(keep_mask):
            return np.empty((0, 2), dtype=np.float32)

        return new_points[keep_mask]