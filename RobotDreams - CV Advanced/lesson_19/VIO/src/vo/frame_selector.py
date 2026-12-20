import numpy as np
from src.dataset.models import CandidatePair
import cv2


class FramePairProvider:

    def __init__(self, tracks):
        self.tracks = tracks

    def get_points(self, frame_i, frame_j):
        result = self.tracks.get_points(
            frame_i,
            frame_j,
        )

        if result is None:
            return None

        previous_points, current_points, track_ids = result

        return (
            previous_points,
            current_points,
            track_ids,
        )


class AdaptiveFrameSelector:

    def __init__(
        self,
        pose_estimator,
        min_frame_gap=1,
        max_frame_gap=10,
        recovery_max_frame_gap=30,
        target_parallax_deg=2.0,
        parallax_sigma_deg=1.0,
        quality_weight=0.65,
        parallax_weight=0.35,
        enable_current_frame_early_accept=True
    ):
        self.pose_estimator = pose_estimator

        self.min_frame_gap = int(
            min_frame_gap
        )

        self.max_frame_gap = int(
            max_frame_gap
        )

        self.recovery_max_frame_gap = int(
            recovery_max_frame_gap
        )

        self.target_parallax_deg = float(
            target_parallax_deg
        )

        self.parallax_sigma_deg = float(
            parallax_sigma_deg
        )

        self.quality_weight = float(
            quality_weight
        )

        self.parallax_weight = float(
            parallax_weight
        )

        self.enable_current_frame_early_accept = bool(
            enable_current_frame_early_accept
        )

        if not np.isclose(
            self.quality_weight
            + self.parallax_weight,
            1.0,
        ):
            raise ValueError(
                "quality_weight + parallax_weight "
                "must equal 1.0."
            )

        if self.min_frame_gap <= 0:
            raise ValueError(
                "self.min_frame_gap must be > 0."
            )

        if self.max_frame_gap < self.min_frame_gap:
            raise ValueError(
                "self.max_frame_gap must be "
                ">= self.min_frame_gap."
            )

        if (
            self.recovery_max_frame_gap
            < self.max_frame_gap
        ):
            raise ValueError(
                "self.recovery_max_frame_gap must be "
                ">= self.max_frame_gap."
            )

    # ==============================================================================================
    # PARALLAX UTILITY
    # ==============================================================================================

    def compute_parallax_utility(
        self,
        parallax_deg,
    ):
        error = (
            parallax_deg
            - self.target_parallax_deg
        )

        utility = np.exp(
            -0.5
            * (
                error
                / self.parallax_sigma_deg
            ) ** 2
        )

        return float(
            np.clip(
                utility,
                0.0,
                1.0,
            )
        )

    # ==============================================================================================
    # SELECTION SCORE
    # ==============================================================================================

    def compute_selection_score(
        self,
        quality_score,
        parallax_deg,
    ):
        parallax_utility = (
            self.compute_parallax_utility(
                parallax_deg
            )
        )

        selection_score = (
            self.quality_weight
            * quality_score
            +
            self.parallax_weight
            * parallax_utility
        )

        return float(
            selection_score
        )

    # ==============================================================================================
    # AVAILABLE GAP BOUNDARY
    # ==============================================================================================

    def _get_available_gap_limit(
        self,
        frame_i,
        max_gap,
        max_available_frame,
    ):
        """
        Return the largest candidate gap that can currently
        exist in the realtime pipeline.

        Without an explicit realtime boundary:

            max_gap

        With an explicit realtime boundary:

            min(
                max_gap,
                max_available_frame - frame_i
            )

        This is the core Production Fix #1.
        """

        if max_available_frame is None:

            return int(
                max_gap
            )

        max_available_frame = int(
            max_available_frame
        )

        frame_i = int(
            frame_i
        )

        available_gap = (
            max_available_frame
            - frame_i
        )

        return int(
            min(
                max_gap,
                available_gap,
            )
        )

    # ==============================================================================================
    # CANDIDATE EVALUATION
    # ==============================================================================================

    def _evaluate_candidate(
        self,
        frame_i,
        frame_j,
        image_shape,
        get_points,
        search_phase,
    ):
        pair = get_points(
            frame_i,
            frame_j,
        )

        if pair is None:
            return None

        (
            previous_points,
            current_points,
            track_ids,
        ) = pair

        if (
            len(previous_points)
            < self.pose_estimator.min_tracks
        ):
            return None

        try:
            result = self.pose_estimator.estimate(
                frame_i=frame_i,
                frame_j=frame_j,
                previous_points=previous_points,
                current_points=current_points,
                image_shape=image_shape,
            )
        except (ValueError, RuntimeError, cv2.error):
            return None

        if result is None:
            return None

        quality = result.quality

        if not bool(quality.is_valid):
            return None

        selection_score = (
            self.compute_selection_score(
                quality_score=
                    quality.quality_score,

                parallax_deg=
                    quality.parallax_median_deg,
            )
        )

        parallax_utility = (
            self.compute_parallax_utility(
                quality.parallax_median_deg
            )
        )

        return CandidatePair(
            frame_j=frame_j,
            result=result,
            selection_score=selection_score,
            parallax_utility=parallax_utility,
            track_ids=track_ids,
            search_phase=search_phase,
        )

    # ==============================================================================================
    # SELECT
    # ==============================================================================================

    def select(
            self,
            frame_i,
            image_shape,
            get_points,
            max_available_frame=None,
    ):
        """
        Select the best available frame relative to frame_i.

        Production Optimization #2:
            If the current realtime frame is available and produces
            a valid pose, accept it immediately.

        Safety property:
            If the current realtime frame is invalid, the original
            exhaustive primary/recovery selection logic is preserved.

        Feature flag:
            enable_current_frame_early_accept=False
                -> original exhaustive behavior

            enable_current_frame_early_accept=True
                -> current-frame-first early accept
                   with exhaustive fallback
        """

        frame_i = int(frame_i)

        # ==============================================================================================
        # DETERMINE REALTIME BOUNDARY
        # ==============================================================================================

        if max_available_frame is None:
            max_available_frame = frame_i

        max_available_frame = int(
            max_available_frame
        )

        if max_available_frame < frame_i:
            raise ValueError(
                "max_available_frame cannot be "
                "smaller than frame_i."
            )

        # ==============================================================================================
        # CURRENT-FRAME EVALUATION STATE
        #
        # Important:
        #
        # We only skip the current frame during the original exhaustive
        # search if the current frame was already evaluated by the
        # early-accept fast path.
        #
        # This preserves exact baseline behavior when:
        #
        #     enable_current_frame_early_accept=False
        # ==============================================================================================

        current_frame_evaluated = False

        # ==============================================================================================
        # FAST PATH — CURRENT REALTIME FRAME
        # ==============================================================================================

        if self.enable_current_frame_early_accept:

            current_gap = (
                    max_available_frame
                    - frame_i
            )

            if current_gap >= self.min_frame_gap:

                current_candidate = (
                    self._evaluate_candidate(
                        frame_i=frame_i,
                        frame_j=max_available_frame,
                        image_shape=image_shape,
                        get_points=get_points,
                        search_phase="current",
                    )
                )

                current_frame_evaluated = True

                if (
                        current_candidate is not None
                        and current_candidate.result.quality.is_valid
                ):
                    return {
                        "best":
                            current_candidate,

                        "candidates":
                            [current_candidate],

                        "search_phase":
                            "current",

                        "recovery_used":
                            False,

                        "early_accept":
                            True,
                    }

        # ==============================================================================================
        # ORIGINAL PRIMARY SEARCH
        #
        # IMPORTANT:
        # This block MUST remain outside the early-accept flag.
        #
        # Therefore:
        #
        #     early_accept=False
        #
        # still executes the complete original search.
        # ==============================================================================================

        primary_max_gap = (
            self._get_available_gap_limit(
                frame_i=frame_i,
                max_gap=self.max_frame_gap,
                max_available_frame=max_available_frame,
            )
        )

        primary_candidates = []

        if (
                primary_max_gap
                >= self.min_frame_gap
        ):

            for gap in range(
                    self.min_frame_gap,
                    primary_max_gap + 1,
            ):

                frame_j = (
                        frame_i
                        + gap
                )

                # If current frame was already evaluated by the
                # early-accept path, do not evaluate it again.
                #
                # If early accept is disabled, current_frame_evaluated
                # is False, so the baseline evaluates it normally.
                if (
                        current_frame_evaluated
                        and frame_j == max_available_frame
                ):
                    continue

                candidate = (
                    self._evaluate_candidate(
                        frame_i=frame_i,
                        frame_j=frame_j,
                        image_shape=image_shape,
                        get_points=get_points,
                        search_phase="primary",
                    )
                )

                if candidate is not None:
                    primary_candidates.append(
                        candidate
                    )

        # ==============================================================================================
        # PRIMARY VALID
        # ==============================================================================================

        primary_valid = [
            candidate
            for candidate in primary_candidates
            if candidate.result.quality.is_valid
        ]

        if primary_valid:
            primary_valid.sort(
                key=lambda candidate:
                candidate.selection_score,
                reverse=True,
            )

            return {
                "best":
                    primary_valid[0],

                "candidates":
                    primary_candidates,

                "search_phase":
                    "primary",

                "recovery_used":
                    False,

                "early_accept":
                    False,
            }

        # ==============================================================================================
        # RECOVERY SEARCH
        # ==============================================================================================

        recovery_min_gap = (
                self.max_frame_gap
                + 1
        )

        recovery_max_gap = (
            self._get_available_gap_limit(
                frame_i=frame_i,
                max_gap=self.recovery_max_frame_gap,
                max_available_frame=max_available_frame,
            )
        )

        recovery_candidates = []

        if (
                recovery_max_gap
                >= recovery_min_gap
        ):

            for gap in range(
                    recovery_min_gap,
                    recovery_max_gap + 1,
            ):

                frame_j = (
                        frame_i
                        + gap
                )

                # Same rule as primary search:
                # skip only if current frame was already evaluated
                # by the early-accept path.
                if (
                        current_frame_evaluated
                        and frame_j == max_available_frame
                ):
                    continue

                candidate = (
                    self._evaluate_candidate(
                        frame_i=frame_i,
                        frame_j=frame_j,
                        image_shape=image_shape,
                        get_points=get_points,
                        search_phase="recovery",
                    )
                )

                if candidate is not None:
                    recovery_candidates.append(
                        candidate
                    )

        # ==============================================================================================
        # RECOVERY VALID
        # ==============================================================================================

        recovery_valid = [
            candidate
            for candidate in recovery_candidates
            if candidate.result.quality.is_valid
        ]

        if recovery_valid:
            recovery_valid.sort(
                key=lambda candidate:
                candidate.selection_score,
                reverse=True,
            )

            all_candidates = (
                    primary_candidates
                    + recovery_candidates
            )

            return {
                "best":
                    recovery_valid[0],

                "candidates":
                    all_candidates,

                "search_phase":
                    "recovery",

                "recovery_used":
                    True,

                "early_accept":
                    False,
            }

        # ==============================================================================================
        # COMPLETE FAILURE
        # ==============================================================================================

        all_candidates = (
                primary_candidates
                + recovery_candidates
        )

        return {
            "best":
                None,
            "candidates":
                all_candidates,
            "search_phase":
                "failed",
            "recovery_used":
                True,
            "early_accept":
                False,
        }