import cv2
import numpy as np
from src.dataset.models import RelativePoseQuality, RelativePoseResult


class RelativePoseEstimator:

    def __init__(
        self,
        geometry,
        min_tracks=100,
        min_essential_inliers=50,
        min_essential_inlier_ratio=0.30,
        min_pose_inlier_ratio=0.50,
        min_parallax_deg=0.5,
        max_reprojection_median=0.005,
        min_cheirality_ratio=0.7,
    ):
        self.geometry = geometry

        self.min_tracks = int(min_tracks)
        self.min_essential_inliers = int(min_essential_inliers)
        self.min_essential_inlier_ratio = float(min_essential_inlier_ratio)
        self.min_pose_inlier_ratio = float(min_pose_inlier_ratio)
        self.min_parallax_deg = float(min_parallax_deg)
        self.max_reprojection_median = float(max_reprojection_median)
        self.min_cheirality_ratio = float(min_cheirality_ratio)

    @staticmethod
    def rotation_angle_degrees(R):
        trace = np.trace(R)

        cos_angle = (trace - 1.0) / 2.0
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        return np.degrees(np.arccos(cos_angle))

    @staticmethod
    def project_normalized(points_3d, R, t):
        transformed = R @ points_3d + t.reshape(3, 1)

        z = transformed[2]

        projected = transformed[:2] / z

        return projected

    @staticmethod
    def compute_triangulation_parallax(
            points_3d,
            R,
            t,
    ):
        """
        Compute triangulation-based angular parallax.

        points_3d are expressed in camera-1 coordinates.
        """

        # --------------------------------------------------------
        # Camera 1 center
        # --------------------------------------------------------

        camera1_center = np.zeros(3)

        # --------------------------------------------------------
        # Camera 2 center
        #
        # X2 = R X1 + t
        #
        # Camera center in camera-1 coordinates:
        #
        # C2 = -R^T t
        # --------------------------------------------------------

        camera2_center = -R.T @ t.reshape(3)

        # --------------------------------------------------------
        # Vectors from camera centers to 3D points
        # --------------------------------------------------------

        ray1 = (
                points_3d.T
                - camera1_center
        )

        ray2 = (
                points_3d.T
                - camera2_center
        )

        # --------------------------------------------------------
        # Normalize
        # --------------------------------------------------------

        ray1_norm = np.linalg.norm(
            ray1,
            axis=1,
            keepdims=True,
        )

        ray2_norm = np.linalg.norm(
            ray2,
            axis=1,
            keepdims=True,
        )

        valid = (
                (ray1_norm[:, 0] > 1e-12)
                &
                (ray2_norm[:, 0] > 1e-12)
        )

        ray1 = (
                ray1[valid]
                / ray1_norm[valid]
        )

        ray2 = (
                ray2[valid]
                / ray2_norm[valid]
        )

        # --------------------------------------------------------
        # Angular difference
        # --------------------------------------------------------

        cos_angles = np.sum(
            ray1 * ray2,
            axis=1,
        )

        cos_angles = np.clip(
            cos_angles,
            -1.0,
            1.0,
        )

        angles_deg = np.degrees(
            np.arccos(cos_angles)
        )

        return angles_deg

    def estimate(
        self,
        frame_i,
        frame_j,
        previous_points,
        current_points,
        image_shape,
        margin=200,
    ):
        """
        Estimate relative pose between frame_i and frame_j.
        """

        tracks = len(previous_points)

        if tracks < self.min_tracks:
            return None

        # --------------------------------------------------
        # 1. Margin filtering
        # --------------------------------------------------

        (
            previous_filtered,
            current_filtered,
            valid_mask,
        ) = self.geometry.filter_points_by_margin(
            previous_points,
            current_points,
            image_shape,
            margin=margin,
        )

        if len(previous_filtered) < self.min_tracks:
            return None

        # --------------------------------------------------
        # 2. Undistortion / normalization
        # --------------------------------------------------

        previous_normalized = (
            self.geometry.undistort_points(
                previous_filtered
            )
        )

        current_normalized = (
            self.geometry.undistort_points(
                current_filtered
            )
        )

        # --------------------------------------------------
        # 3. Essential matrix
        # --------------------------------------------------

        E, essential_mask = (
            self.geometry.find_essential_matrix(
                previous_normalized,
                current_normalized,
            )
        )

        essential_mask = (
            essential_mask.reshape(-1).astype(bool)
        )

        essential_inliers = np.sum(
            essential_mask
        )

        essential_inlier_ratio = (
            essential_inliers /
            len(previous_normalized)
        )

        if essential_inliers < self.min_essential_inliers:
            return None

        if essential_inlier_ratio < self.min_essential_inlier_ratio:
            return None

        # --------------------------------------------------
        # 4. Keep E-inliers
        # --------------------------------------------------

        previous_inliers = (
            previous_normalized[essential_mask]
        )

        current_inliers = (
            current_normalized[essential_mask]
        )

        # --------------------------------------------------
        # 5. Recover pose
        # --------------------------------------------------

        (
            pose_inliers,
            R,
            t,
            pose_mask,
            triangulated_points,
        ) = cv2.recoverPose(
            E,
            previous_inliers,
            current_inliers,
            cameraMatrix=np.eye(3),
            mask=np.ones(
                (len(previous_inliers), 1),
                dtype=np.uint8,
            ),
            distanceThresh=1e6,
        )

        pose_mask = (
            pose_mask.reshape(-1).astype(bool)
        )

        pose_inlier_count = int(
            np.sum(pose_mask)
        )

        pose_inlier_ratio = (
            pose_inlier_count /
            essential_inliers
        )

        if pose_inlier_ratio < self.min_pose_inlier_ratio:
            return None

        # --------------------------------------------------
        # 6. Triangulated points
        # --------------------------------------------------

        points_3d = (
            triangulated_points[:3]
            / triangulated_points[3]
        )

        Z1 = points_3d[2]

        points_camera2 = (
            R @ points_3d
            + t.reshape(3, 1)
        )

        Z2 = points_camera2[2]

        positive_depth = (
            (Z1 > 0)
            & (Z2 > 0)
        )

        cheirality_ratio = (
            np.sum(positive_depth)
            / len(points_3d.T)
        )

        # --------------------------------------------------
        # 7. Reprojection
        # --------------------------------------------------

        projected_1 = (
            points_3d[:2]
            / points_3d[2]
        ).T

        projected_2 = (
            self.project_normalized(
                points_3d,
                R,
                t,
            ).T
        )

        error_1 = np.linalg.norm(
            projected_1 - previous_inliers,
            axis=1,
        )

        error_2 = np.linalg.norm(
            projected_2 - current_inliers,
            axis=1,
        )

        reprojection_error = np.maximum(
            error_1,
            error_2,
        )

        reprojection_median = float(
            np.median(reprojection_error)
        )

        reprojection_p95 = float(
            np.percentile(
                reprojection_error,
                95,
            )
        )

        # --------------------------------------------------
        # 8. Parallax
        # --------------------------------------------------

        parallax = (
            self.compute_triangulation_parallax(
                points_3d,
                R,
                t,
            )
        )

        parallax_median_deg = float(
            np.median(parallax)
        )

        # --------------------------------------------------
        # 9. Rotation
        # --------------------------------------------------

        rotation_deg = (
            self.rotation_angle_degrees(R)
        )

        # --------------------------------------------------
        # 10. Quality
        # --------------------------------------------------

        is_valid = (
            essential_inliers >= self.min_essential_inliers
            and essential_inlier_ratio >= self.min_essential_inlier_ratio
            and pose_inlier_count >= self.min_essential_inliers
            and pose_inlier_ratio >= self.min_pose_inlier_ratio
            and parallax_median_deg >= self.min_parallax_deg
            and reprojection_median <= self.max_reprojection_median
            and cheirality_ratio >= self.min_cheirality_ratio
        )

        # --------------------------------------------------
        # 11. Score
        # --------------------------------------------------

        score = self.compute_quality_score(
            essential_inlier_ratio,
            pose_inlier_ratio,
            parallax_median_deg,
            reprojection_median,
            cheirality_ratio,
        )

        quality = RelativePoseQuality(
            frame_i=frame_i,
            frame_j=frame_j,

            tracks=tracks,

            essential_inliers=essential_inliers,
            essential_inlier_ratio=essential_inlier_ratio,

            pose_inliers=pose_inlier_count,
            pose_inlier_ratio=pose_inlier_ratio,

            rotation_deg=rotation_deg,
            translation_norm=float(
                np.linalg.norm(t)
            ),

            parallax_median_deg=parallax_median_deg,

            reprojection_median=reprojection_median,
            reprojection_p95=reprojection_p95,

            cheirality_ratio=cheirality_ratio,

            quality_score=score,
            is_valid=is_valid,
        )

        return RelativePoseResult(
            rotation=R,
            translation=t.reshape(3),

            essential_matrix=E,

            quality=quality,

            previous_points=previous_filtered,
            current_points=current_filtered,

            essential_mask=essential_mask,
            pose_mask=pose_mask,

            triangulated_points=triangulated_points,
        )

    @staticmethod
    def compute_quality_score(
        essential_inlier_ratio,
        pose_inlier_ratio,
        parallax_median_deg,
        reprojection_median,
        cheirality_ratio,
    ):
        """
        Heuristic score.

        Higher is better.
        """

        parallax_score = np.clip(
            parallax_median_deg / 5.0,
            0.0,
            1.0,
        )

        reprojection_score = np.exp(
            -reprojection_median / 0.002
        )

        score = (
            0.25 * essential_inlier_ratio
            +
            0.20 * pose_inlier_ratio
            +
            0.20 * parallax_score
            +
            0.20 * reprojection_score
            +
            0.15 * cheirality_ratio
        )

        return float(score)