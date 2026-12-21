from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class MetricSummary:
    mean: float
    median: float
    rmse: float
    p95: float
    max: float
    final: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize(errors: np.ndarray, final: float | None = None) -> MetricSummary:
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    finite = errors[np.isfinite(errors)]
    if finite.size == 0:
        return MetricSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if final is None:
        final = float(finite[-1])
    return MetricSummary(
        mean=float(np.mean(finite)),
        median=float(np.median(finite)),
        rmse=float(np.sqrt(np.mean(finite * finite))),
        p95=float(np.percentile(finite, 95)),
        max=float(np.max(finite)),
        final=float(final),
    )


def sim3_align(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Umeyama alignment: target ~= scale * source @ R.T + translation."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("Alignment requires at least three paired (N, 3) positions")

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    xs = source - source_center
    yt = target - target_center

    covariance = (xs.T @ yt) / len(source)
    u, _, vt = np.linalg.svd(covariance)
    s = u @ vt
    if np.linalg.det(s) < 0:
        u[:, -1] *= -1
        s = u @ vt

    scale = np.sqrt(np.sum(yt * yt)) / np.sqrt(np.sum(xs * xs))
    translation = target_center - scale * (s @ source_center)
    return s, float(scale), translation


def apply_alignment(
    points: np.ndarray, rotation: np.ndarray, scale: float, translation: np.ndarray
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return (scale * (rotation @ points.T)).T + translation


def rotation_from_euler_degrees(yaw: float, pitch: float, roll: float) -> np.ndarray:
    yaw, pitch, roll = np.deg2rad([yaw, pitch, roll])
    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    ry = np.array(
        [
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)],
        ]
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
    )
    return rz @ ry @ rx


def rotation_error_deg(r_estimate: np.ndarray, r_reference: np.ndarray) -> float:
    relative = r_estimate.T @ r_reference
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


class ValidationMetrics:
    """ATE and relative-pose metrics against sparse Zurich GroundTruthAGL rows."""

    def __init__(
        self,
        ground_truth: pd.DataFrame,
        camera_frames: list,
        frame_start: int = 0,
        frame_end: int | None = None,
    ):
        self.ground_truth = ground_truth
        self.camera_frames = camera_frames
        self.frame_start = int(frame_start)
        self.frame_end = len(camera_frames) - 1 if frame_end is None else int(frame_end)

    def evaluate(self, records: Iterable[Mapping[str, object]]) -> dict:
        records = [
            dict(row)
            for row in records
            if self.frame_start <= int(str(row["frame_id"])) <= self.frame_end
        ]
        if not records:
            raise ValueError("No trajectory records in the validation frame range")

        gt = self.ground_truth.copy()
        gt["imgid"] = gt["imgid"].astype(int)
        gt = gt[(gt["imgid"] >= int(self.camera_frames[self.frame_start].image_id))]
        gt = gt[
            (
                gt["imgid"]
                <= int(
                    self.camera_frames[
                        min(self.frame_end, len(self.camera_frames) - 1)
                    ].image_id
                )
            )
        ]

        record_by_image = {}
        for record in records:
            frame_id = int(str(record["frame_id"]))
            if frame_id < len(self.camera_frames):
                record_by_image[int(self.camera_frames[frame_id].image_id)] = record

        matched_gt = gt[gt["imgid"].isin(record_by_image.keys())].copy()
        if len(matched_gt) < 3:
            raise ValueError(
                "At least three exact ground-truth image matches are required for Sim(3) alignment"
            )

        source = np.asarray(
            [
                [
                    float(str(record_by_image[int(row.imgid)]["px"])),
                    float(str(record_by_image[int(row.imgid)]["py"])),
                    float(str(record_by_image[int(row.imgid)]["pz"])),
                ]
                for row in matched_gt.itertuples()
            ],
            dtype=np.float64,
        )
        target = matched_gt[["x_gt", "y_gt", "z_gt"]].to_numpy(dtype=np.float64)

        r_align, scale, translation = sim3_align(source, target)
        aligned_errors = []
        aligned_positions = []
        for record in records:
            frame_id = int(str(record["frame_id"]))
            if frame_id >= len(self.camera_frames):
                continue
            point = np.array(
                [
                    float(str(record["px"])),
                    float(str(record["py"])),
                    float(str(record["pz"])),
                ],
                dtype=np.float64,
            )
            aligned = apply_alignment(point.reshape(1, 3), r_align, scale, translation)[
                0
            ]
            aligned_positions.append(
                (int(self.camera_frames[frame_id].image_id), aligned)
            )

            gt_row = matched_gt[
                matched_gt["imgid"] == int(self.camera_frames[frame_id].image_id)
            ]
            if len(gt_row):
                gt_point = gt_row[["x_gt", "y_gt", "z_gt"]].to_numpy(dtype=np.float64)[
                    0
                ]
                aligned_errors.append(float(np.linalg.norm(aligned - gt_point)))

        ate_errors = np.asarray(aligned_errors, dtype=np.float64)
        final_error = ate_errors[-1] if ate_errors.size else 0.0

        relative_translation_errors = []
        relative_rotation_errors = []
        for gt_i, gt_j in zip(
            matched_gt.iloc[:-1].itertuples(), matched_gt.iloc[1:].itertuples()
        ):
            image_i = int(gt_i.imgid)
            image_j = int(gt_j.imgid)
            if image_i not in record_by_image or image_j not in record_by_image:
                continue

            estimated_i = np.array(
                [
                    float(record_by_image[image_i]["px"]),
                    float(record_by_image[image_i]["py"]),
                    float(record_by_image[image_i]["pz"]),
                ]
            )
            estimated_j = np.array(
                [
                    float(record_by_image[image_j]["px"]),
                    float(record_by_image[image_j]["py"]),
                    float(record_by_image[image_j]["pz"]),
                ]
            )
            estimated_i = apply_alignment(
                estimated_i.reshape(1, 3), r_align, scale, translation
            )[0]
            estimated_j = apply_alignment(
                estimated_j.reshape(1, 3), r_align, scale, translation
            )[0]

            gt_i_pos = np.array([gt_i.x_gt, gt_i.y_gt, gt_i.z_gt])
            gt_j_pos = np.array([gt_j.x_gt, gt_j.y_gt, gt_j.z_gt])
            gt_delta = gt_j_pos - gt_i_pos
            estimated_delta = estimated_j - estimated_i
            relative_translation_errors.append(
                float(np.linalg.norm(estimated_delta - gt_delta))
            )

            if "r00" in record_by_image[image_i] and "r00" in record_by_image[image_j]:
                r_est_i = np.array(
                    [
                        [
                            record_by_image[image_i][f"r{row}{column}"]
                            for column in range(3)
                        ]
                        for row in range(3)
                    ],
                    dtype=np.float64,
                )
                r_est_j = np.array(
                    [
                        [
                            record_by_image[image_j][f"r{row}{column}"]
                            for column in range(3)
                        ]
                        for row in range(3)
                    ],
                    dtype=np.float64,
                )
                r_gt_i = rotation_from_euler_degrees(
                    gt_i.omega_gt, gt_i.phi_gt, gt_i.kappa_gt
                )
                r_gt_j = rotation_from_euler_degrees(
                    gt_j.omega_gt, gt_j.phi_gt, gt_j.kappa_gt
                )
                est_relative = r_est_i.T @ r_est_j
                gt_relative = r_gt_i.T @ r_gt_j
                relative_rotation_errors.append(
                    rotation_error_deg(est_relative, gt_relative)
                )

        return {
            "frame_range": [self.frame_start, self.frame_end],
            "matched_ground_truth_frames": len(matched_gt),
            "sim3_scale": float(scale),
            "absolute_translation_error": summarize(ate_errors, final_error).to_dict(),
            "relative_translation_error": summarize(
                np.asarray(relative_translation_errors)
            ).to_dict(),
            "relative_rotation_error_deg": summarize(
                np.asarray(relative_rotation_errors)
            ).to_dict(),
        }
