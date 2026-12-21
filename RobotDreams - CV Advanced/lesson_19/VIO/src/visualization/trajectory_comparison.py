from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from src.validation import apply_alignment, sim3_align


class TrajectoryComparison:
    """Reusable headless/batch plotting API for VO and VIO trajectories."""

    def __init__(self, title: str = "Zurich MAV Trajectory"):
        self.title = title

    @staticmethod
    def _float(row: Mapping[str, object], key: str, default: float = 0.0) -> float:
        try:
            return float(str(row.get(key, default)))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _finite_positions(
        records: Iterable[Mapping[str, object]], mode: str | None = None
    ) -> np.ndarray:
        rows = [row for row in records if mode is None or row.get("mode") == mode]
        if not rows:
            return np.empty((0, 3), dtype=np.float64)
        positions = np.asarray(
            [
                [
                    TrajectoryComparison._float(row, "px"),
                    TrajectoryComparison._float(row, "py"),
                    TrajectoryComparison._float(row, "pz"),
                ]
                for row in rows
            ],
            dtype=np.float64,
        )
        finite = np.all(np.isfinite(positions), axis=1)
        return positions[finite]

    @classmethod
    def from_csv(cls, path: str | Path, title: str = "Zurich MAV Trajectory"):
        with Path(path).open("r", newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        return cls(title=title), records

    def plot_2d(
        self,
        records: Iterable[Mapping[str, object]],
        output: str | Path,
        ground_truth: np.ndarray | None = None,
    ) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(9, 7))
        for mode, color in (("vo", "tab:orange"), ("vio", "tab:blue")):
            positions = self._finite_positions(records, mode)
            if len(positions):
                ax.plot(
                    positions[:, 0], positions[:, 1], color=color, label=mode.upper()
                )

        if ground_truth is not None:
            ground_truth = np.asarray(ground_truth, dtype=np.float64)
            if ground_truth.shape[1] == 3 and len(ground_truth):
                ax.plot(
                    ground_truth[:, 0], ground_truth[:, 1], "k--", label="Ground Truth"
                )

        ax.set_title(self.title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
        return output

    def plot_3d(
        self,
        records: Iterable[Mapping[str, object]],
        output: str | Path,
        ground_truth: np.ndarray | None = None,
    ) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        for mode, color in (("vo", "tab:orange"), ("vio", "tab:blue")):
            positions = self._finite_positions(records, mode)
            if len(positions):
                ax.plot(
                    positions[:, 0],
                    positions[:, 1],
                    positions[:, 2],
                    color=color,
                    label=mode.upper(),
                )

        if ground_truth is not None:
            ground_truth = np.asarray(ground_truth, dtype=np.float64)
            if ground_truth.shape[1] == 3 and len(ground_truth):
                ax.plot(
                    ground_truth[:, 0],
                    ground_truth[:, 1],
                    ground_truth[:, 2],
                    "k--",
                    label="Ground Truth",
                )

        ax.set_title(self.title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
        return output

    def plot_3d_plotly(
        self,
        records: Iterable[Mapping[str, object]],
        output: str | Path,
        ground_truth: Mapping[int, np.ndarray] | np.ndarray | None = None,
    ) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        records = list(records)

        fig = go.Figure()

        gt_positions = np.empty((0, 3), dtype=np.float64)
        gt_mapping: Mapping[int, np.ndarray] = {}
        if isinstance(ground_truth, Mapping):
            gt_mapping = ground_truth
            gt_positions = np.asarray(
                [
                    np.asarray(position, dtype=np.float64)
                    for position in ground_truth.values()
                ],
                dtype=np.float64,
            )
        elif ground_truth is not None:
            gt_positions = np.asarray(ground_truth, dtype=np.float64)

        for mode, color, name in (
            ("vio", "#2563eb", "Predicted VIO"),
            ("vo", "#f97316", "Predicted VO"),
            ("imu", "#16a34a", "Predicted IMU"),
        ):
            mode_rows = [row for row in records if row.get("mode") == mode]
            if not mode_rows:
                continue

            positions = np.asarray(
                [
                    [
                        self._float(row, "px"),
                        self._float(row, "py"),
                        self._float(row, "pz"),
                    ]
                    for row in mode_rows
                ],
                dtype=np.float64,
            )
            finite = np.all(np.isfinite(positions), axis=1)
            positions = positions[finite]
            mode_rows = [row for row, keep in zip(mode_rows, finite) if keep]

            if len(gt_mapping) >= 3:
                matched_source = []
                matched_target = []
                for row, position in zip(mode_rows, positions):
                    frame_id = int(str(row["frame_id"]))
                    target = gt_mapping.get(frame_id)
                    if target is not None:
                        matched_source.append(position)
                        matched_target.append(np.asarray(target, dtype=np.float64))

                if len(matched_source) >= 3:
                    source = np.asarray(matched_source, dtype=np.float64)
                    target = np.asarray(matched_target, dtype=np.float64)
                    rotation, scale, translation = sim3_align(source, target)
                    positions = apply_alignment(positions, rotation, scale, translation)

            hover_text = [
                f"Aligned {name}<br>Ground-truth X: {position[0]:.3f}<br>Ground-truth Y: {position[1]:.3f}<br>Ground-truth Z: {position[2]:.3f}"
                for position in positions
            ]
            fig.add_trace(
                go.Scatter3d(
                    x=positions[:, 0],
                    y=positions[:, 1],
                    z=positions[:, 2],
                    mode="lines+markers",
                    name=name,
                    line={"color": color, "width": 5},
                    marker={"color": color, "size": 2},
                    text=hover_text,
                    hovertemplate="%{text}<extra></extra>",
                )
            )

        if gt_positions.size:
            fig.add_trace(
                go.Scatter3d(
                    x=gt_positions[:, 0],
                    y=gt_positions[:, 1],
                    z=gt_positions[:, 2],
                    mode="lines+markers",
                    name="Ground Truth",
                    line={"color": "#111827", "width": 5, "dash": "dash"},
                    marker={"color": "#111827", "size": 3},
                    hovertemplate="Ground Truth<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>",
                )
            )

        fig.update_layout(
            title=self.title,
            scene={
                "xaxis_title": "X",
                "yaxis_title": "Y",
                "zaxis_title": "Z",
                "aspectmode": "data",
            },
            legend={"x": 0.01, "y": 0.99},
            template="plotly_white",
            margin={"l": 0, "r": 0, "t": 50, "b": 0},
        )
        fig.write_html(str(output), include_plotlyjs=True, full_html=True)
        return output

    def plot_diagnostics(
        self,
        records: Iterable[Mapping[str, object]],
        output: str | Path,
    ) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        records = list(records)

        vio = [row for row in records if row.get("mode") == "vio"]
        timestamps = np.asarray(
            [TrajectoryComparison._float(row, "timestamp") for row in vio],
            dtype=np.float64,
        )

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        if vio:
            velocity = np.asarray(
                [
                    [
                        TrajectoryComparison._float(row, "vx"),
                        TrajectoryComparison._float(row, "vy"),
                        TrajectoryComparison._float(row, "vz"),
                    ]
                    for row in vio
                ],
                dtype=np.float64,
            )
            velocity_norm = np.linalg.norm(velocity, axis=1)
            axes[0, 0].plot(timestamps, velocity_norm, color="tab:blue")

            accel_bias = np.asarray(
                [
                    [
                        TrajectoryComparison._float(row, "accel_bias_x"),
                        TrajectoryComparison._float(row, "accel_bias_y"),
                        TrajectoryComparison._float(row, "accel_bias_z"),
                    ]
                    for row in vio
                ],
                dtype=np.float64,
            )
            axes[0, 1].plot(timestamps, accel_bias[:, 0], label="ba_x")
            axes[0, 1].plot(timestamps, accel_bias[:, 1], label="ba_y")
            axes[0, 1].plot(timestamps, accel_bias[:, 2], label="ba_z")
            axes[0, 1].legend()

            gyro_bias = np.asarray(
                [
                    [
                        TrajectoryComparison._float(row, "gyro_bias_x"),
                        TrajectoryComparison._float(row, "gyro_bias_y"),
                        TrajectoryComparison._float(row, "gyro_bias_z"),
                    ]
                    for row in vio
                ],
                dtype=np.float64,
            )
            axes[1, 0].plot(timestamps, gyro_bias[:, 0], label="bg_x")
            axes[1, 0].plot(timestamps, gyro_bias[:, 1], label="bg_y")
            axes[1, 0].plot(timestamps, gyro_bias[:, 2], label="bg_z")
            axes[1, 0].legend()

            mahalanobis = [
                TrajectoryComparison._float(row, "update_mahalanobis", np.nan)
                for row in vio
            ]
            covariance_trace = [
                TrajectoryComparison._float(row, "covariance_trace", np.nan)
                for row in vio
            ]
            axes[1, 1].plot(
                timestamps, mahalanobis, color="tab:red", label="Mahalanobis"
            )
            axes[1, 1].plot(
                timestamps,
                covariance_trace,
                color="tab:purple",
                label="Covariance trace",
            )
            axes[1, 1].legend()

        axes[0, 0].set_title("Velocity Norm")
        axes[0, 1].set_title("Accelerometer Bias")
        axes[1, 0].set_title("Gyroscope Bias")
        axes[1, 1].set_title("VO Innovation Mahalanobis")
        for ax in axes.flat:
            ax.set_xlabel("Timestamp [s]")
            ax.grid(True, alpha=0.25)

        fig.suptitle(self.title)
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
        return output

    @staticmethod
    def export_summary(path: str | Path, summary: Mapping[str, object]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return path
