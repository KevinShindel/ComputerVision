from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from src.dataset.loader import DatasetNotFoundError, ZurichMAVDataset
from src.dataset.models import (
    CameraPose,
    EssentialMatrixConfig,
    FeatureDetectionConfig,
    FeatureTrackingConfig,
)
from src.validation import ValidationMetrics
from src.vio.bias_preintegration import BiasAwareIMUPreintegrator
from src.vio.estimator import FullVIOEstimator, VIOEstimatorConfig
from src.visualization.realtime_vio import RealtimeVIO
from src.visualization.trajectory_comparison import TrajectoryComparison
from src.vo.features import FeatureDetector
from src.vo.frame_selector import AdaptiveFrameSelector, FramePairProvider
from src.vo.geometry import VisualGeometry
from src.vo.local_tracks import LocalTrackBuilder, LocalTrackManager
from src.vo.odometry import MonocularVO
from src.vo.relative_pose import RelativePoseEstimator
from src.vo.tracking import FeatureTracker


def apply_frame_range(
    camera_frames: list,
    start_frame: int = 0,
    end_frame: int | None = None,
    max_frames: int | None = None,
) -> list:
    """Slice camera frames consistently for processing, plotting, visualization, and validation."""
    start_frame = int(start_frame)
    if start_frame < 0:
        raise ValueError("--start-frame cannot be negative")

    if not camera_frames:
        raise RuntimeError("At least one camera frame is required")

    if start_frame >= len(camera_frames):
        raise ValueError(
            f"--start-frame {start_frame} is outside the available frame range "
            f"0-{len(camera_frames) - 1}"
        )

    if end_frame is None:
        end_index = len(camera_frames) - 1
    else:
        end_index = int(end_frame)
        if end_index < 0:
            raise ValueError("--end-frame cannot be negative")
        end_index = min(end_index, len(camera_frames) - 1)

    if end_index < start_frame:
        raise ValueError("--end-frame must be greater than or equal to --start-frame")

    frame_range = camera_frames[start_frame : end_index + 1]

    if max_frames is not None:
        max_frames = int(max_frames)
        if max_frames < 1:
            raise ValueError("--max-frames must be at least 1")
        frame_range = frame_range[:max_frames]

    if len(frame_range) < 2:
        raise RuntimeError("At least two camera frames are required")

    return frame_range


def load_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_vo_cache_key(dataset_root: Path, camera_frames: list, config: dict) -> str:
    payload = {
        "dataset_root": str(dataset_root.resolve()),
        "camera_frames": [
            {"image_id": int(frame.image_id), "timestamp": float(frame.timestamp)}
            for frame in camera_frames
        ],
        "config": config,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def load_vo_cache(cache_path: Path):
    if not cache_path.exists():
        return None
    cached = np.load(cache_path, allow_pickle=False)
    frame_ids = cached["frame_ids"].astype(np.int64)
    rotations = cached["rotations"].astype(np.float64)
    translations = cached["translations"].astype(np.float64)
    vo = MonocularVO(None)
    vo.poses = [
        CameraPose(
            frame_id=int(frame_id),
            rotation=rotations[index].copy(),
            translation=translations[index].copy(),
        )
        for index, frame_id in enumerate(frame_ids)
    ]
    if len(frame_ids):
        vo.current_frame_id = int(frame_ids[-1])
        vo.current_rotation = rotations[-1].copy()
        vo.current_translation = translations[-1].copy()
    return vo


def save_vo_cache(cache_path: Path, vo: MonocularVO) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame_ids = np.asarray([pose.frame_id for pose in vo.poses], dtype=np.int64)
    rotations = np.asarray([pose.rotation for pose in vo.poses], dtype=np.float64)
    translations = np.asarray([pose.translation for pose in vo.poses], dtype=np.float64)
    np.savez_compressed(
        cache_path, frame_ids=frame_ids, rotations=rotations, translations=translations
    )


def build_vo(dataset: ZurichMAVDataset, camera_frames: list, config: dict):
    feature_config = FeatureDetectionConfig(**config["features"])
    tracking_win_size: tuple[int, int] = (
        int(config["tracking"]["win_size"][0]),
        int(config["tracking"]["win_size"][1]),
    )
    tracking_config = FeatureTrackingConfig(
        win_size=tracking_win_size,
        max_level=config["tracking"]["max_level"],
        max_iterations=config["tracking"]["max_iterations"],
        epsilon=config["tracking"]["epsilon"],
        max_forward_backward_error=config["tracking"]["max_forward_backward_error"],
    )

    detector = FeatureDetector(feature_config)
    tracker = FeatureTracker(tracking_config)
    tracks = LocalTrackManager()
    track_builder = LocalTrackBuilder(
        detector=detector,
        tracker=tracker,
        track_manager=tracks,
        min_distance=config["features"]["min_distance"],
        max_features=config["features"]["max_corners"],
    )

    first_image = dataset.get_image_from_path(camera_frames[0].image_path)
    track_builder.initialize(first_image, 0)

    previous_image = first_image
    for frame_id in range(1, len(camera_frames)):
        current_image = dataset.get_image_from_path(camera_frames[frame_id].image_path)
        track_builder.update(previous_image, current_image, frame_id)
        previous_image = current_image
        if frame_id == 1 or frame_id % 100 == 0 or frame_id == len(camera_frames) - 1:
            print(
                f"Feature tracking: {frame_id + 1}/{len(camera_frames)} frames",
                flush=True,
            )

    calibration = dataset.load_calibration()
    essential_config = EssentialMatrixConfig(
        method=int(config["essential_matrix"]["method"]),
        probability=float(config["essential_matrix"]["probability"]),
        threshold=float(config["essential_matrix"]["threshold"]),
    )
    geometry = VisualGeometry(
        camera_matrix=calibration.intrinsic_matrix,
        distortion_coefficients=calibration.distortion_coefficients,
        config=essential_config,
    )
    pose_estimator = RelativePoseEstimator(
        geometry=geometry,
        **config["relative_pose"],
    )

    selector_config = dict(config["frame_selection"])
    selector_config["enable_current_frame_early_accept"] = bool(
        selector_config["enable_current_frame_early_accept"]
    )
    frame_selector = AdaptiveFrameSelector(
        pose_estimator=pose_estimator,
        **selector_config,
    )

    vo = MonocularVO(
        frame_selector,
        scale=float(config["vo"]["scale"]),
        normalize_relative_translation=bool(
            config["vo"]["normalize_relative_translation"]
        ),
    )
    pair_provider = FramePairProvider(tracks)
    for frame_id in range(len(camera_frames)):
        vo.step(
            frame_id=frame_id,
            image_shape=first_image.shape[:2],
            get_points=pair_provider.get_points,
            max_available_frame=frame_id,
        )

    return vo


def export_trajectory(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame_id",
        "timestamp",
        "mode",
        "px",
        "py",
        "pz",
        "vx",
        "vy",
        "vz",
        "r00",
        "r01",
        "r02",
        "r10",
        "r11",
        "r12",
        "r20",
        "r21",
        "r22",
        "accel_bias_x",
        "accel_bias_y",
        "accel_bias_z",
        "gyro_bias_x",
        "gyro_bias_y",
        "gyro_bias_z",
        "vo_update",
        "covariance_trace",
        "update_mahalanobis",
        "update_accepted",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def vo_record(frame_id: int, timestamp: float, pose) -> dict:
    position = np.asarray(pose.translation, dtype=np.float64)
    rotation = np.asarray(pose.rotation, dtype=np.float64)
    record = {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "mode": "vo",
        "px": position[0],
        "py": position[1],
        "pz": position[2],
        "vx": 0.0,
        "vy": 0.0,
        "vz": 0.0,
        "accel_bias_x": 0.0,
        "accel_bias_y": 0.0,
        "accel_bias_z": 0.0,
        "gyro_bias_x": 0.0,
        "gyro_bias_y": 0.0,
        "gyro_bias_z": 0.0,
        "vo_update": True,
        "covariance_trace": 0.0,
        "update_mahalanobis": 0.0,
        "update_accepted": True,
    }
    for row in range(3):
        for column in range(3):
            record[f"r{row}{column}"] = rotation[row, column]
    return record


def vio_record(
    frame_id: int,
    timestamp: float,
    state,
    vo_update: bool,
    covariance_trace: float = 0.0,
    update_mahalanobis: float = 0.0,
    update_accepted: bool = True,
) -> dict:
    record = {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "mode": "vio",
        "px": state.position[0],
        "py": state.position[1],
        "pz": state.position[2],
        "vx": state.velocity[0],
        "vy": state.velocity[1],
        "vz": state.velocity[2],
        "accel_bias_x": state.accelerometer_bias[0],
        "accel_bias_y": state.accelerometer_bias[1],
        "accel_bias_z": state.accelerometer_bias[2],
        "gyro_bias_x": state.gyroscope_bias[0],
        "gyro_bias_y": state.gyroscope_bias[1],
        "gyro_bias_z": state.gyroscope_bias[2],
        "vo_update": vo_update,
        "covariance_trace": float(covariance_trace),
        "update_mahalanobis": float(update_mahalanobis),
        "update_accepted": bool(update_accepted),
    }
    for row in range(3):
        for column in range(3):
            record[f"r{row}{column}"] = state.rotation[row, column]
    return record


def imu_record(
    frame_id: int,
    timestamp: float,
    position: np.ndarray,
    velocity: np.ndarray,
    rotation: np.ndarray,
) -> dict:
    record = {
        "frame_id": frame_id,
        "timestamp": timestamp,
        "mode": "imu",
        "px": position[0],
        "py": position[1],
        "pz": position[2],
        "vx": velocity[0],
        "vy": velocity[1],
        "vz": velocity[2],
        "accel_bias_x": 0.0,
        "accel_bias_y": 0.0,
        "accel_bias_z": 0.0,
        "gyro_bias_x": 0.0,
        "gyro_bias_y": 0.0,
        "gyro_bias_z": 0.0,
        "vo_update": False,
        "covariance_trace": 0.0,
        "update_mahalanobis": 0.0,
        "update_accepted": True,
    }
    for row in range(3):
        for column in range(3):
            record[f"r{row}{column}"] = rotation[row, column]
    return record


def launch_visualization(
    dataset: ZurichMAVDataset,
    camera_frames: list,
    records: list[dict],
    playback_delay_ms: int = 33,
) -> None:
    """Replay the dataset with its computed VO/VIO trajectory."""
    if not camera_frames:
        raise RuntimeError("No camera frames available for visualization")

    trajectory_positions = []
    trajectory_frame_ids = []
    trajectory_timestamps = []
    vo_update_frames = []

    for record in records:
        frame_id = int(record["frame_id"])
        if frame_id >= len(camera_frames):
            continue
        trajectory_frame_ids.append(frame_id)
        trajectory_timestamps.append(float(record["timestamp"]))
        trajectory_positions.append(
            [
                float(record["px"]),
                float(record["py"]),
                float(record["pz"]),
            ]
        )
        if bool(record.get("vo_update", False)):
            vo_update_frames.append(frame_id)

    if not trajectory_positions:
        raise RuntimeError("No trajectory records available for visualization")

    gt = dataset.load_ground_truth_agl()
    gt_by_image_id = {
        int(row.imgid): np.array([row.x_gt, row.y_gt, row.z_gt], dtype=np.float64)
        for row in gt.itertuples()
    }

    gt_positions = []
    gt_timestamps = []
    for frame in camera_frames:
        position = gt_by_image_id.get(int(frame.image_id))
        if position is not None:
            gt_positions.append(position)
            gt_timestamps.append(float(frame.timestamp))

    if not gt_positions:
        gt_positions = np.empty((0, 3), dtype=np.float64)
        gt_timestamps = np.empty(0, dtype=np.float64)
    else:
        gt_positions = np.asarray(gt_positions, dtype=np.float64)
        gt_timestamps = np.asarray(gt_timestamps, dtype=np.float64)

    viewer = RealtimeVIO(
        dataset=dataset,
        trajectory_positions=np.asarray(trajectory_positions, dtype=np.float64),
        trajectory_frame_ids=np.asarray(trajectory_frame_ids, dtype=np.int64),
        trajectory_timestamps=np.asarray(trajectory_timestamps, dtype=np.float64),
        gt_positions=gt_positions,
        gt_timestamps=gt_timestamps,
        vo_update_frames=vo_update_frames,
        playback_delay_ms=playback_delay_ms,
        trail_length=min(250, len(camera_frames)),
        show_gt=True,
        camera_frames=camera_frames,
    )
    viewer.run()


def run(args: argparse.Namespace) -> int:
    cv2.setRNGSeed(0)
    config = load_config(args.config)
    dataset_root = Path(args.dataset) if args.dataset else Path(config["dataset_root"])
    if not dataset_root.is_absolute():
        project_root = Path(__file__).resolve().parent
        dataset_root = project_root / dataset_root
    dataset = ZurichMAVDataset(dataset_root)

    strict_camera_loading = bool(
        config.get("synchronization", {}).get("strict_missing_camera_images", False)
    )
    load_start = time.perf_counter()
    camera_frames = dataset.load_camera_frames(strict=strict_camera_loading)

    # Apply frame range slicing early so all downstream logic uses the same subset
    camera_frames = apply_frame_range(
        camera_frames,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        max_frames=args.max_frames,
    )

    camera_load_elapsed = time.perf_counter() - load_start
    print(
        f"Camera loading: {camera_load_elapsed:.2f}s ({len(camera_frames)} frames)",
        flush=True,
    )

    report = dataset.validate_dataset()
    coverage = dataset.validate_camera_frame_coverage(camera_frames)
    print(
        "Dataset synchronization: "
        f"{report.camera_frames} frames, "
        f"{report.accelerator_samples} accel samples, "
        f"{report.gyroscope_samples} gyro samples, "
        f"{report.matched_ground_truth_frames} matched ground-truth frames"
    )
    print(
        "Camera/IMU coverage: "
        f"accelerometer={coverage['accelerometer_full_coverage']}, "
        f"gyroscope={coverage['gyroscope_full_coverage']}, "
        f"duplicate_timestamps={coverage['duplicate_timestamps']}"
    )

    vo_cache_key = build_vo_cache_key(dataset_root, camera_frames, config)
    cache_dir = Path(args.cache_dir)
    vo_cache_path = cache_dir / f"vo_{vo_cache_key}.npz"

    vo = None
    if not args.no_cache and not args.force_recompute:
        vo = load_vo_cache(vo_cache_path)
    if vo is None:
        vo_start = time.perf_counter()
        print("VO computation: started", flush=True)
        vo = build_vo(dataset, camera_frames, config)
        if not args.no_cache:
            save_vo_cache(vo_cache_path, vo)
        print(f"VO computation: {time.perf_counter() - vo_start:.2f}s", flush=True)
    else:
        print(f"VO cache: hit ({vo_cache_path})", flush=True)

    vo_by_frame = {int(pose.frame_id): pose for pose in vo.poses}
    records = []

    if args.mode == "vo":
        for frame_id, frame in enumerate(camera_frames):
            pose = vo_by_frame.get(frame_id)
            if pose is not None:
                records.append(vo_record(pose.frame_id, frame.timestamp, pose))
    elif args.mode == "imu":
        accelerometer = dataset.load_accelerometer()
        gyroscope = dataset.load_gyroscope()
        preintegrator = BiasAwareIMUPreintegrator(accelerometer, gyroscope)
        position = np.zeros(3, dtype=np.float64)
        velocity = np.zeros(3, dtype=np.float64)
        rotation = np.eye(3, dtype=np.float64)
        gravity = np.asarray(config["vio"]["gravity"], dtype=np.float64)
        records.append(
            imu_record(0, camera_frames[0].timestamp, position, velocity, rotation)
        )
        imu_predictions = 0
        for frame_id in range(1, len(camera_frames)):
            previous_frame = camera_frames[frame_id - 1]
            current_frame = camera_frames[frame_id]
            try:
                preintegration = preintegrator.integrate(
                    previous_frame.timestamp,
                    current_frame.timestamp,
                    accelerometer_bias=np.asarray(config["vio"]["initial_accel_bias"]),
                    gyroscope_bias=np.asarray(config["vio"]["initial_gyro_bias"]),
                )
                dt = preintegration.delta_time
                dR = preintegration.delta_rotation
                dv = preintegration.delta_velocity
                dp = preintegration.delta_position
                position = (
                    position + velocity * dt + 0.5 * gravity * dt * dt + rotation @ dp
                )
                velocity = velocity + gravity * dt + rotation @ dv
                rotation = rotation @ dR
                imu_predictions += 1
            except ValueError:
                pass
            records.append(
                imu_record(
                    frame_id, current_frame.timestamp, position, velocity, rotation
                )
            )
        print(f"IMU predictions: {imu_predictions}")
    else:
        accelerometer = dataset.load_accelerometer()
        gyroscope = dataset.load_gyroscope()
        preintegrator = BiasAwareIMUPreintegrator(accelerometer, gyroscope)

        vio_config = dict(config["vio"])
        initial_accel_bias = np.asarray(
            vio_config.pop("initial_accel_bias"), dtype=np.float64
        )
        initial_gyro_bias = np.asarray(
            vio_config.pop("initial_gyro_bias"), dtype=np.float64
        )
        vio_config["gravity"] = np.asarray(vio_config["gravity"], dtype=np.float64)

        estimator = FullVIOEstimator(VIOEstimatorConfig(**vio_config))
        estimator.initialize(
            timestamp=camera_frames[0].timestamp,
            position=np.zeros(3, dtype=np.float64),
            velocity=np.zeros(3, dtype=np.float64),
            rotation=np.eye(3, dtype=np.float64),
            accelerometer_bias=initial_accel_bias,
            gyroscope_bias=initial_gyro_bias,
        )

        initial_state = estimator.get_state()
        records.append(
            vio_record(
                0,
                camera_frames[0].timestamp,
                initial_state,
                vo_update=False,
                covariance_trace=float(np.trace(estimator.get_covariance())),
            )
        )

        imu_predictions = 0
        for frame_id in range(1, len(camera_frames)):
            previous_frame = camera_frames[frame_id - 1]
            current_frame = camera_frames[frame_id]
            try:
                state = estimator.get_state()
                preintegration = preintegrator.integrate(
                    start_timestamp=previous_frame.timestamp,
                    end_timestamp=current_frame.timestamp,
                    accelerometer_bias=state.accelerometer_bias,
                    gyroscope_bias=state.gyroscope_bias,
                )
                estimator.predict(preintegration)
                imu_predictions += 1
            except ValueError:
                pass

            vo_pose = vo_by_frame.get(frame_id)
            vo_update = vo_pose is not None
            mahalanobis = 0.0
            update_accepted = True
            if vo_pose is not None:
                estimator.update_vo(
                    rotation=np.asarray(vo_pose.rotation, dtype=np.float64)
                )
                mahalanobis = float(estimator.last_update_mahalanobis)
                update_accepted = bool(estimator.last_update_accepted)
                estimator.update_vo(
                    position=np.asarray(vo_pose.translation, dtype=np.float64)
                )
                mahalanobis = float(max(mahalanobis, estimator.last_update_mahalanobis))
                update_accepted = update_accepted and bool(
                    estimator.last_update_accepted
                )

            state = estimator.get_state()
            records.append(
                vio_record(
                    frame_id,
                    current_frame.timestamp,
                    state,
                    vo_update,
                    covariance_trace=float(np.trace(estimator.get_covariance())),
                    update_mahalanobis=mahalanobis,
                    update_accepted=update_accepted,
                )
            )

        print(f"IMU predictions: {imu_predictions}")

    output_path = Path(args.output)
    export_trajectory(output_path, records)

    print(f"Dataset: {dataset_root}")
    print(f"Camera frames: {len(camera_frames)}")
    print(f"VO poses: {len(vo.poses)}")
    print(f"Mode: {args.mode}")
    print(f"Trajectory records: {len(records)}")
    print(f"Output: {output_path}")

    if args.validate:
        # Validation now always uses the sliced camera_frames, so frame_start=0 and frame_end=len(camera_frames)-1
        validator = ValidationMetrics(
            ground_truth=dataset.load_ground_truth_agl(),
            camera_frames=camera_frames,
            frame_start=0,
            frame_end=len(camera_frames) - 1,
        )
        validation = validator.evaluate(records)
        validation["mode"] = args.mode
        validation_output = Path(args.validation_output)
        validation_output.parent.mkdir(parents=True, exist_ok=True)
        import json

        validation_output.write_text(json.dumps(validation, indent=2), encoding="utf-8")
        print(f"Validation: {validation_output}")

    if args.plot:
        comparison = TrajectoryComparison("Zurich MAV VO/VIO Comparison")
        plot_dir = Path(args.plot_dir)

        gt_by_frame = {}
        ground_truth = dataset.load_ground_truth_agl()
        gt_by_image_id = {
            int(row.imgid): np.array([row.x_gt, row.y_gt, row.z_gt], dtype=np.float64)
            for row in ground_truth.itertuples()
        }
        for frame_id, frame in enumerate(camera_frames):
            position = gt_by_image_id.get(int(frame.image_id))
            if position is not None:
                gt_by_frame[frame_id] = position

        comparison.plot_2d(records, plot_dir / "trajectory_2d.png")
        comparison.plot_3d(records, plot_dir / "trajectory_3d.png")
        comparison.plot_3d_plotly(
            records,
            plot_dir / "trajectory_3d.html",
            ground_truth=gt_by_frame,
        )
        comparison.plot_diagnostics(records, plot_dir / "vio_diagnostics.png")
        comparison.export_summary(
            plot_dir / "summary.json",
            {
                "mode": args.mode,
                "camera_frames": len(camera_frames),
                "vo_poses": len(vo.poses),
                "trajectory_records": len(records),
                "output": str(output_path),
                "headless": bool(args.headless),
                "vo_successful_steps": sum(
                    1 for step in vo.step_history if step.get("success")
                ),
                "vo_failed_steps": sum(
                    1 for step in vo.step_history if not step.get("success")
                ),
                "vo_consecutive_failures": int(vo.consecutive_failures),
            },
        )
        print(f"Plots: {plot_dir}")

    visualize = bool(args.visualize or args.realtime)
    if visualize:
        if args.headless:
            raise RuntimeError("Realtime visualization cannot be used with --headless")
        print("Starting realtime dataset visualization... Press ESC to exit.")
        launch_visualization(
            dataset=dataset,
            camera_frames=camera_frames,
            records=records,
            playback_delay_ms=args.visualization_delay_ms,
        )

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Zurich MAV VO or VIO pipeline"
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset directory; defaults to config dataset_root",
    )
    parser.add_argument(
        "--config", default="config.json", help="JSON pipeline configuration"
    )
    parser.add_argument("--mode", choices=("vo", "vio", "imu"), default="vio")
    parser.add_argument("--output", default="outputs/trajectory.csv")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--plot", action="store_true", help="Generate 2D, 3D, and diagnostic plots"
    )
    parser.add_argument(
        "--plot-dir", default="outputs/plots", help="Directory for generated plots"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Disable realtime GUI presentation"
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Backward-compatible alias for --visualize",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Replay the dataset and computed trajectory in a realtime OpenCV window",
    )
    parser.add_argument(
        "--visualization-delay-ms",
        type=int,
        default=33,
        help="Playback delay in milliseconds (normal is 33)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Calculate trajectory metrics against GroundTruthAGL",
    )
    parser.add_argument(
        "--validation-output",
        default="outputs/validation.json",
        help="Validation JSON output",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="First camera frame to process (inclusive)",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Last camera frame to process (inclusive); overrides validation-only behavior",
    )
    parser.add_argument(
        "--cache-dir",
        default="outputs/cache",
        help="Directory for reusable VO pose caches",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Disable reading and writing VO caches"
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore an existing VO cache and recompute",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except DatasetNotFoundError as e:
        print(f"Dataset not found: {e}", file=sys.stderr)
        raise SystemExit(2)
