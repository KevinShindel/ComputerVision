import tempfile
import unittest
from pathlib import Path

import fetch_data
import numpy as np
from main import apply_frame_range
from src.dataset.loader import DatasetNotFoundError, ZurichMAVDataset
from src.dataset.models import CameraCalibration, IMUData
from src.dataset.synchronizer import DatasetSynchronizer
from src.validation import apply_alignment, rotation_error_deg, sim3_align, summarize
from src.vio.bias_preintegration import BiasAwareIMUPreintegrator
from src.vio.estimator import FullVIOEstimator, VIOEstimatorConfig
from src.vio.preintegration import IMUPreintegrator
from src.visualization.trajectory_comparison import TrajectoryComparison
from src.vo.local_tracks import LocalTrackManager
from src.vo.odometry import MonocularVO


class DummyFrameSelector:
    pass


class DecommissionedAuditTests(unittest.TestCase):
    def test_superseded_modules_are_not_in_active_pipeline(self):
        self.assertFalse(Path("src/vo/tracks.py").exists())
        self.assertFalse(Path("src/vo/trajectory_validation.py").exists())
        self.assertFalse(Path("src/vio/propagation.py").exists())
        self.assertFalse(Path("src/features").exists())
        self.assertFalse(Path("src/mapping").exists())
        self.assertFalse(Path("src/odometry").exists())


class DatasetModelsTests(unittest.TestCase):
    def test_camera_calibration_and_imu_shapes(self):
        calibration = CameraCalibration(
            intrinsic_matrix=np.eye(3),
            distortion_coefficients=np.zeros(5),
        )
        imu = IMUData(
            timestamps=np.array([0.0, 0.1]),
            values=np.zeros((2, 3)),
        )
        self.assertEqual(calibration.intrinsic_matrix.shape, (3, 3))
        self.assertEqual(imu.values.shape, (2, 3))


class MonocularVOTests(unittest.TestCase):
    def test_initialize_and_integrate_identity(self):
        vo = MonocularVO(DummyFrameSelector())
        vo.initialize(0)
        pose = vo.integrate_relative_pose(
            frame_id=1,
            relative_rotation=np.eye(3),
            relative_translation=np.array([1.0, 0.0, 0.0]),
        )
        np.testing.assert_array_equal(pose.rotation, np.eye(3))
        np.testing.assert_allclose(pose.translation, [-1.0, 0.0, 0.0])
        self.assertEqual(len(vo.poses), 2)

    def test_monocular_scale_is_explicit(self):
        vo = MonocularVO(DummyFrameSelector(), scale=2.5)
        vo.initialize(0)
        pose = vo.integrate_relative_pose(
            frame_id=1,
            relative_rotation=np.eye(3),
            relative_translation=np.array([3.0, 4.0, 0.0]),
        )
        np.testing.assert_allclose(pose.translation, [-1.5, -2.0, 0.0])

    def test_invalid_relative_rotation_is_reported(self):
        vo = MonocularVO(DummyFrameSelector())
        vo.initialize(0)
        with self.assertRaises(ValueError):
            vo.integrate_relative_pose(
                frame_id=1,
                relative_rotation=np.zeros((3, 3)),
                relative_translation=np.array([1.0, 0.0, 0.0]),
            )


class LocalTrackingTests(unittest.TestCase):
    def test_production_track_manager_supports_variable_start_frames(self):
        manager = LocalTrackManager()
        manager.add_tracks(
            np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32), frame_id=5
        )
        self.assertEqual(manager.num_tracks(), 2)
        self.assertEqual(manager.num_active_tracks(), 2)
        manager.update_tracks(
            np.array([0], dtype=np.int64),
            np.array([[11.0, 21.0]], dtype=np.float32),
            frame_id=6,
        )
        self.assertEqual(manager.num_active_tracks(), 1)


class PreintegrationTests(unittest.TestCase):
    def test_zero_motion_preintegration(self):
        timestamps = np.array([0.0, 0.1, 0.2])
        accel = IMUData(timestamps, np.zeros((3, 3)))
        gyro = IMUData(timestamps, np.zeros((3, 3)))
        preintegrator = IMUPreintegrator(accel, gyro)

        result = preintegrator.integrate(0.0, 0.2)

        np.testing.assert_allclose(result.delta_rotation, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(result.delta_velocity, np.zeros(3), atol=1e-10)
        np.testing.assert_allclose(result.delta_position, np.zeros(3), atol=1e-10)
        self.assertAlmostEqual(result.delta_time, 0.2)


class EstimatorTests(unittest.TestCase):
    def test_initialize_and_identity_vo_update(self):
        estimator = FullVIOEstimator(VIOEstimatorConfig())
        estimator.initialize(
            timestamp=0.0,
            position=np.zeros(3),
            velocity=np.zeros(3),
            rotation=np.eye(3),
        )

        state = estimator.update_vo(
            position=np.zeros(3),
            rotation=np.eye(3),
        )

        np.testing.assert_allclose(state.position, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(state.rotation, np.eye(3), atol=1e-12)
        self.assertTrue(estimator.initialized)


class VIOStepTests(unittest.TestCase):
    def test_bias_aware_preintegration_zero_bias_matches_raw(self):
        timestamps = np.array([0.0, 0.1, 0.2])
        accel = IMUData(timestamps, np.zeros((3, 3)))
        gyro = IMUData(timestamps, np.zeros((3, 3)))
        raw = IMUPreintegrator(accel, gyro).integrate(0.0, 0.2)
        bias_aware = BiasAwareIMUPreintegrator(accel, gyro).integrate(
            0.0,
            0.2,
            accelerometer_bias=np.zeros(3),
            gyroscope_bias=np.zeros(3),
        )
        np.testing.assert_allclose(bias_aware.delta_rotation, raw.delta_rotation)
        np.testing.assert_allclose(bias_aware.delta_velocity, raw.delta_velocity)
        np.testing.assert_allclose(bias_aware.delta_position, raw.delta_position)

    def test_estimator_reset_clears_state_and_covariance(self):
        estimator = FullVIOEstimator(VIOEstimatorConfig())
        estimator.initialize(0.0, np.zeros(3), np.zeros(3), np.eye(3))
        estimator.reset()
        self.assertFalse(estimator.initialized)
        self.assertIsNone(estimator.state)

    def test_vo_position_scale_and_extreme_outlier_rejection(self):
        config = VIOEstimatorConfig(
            vo_position_scale=2.0,
            enable_vo_outlier_rejection=True,
            position_gate=0.01,
        )
        estimator = FullVIOEstimator(config)
        estimator.initialize(0.0, np.zeros(3), np.zeros(3), np.eye(3))
        estimator.update_vo(position=np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(estimator.state.position, np.zeros(3), atol=1e-12)
        self.assertFalse(estimator.last_update_accepted)


class ValidationMetricTests(unittest.TestCase):
    def test_summarize_and_align_identity(self):
        errors = summarize(np.array([1.0, 2.0, 3.0]), final=3.0)
        self.assertAlmostEqual(errors.rmse, np.sqrt(14 / 3))

        source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        target = source.copy()
        r, scale, t = sim3_align(source, target)
        aligned = apply_alignment(source, r, scale, t)
        np.testing.assert_allclose(aligned, target, atol=1e-10)

    def test_rotation_error_identity(self):
        self.assertAlmostEqual(rotation_error_deg(np.eye(3), np.eye(3)), 0.0, places=10)


class VisualizationTests(unittest.TestCase):
    def test_headless_2d_plot_export(self):
        import tempfile

        records = [
            {"mode": "vo", "px": 0.0, "py": 0.0, "pz": 0.0},
            {"mode": "vo", "px": 1.0, "py": 1.0, "pz": 0.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = TrajectoryComparison("Test").plot_2d(
                records, Path(directory) / "trajectory.png"
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)

    def test_plotly_3d_html_export(self):
        import tempfile

        records = [
            {"mode": "vio", "frame_id": 0, "px": 0.0, "py": 0.0, "pz": 0.0},
            {"mode": "vio", "frame_id": 1, "px": 1.0, "py": 1.0, "pz": 1.0},
            {"mode": "vio", "frame_id": 2, "px": 2.0, "py": 2.0, "pz": 2.0},
        ]
        ground_truth = {
            0: np.array([0.0, 0.0, 0.0]),
            1: np.array([1.0, 1.0, 1.0]),
            2: np.array([2.0, 2.0, 2.0]),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = TrajectoryComparison("Test").plot_3d_plotly(
                records,
                Path(directory) / "trajectory_3d.html",
                ground_truth=ground_truth,
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 1000)


class SynchronizationTests(unittest.TestCase):
    def test_nearest_timestamp_lookup(self):
        source = np.array([0.0, 0.1, 0.2, 0.3])
        target = np.array([0.05, 0.21])
        indices = DatasetSynchronizer.nearest_indices(source, target)
        np.testing.assert_array_equal(indices, np.array([0, 2]))

    def test_unsorted_timestamp_validation(self):
        with self.assertRaises(ValueError):
            DatasetSynchronizer.validate_timestamps(
                np.array([0.2, 0.1]),
                "test timestamps",
            )

    def test_duplicate_timestamp_count(self):
        timestamps = np.array([1.0, 1.0, 2.0])
        self.assertEqual(DatasetSynchronizer.duplicate_count(timestamps), 1)


class DatasetLoaderTests(unittest.TestCase):
    def test_missing_dataset_folder_raises_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "does_not_exist"
            with self.assertRaises(DatasetNotFoundError) as ctx:
                ZurichMAVDataset(str(missing_path))
            self.assertIn("python fetch_data.py demo", str(ctx.exception).lower())


class DatasetDownloadTests(unittest.TestCase):
    def test_unwraps_single_archive_root_folder(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            extracted = Path(tmpdir) / "dataset"
            log_files = extracted / "Log Files"
            log_files.mkdir(parents=True)
            (log_files / "RawAccel.csv").write_text(
                "timestamp,x,y,z\n", encoding="utf-8"
            )

            fetch_data._unwrap_single_root_folder(extracted)

            self.assertTrue((extracted / "Log Files" / "RawAccel.csv").exists())


class FrameRangeTests(unittest.TestCase):
    def test_start_and_end_frame_slice_the_pipeline(self):
        frames = list(range(1000))
        result = apply_frame_range(frames, start_frame=100, end_frame=500)
        self.assertEqual(len(result), 401)
        self.assertEqual(result[0], 100)
        self.assertEqual(result[-1], 500)

    def test_end_frame_is_inclusive_and_clamped(self):
        frames = list(range(10))
        result = apply_frame_range(frames, start_frame=0, end_frame=500)
        self.assertEqual(len(result), 10)

    def test_max_frames_limits_the_selected_range(self):
        frames = list(range(100))
        result = apply_frame_range(frames, start_frame=10, end_frame=80, max_frames=20)
        self.assertEqual(len(result), 20)
        self.assertEqual(result[0], 10)
        self.assertEqual(result[-1], 29)


if __name__ == "__main__":
    unittest.main()
