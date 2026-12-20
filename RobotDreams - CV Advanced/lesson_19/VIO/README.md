[//]: # (![VIO]&#40;assets/vio-logo.png&#41;)

<img src="assets/vio-logo.png" width="75%" height="auto" style="border-radius: 10px; box-shadow: 10px 10px 10px darkslategray">


## Мета проєкту

Реалізувати й порівняти монокулярну Visual Odometry (VO), IMU-only та Visual-Inertial Odometry (VIO) на наборі даних Zurich MAV. Результати порівнюються з траєкторією GroundTruthAGL.

**Етапи та використані методи**

1. Завантаження й синхронізація даних
Зчитуються MAV-зображення, калібрування камери, покази акселерометра й гіроскопа та GroundTruthAGL. Часові мітки приводяться до секунд; кадри зіставляються з ground truth за imgid.
2. Оцінювання руху за відео — VO
Кути Shi–Tomasi виявляються через OpenCV і відстежуються пірамідальним Lucas–Kanade з перевіркою forward–backward. Для оцінки відносного руху використовуються essential matrix, recoverPose та перевірки геометричної якості.
Обмеження: монокулярна VO не визначає абсолютний масштаб сама по собі.
3. Оцінювання руху за IMU
Дані гіроскопа й акселерометра інтегруються між кадрами з урахуванням початкових оцінок зсувів сенсорів.
4. Злиття VO та IMU — VIO
Застосовано 15-вимірний error-state Kalman filter: IMU прогнозує рух, а VO коригує положення й орієнтацію. Передбачено відхилення викидів за Mahalanobis-порогом.
5. Валідація та візуалізація
Траєкторії суміщаються з ground truth за Sim(3) — масштабом, поворотом і зсувом. Похибки рахуються після такого вирівнювання. Генеруються 2D/3D графіки, інтерактивний Plotly HTML і діагностика VIO.

# Zurich MAV Visual-Inertial Odometry

An end-to-end monocular Visual Odometry (VO) and Visual-Inertial Odometry (VIO) project for the Zurich/AGZ MAV dataset.

## Dataset loading



### Download Full Dataset
Size - 28 Gb
```powershell
python fetch_data.py full
```

### Download Demo Dataset
Demo Size - 200 mb
```powershell
python fetch_data.py demo
```

## Running Modes

### Monocular VO
```powershell
python main.py --mode vo --headless --plot --output outputs/vo_trajectory.csv
```
### IMU-only
```powershell
python main.py --mode imu --headless --output outputs/imu_trajectory.csv
```
### Visual-Inertial Odometry
```powershell
python main.py --mode vio --headless --plot --plot-dir outputs/plots --output outputs/vio_trajectory.csv
```
### Realtime visualization
```powershell
python main.py --mode vio --visualize --visualization-delay-ms 33
python main.py --mode vo --visualize --visualization-delay-ms 15
python main.py --mode imu --visualize
```
## Validation
```powershell
python main.py --mode vo --validate --headless --start-frame 0 --end-frame 349 --validation-output outputs/vo_validation.json --output outputs/vo_trajectory.csv
python main.py --mode imu --validate --headless --start-frame 0 --end-frame 349 --validation-output outputs/imu_validation.json --output outputs/imu_trajectory.csv
python main.py --mode vio --validate --headless --plot --start-frame 0 --end-frame 349 --validation-output outputs/vio_validation.json --output outputs/vio_trajectory.csv
```

### Processing Frame Ranges

`--start-frame` and `--end-frame` apply inclusively to the whole pipeline: VO computation, VIO propagation, trajectory export, plotting, visualization, and validation.

```powershell
python main.py --mode vio --visualize --plot --start-frame 0 --end-frame 500
python main.py --mode vio --headless --validate --start-frame 100 --end-frame 349
```

Use `--max-frames` as an additional prefix limit. Frame IDs in the generated subset are renumbered starting from zero.

## Generated Plots
When `--plot` is used, plots are written to `outputs/plots`:
- `trajectory_2d.png`: Matplotlib 2D trajectory plot
- `trajectory_3d.png`: Matplotlib 3D trajectory plot
- `trajectory_3d.html`: Interactive Plotly 3D plot comparing predicted and GroundTruthAGL trajectories
- `vio_diagnostics.png`: VIO velocity and estimator diagnostics
- `summary.json`: run summary
The interactive Plotly 3D plot aligns predicted VO/VIO/IMU positions to exact ground-truth image matches using Sim(3) alignment. This accounts for monocular scale, rotation, and origin differences.
Open `outputs/plots/trajectory_3d.html` in a browser to rotate, zoom, and inspect predicted-versus-ground-truth trajectories.
## Coordinate and Scale Conventions
- Zurich CSV timestamps are microseconds and are converted with `TIMESTAMP_SCALE = 1e-6`.
- Camera timestamps come from `OnboardGPS.csv` and are keyed by `imgid`.
- GroundTruthAGL positions are matched by exact `imgid`.
- VO and VIO trajectories start in an arbitrary monocular coordinate frame.
- Plot and validation alignment use Sim(3) similarity transformation.
- The default camera-to-IMU rotation is identity and is a documented baseline extrinsic.
## Tests
```powershell
python -m unittest discover -s tests -v
```


### Demo Results

| Mode | Matched GT | ATE mean | ATE median | ATE RMSE | ATE p95 | ATE final | Relative translation RMSE | Relative rotation RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IMU-only | 12 | 0.4164 | 0.3175 | 0.4920 | 0.8905 | 0.8391 | 0.3467 | 4.0934° |
| Monocular VO | 6 | 1.1433 | 1.0259 | 1.4173 | 2.3335 | 1.7552 | 1.1560 | 9.3240° |
| Bias-aware VIO | 12 | 1.0002 | 0.8439 | 1.1169 | 1.8913 | 2.0445 | 0.4408 | 6.8067° |


### Demo Baseline Comparison

![Comparison](assets/baseline_comparison.png)

### Demo Diagnostics

![Diagnostics](assets/vio_diagnostics.png)

## Sources 
- [Zurich Dataset](https://rpg.ifi.uzh.ch/zurichmavdataset.html)