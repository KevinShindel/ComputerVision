import itertools

import numpy as np
import pandas as pd
from src.dataset.loader import ZurichMAVDataset
from src.validation import apply_alignment, sim3_align

dataset = ZurichMAVDataset("dataset")
camera_frames = dataset.load_camera_frames()[:350]
ground_truth = dataset.load_ground_truth_agl()
trajectory = pd.read_csv("outputs/vio_trajectory.csv")

truth_by_image = {
    int(row.imgid): np.array([row.x_gt, row.y_gt, row.z_gt], dtype=np.float64)
    for row in ground_truth.itertuples()
}

source = []
target = []
for record in trajectory.to_dict("records"):
    frame_id = int(record["frame_id"])
    if frame_id >= len(camera_frames):
        continue
    truth = truth_by_image.get(int(camera_frames[frame_id].image_id))
    if truth is not None:
        source.append([record["px"], record["py"], record["pz"]])
        target.append(truth)

source = np.asarray(source, dtype=np.float64)
target = np.asarray(target, dtype=np.float64)

rotation, scale, translation = sim3_align(source, target)
aligned = apply_alignment(source, rotation, scale, translation)
rmse = np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1)))
print("Sparse Sim3 RMSE:", rmse)
print("Sim3 scale:", scale)
print("Raw source start/end:", source[0], source[-1])
print("Ground-truth start/end:", target[0], target[-1])
print("Aligned start/end:", aligned[0], aligned[-1])

fits = []
for permutation in itertools.permutations(range(3)):
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        permuted = source[:, permutation] * np.asarray(signs)
        rotation, permuted_scale, translation = sim3_align(permuted, target)
        permuted_aligned = apply_alignment(
            permuted, rotation, permuted_scale, translation
        )
        permuted_rmse = np.sqrt(
            np.mean(np.sum((permuted_aligned - target) ** 2, axis=1))
        )
        fits.append((permuted_rmse, permutation, signs, permuted_scale))

for fit in sorted(fits)[:12]:
    print("Permutation fit:", fit)
