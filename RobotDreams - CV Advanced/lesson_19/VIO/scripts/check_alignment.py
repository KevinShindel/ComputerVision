import pandas as pd
import numpy as np

from src.dataset.loader import ZurichMAVDataset
from src.validation import sim3_align, apply_alignment


dataset = ZurichMAVDataset("dataset")
camera_frames = dataset.load_camera_frames()[:350]
ground_truth = dataset.load_ground_truth_agl()
records = pd.read_csv("outputs/vio_trajectory.csv").to_dict("records")

truth_by_image = {
    int(row.imgid): np.array([row.x_gt, row.y_gt, row.z_gt], dtype=np.float64)
    for row in ground_truth.itertuples()
}

sources = []
targets = []
raw_positions = []

for record in records:
    frame_id = int(record["frame_id"])
    raw = np.array([record["px"], record["py"], record["pz"]], dtype=np.float64)
    raw_positions.append(raw)
    if frame_id < len(camera_frames):
        target = truth_by_image.get(int(camera_frames[frame_id].image_id))
        if target is not None:
            sources.append(raw)
            targets.append(target)

source = np.asarray(sources, dtype=np.float64)
target = np.asarray(targets, dtype=np.float64)
rotation, scale, translation = sim3_align(source, target)
aligned = apply_alignment(np.asarray(raw_positions), rotation, scale, translation)

print("Sim3 scale:", scale)
print("Raw start:", raw_positions[0])
print("Raw end:", raw_positions[-1])
print("Aligned start:", aligned[0])
print("Aligned end:", aligned[-1])
print("Ground-truth start:", targets[0])
print("Ground-truth end:", targets[-1])

