import pickle
import numpy as np
import torch

PKL_PATH = r"E:\TUDelft\Thesis\Hi4D\pair00\dance00\smplx_new\000010_person0_smplx.pkl"

JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

with open(PKL_PATH, "rb") as f:
    d = pickle.load(f, encoding="latin1")

pose_rotvecs = to_numpy(d["pose_rotvecs"]).flatten().reshape(-1, 3)  # (55, 3)

print(f"{'Joint':>4}  {'Name':<18}  {'X (axis-angle)':>14}  {'Y':>10}  {'Z':>10}")
print("-" * 64)
for i in range(min(22, len(pose_rotvecs))):
    x, y, z = pose_rotvecs[i]
    x = np.degrees(x)
    y = np.degrees(y)
    z = np.degrees(z)
    name = JOINT_NAMES[i] if i < len(JOINT_NAMES) else f"joint_{i}"
    print(f"  {i:>2}  {name:<18}  {x:>14.4f}  {y:>10.4f}  {z:>10.4f}")