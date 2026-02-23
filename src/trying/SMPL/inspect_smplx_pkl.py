import pickle
import numpy as np

fpath = r"D:\Hi4D\pair00\dance00\smplx/000010_person0.pkl"
f2path = r"D:\Hi4D\pair00\dance00\smplx/000011_person0.pkl"

with open(fpath, "rb") as f:
    d = pickle.load(f)

with open(f2path, "rb") as f2:
    d2 = pickle.load(f2)

bodyA_pose = d["body_pose"]
bodyB_pose = d2["body_pose"]

print("bodyA_pose:", bodyA_pose.shape, bodyA_pose.dtype)
print("bodyB_pose:", bodyB_pose.shape, bodyB_pose.dtype)
