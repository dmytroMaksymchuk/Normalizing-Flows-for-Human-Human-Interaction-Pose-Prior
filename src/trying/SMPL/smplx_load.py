import os
import glob
import numpy as np
from pathlib import Path

HI4D_ROOT = r"D:\Hi4D"
NPZ_SUBDIR = "smplx_npz"  # where you wrote them
SMPL_NPZ_SUBDIR = "smpl"

def find_npz(root):
    pattern = os.path.join(root, "pair*", "*", NPZ_SUBDIR, "*.npz")
    return sorted(glob.glob(pattern))

def main():
    files = find_npz(HI4D_ROOT)
    print(f"Found {len(files)} npz files")

    for fpath in files[:10]:  # check first 10
        d = np.load(fpath)
        body_pose = d["body_pose"]          # (2, 69)
        global_orient = d["global_orient"]  # (2, 3)
        transl = d["transl"]                # (2, 3)

        print("\nFile:", fpath)
        print("  body_pose shape:", body_pose.shape, "dtype:", body_pose.dtype)
        print("  global_orient shape:", global_orient.shape, "dtype:", global_orient.dtype)
        print("  transl shape:", transl.shape, "dtype:", transl.dtype)

        # basic value ranges
        print("  body_pose min/max:", body_pose.min(), body_pose.max())
        print("  transl min/max:", transl.min(), transl.max())

if __name__ == "__main__":
    main()

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence

ds = Hi4DMultiSequence(
    hi4d_root=r"D:/Hi4D",
    include_patterns=("*/*/smplx_npz/*.npz",)
)

print("Dataset len:", len(ds))
poseA, poseB, goA, goB, trA, trB, fid = ds[0]
print("poseA:", poseA.shape, poseA.dtype)
print("poseB:", poseB.shape, poseB.dtype)
print("goA:", goA.shape, goA.dtype)
print("trA:", trA.shape, trA.dtype)
print("fid:", fid)