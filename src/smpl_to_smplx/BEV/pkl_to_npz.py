import os
import pickle
from pathlib import Path

import numpy as np
import torch


SMPLX_PKL_FOLDER = r"D:\ImageMesh\BEV\results_0.08\smplx"   # folder with person0.pkl, person1.pkl
OUTPUT_FOLDER    = r"D:\ImageMesh\BEV\results_0.08\smplx_npz"


def to_numpy_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_smplx_pkl(fpath):
    try:
        with open(fpath, "rb") as f:
            d = pickle.load(f)
    except EOFError:
        print(f"[WARN] Corrupt or empty pkl, skipping: {fpath}")
        return None

    body_pose     = to_numpy_cpu(d["body_pose"]).astype(np.float32)
    global_orient = to_numpy_cpu(d["global_orient"]).astype(np.float32)
    transl        = to_numpy_cpu(d["transl"]).astype(np.float32)
    betas         = to_numpy_cpu(d["betas"]).astype(np.float32)

    # squeeze batch dim if present
    if body_pose.ndim == 2 and body_pose.shape[0] == 1:
        body_pose     = body_pose[0]
        global_orient = global_orient[0]
        transl        = transl[0]

    return body_pose, global_orient, transl, betas


def main():
    out_dir = Path(OUTPUT_FOLDER)
    out_dir.mkdir(parents=True, exist_ok=True)

    pkl_dir = Path(SMPLX_PKL_FOLDER)
    pkls = sorted(pkl_dir.glob("*.pkl"))
    print(f"Found {len(pkls)} pkl files: {[p.name for p in pkls]}")

    results = []
    for p in pkls:
        res = load_smplx_pkl(p)
        if res is None:
            print(f"Skipping {p.name}")
            continue
        results.append(res)

    if len(results) < 2:
        print(f"[ERROR] Need at least 2 people, got {len(results)}")
        return

    body_pose     = np.stack([r[0] for r in results], axis=0)  # (N, 63)
    global_orient = np.stack([r[1] for r in results], axis=0)  # (N, 3)
    transl        = np.stack([r[2] for r in results], axis=0)  # (N, 3)
    betas         = np.stack([r[3] for r in results], axis=0)  # (N, 10)

    out_path = out_dir / "bev_smplx.npz"
    np.savez_compressed(
        out_path,
        body_pose=body_pose,
        global_orient=global_orient,
        transl=transl,
        betas=betas,
    )
    print(f"Saved {len(results)} people -> {out_path}")


if __name__ == "__main__":
    main()
