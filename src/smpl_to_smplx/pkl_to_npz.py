import os
import glob
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HI4D_ROOT = r"D:\Hi4D"
SMPLX_ROOT = HI4D_ROOT       # where to write npz, relative to pairXX/actionYY/smplx
PKL_SUBDIR = "smplx_pkl"         # folder with input pkl files
OUT_SUBDIR = "smplx_npz"     # new folder for combined npz
MAX_WORKERS = 1


def to_numpy_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def find_sequences(root):
    pattern = os.path.join(root, "pair*", "*", PKL_SUBDIR)
    return sorted(glob.glob(pattern))


def load_smplx_pkl(fpath):
    try:
        with open(fpath, "rb") as f:
            d = pickle.load(f)
    except EOFError:
        print(f"[WARN] Corrupt or empty pkl, skipping: {fpath}")
        return None

    body_pose = to_numpy_cpu(d["body_pose"]).astype(np.float32)
    global_orient = to_numpy_cpu(d["global_orient"]).astype(np.float32)
    transl = to_numpy_cpu(d["transl"]).astype(np.float32)
    betas = to_numpy_cpu(d["betas"]).astype(np.float32)

    if body_pose.ndim == 2 and body_pose.shape[0] == 1:
        body_pose = body_pose[0]
        global_orient = global_orient[0]
        transl = transl[0]

    return body_pose, global_orient, transl, betas


def convert_sequence(seq_smplx_dir):
    print(f"Processing: {seq_smplx_dir}")
    seq_smplx_dir = Path(seq_smplx_dir)
    out_dir = seq_smplx_dir.parent / OUT_SUBDIR
    out_dir.mkdir(exist_ok=True)

    pkls = sorted(seq_smplx_dir.glob("*.pkl"))
    if not pkls:
        return f"{seq_smplx_dir}: no pkls"

    # group pkls by frame id
    by_frame = {}
    for p in pkls:
        name = p.stem  # e.g. 000010_person0
        frame_id = name[:6]
        person_id = name[-1]   # '0' or '1'
        by_frame.setdefault(frame_id, {})[person_id] = p

    n_out = 0
    for frame_id, persons in by_frame.items():
        if len(persons) != 2:
            continue

        keys = sorted(persons.keys())
        pA_path = persons[keys[0]]
        pB_path = persons[keys[1]]

        resA = load_smplx_pkl(pA_path)
        if resA is None:
            continue
        bodyA, goA, trA, betasA = resA

        resB = load_smplx_pkl(pB_path)
        if resB is None:
            continue
        bodyB, goB, trB, betasB = resB

        body_pose = np.stack([bodyA, bodyB], axis=0).astype(np.float32)
        global_orient = np.stack([goA, goB], axis=0).astype(np.float32)
        transl = np.stack([trA, trB], axis=0).astype(np.float32)
        betas = np.stack([betasA, betasB], axis=0).astype(np.float32)

        out_path = out_dir / f"{frame_id}.npz"
        np.savez_compressed(
            out_path,
            body_pose=body_pose,
            global_orient=global_orient,
            transl=transl,
            betas=betas,
        )
        n_out += 1

    return f"{seq_smplx_dir}: wrote {n_out} frames"


def main():
    seq_dirs = find_sequences(HI4D_ROOT)
    print(f"Found {len(seq_dirs)} sequences with smplx pkls")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(convert_sequence, seq): seq for seq in seq_dirs}
        for fut in as_completed(futures):
            try:
                msg = fut.result()
                if msg:
                    print(msg)
            except Exception as e:
                print(f"[ERROR] {futures[fut]}: {e}")


if __name__ == "__main__":
    main()
