"""
BEV NPZ → SMPL OBJ → SMPLX PKL → SMPLX NPZ
Combined pipeline: runs all three conversion steps end-to-end.
"""

import os
import glob
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from smplx import SMPL
import trimesh
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

BEV_OUTPUT_FOLDER  = r"D:\Hi4D\pair00\hug00\bev_test\bev_out"                    # raw BEV .npz files
SMPL_MODEL_FOLDER  = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo\models"
OBJ_OUTPUT_FOLDER  = r"D:\Hi4D\pair00\hug00\bev_test\obj"      # Stage 1 output (OBJ)
SMPLX_PKL_FOLDER   = r"D:\Hi4D\pair00\hug00\bev_test\smplx" # Stage 2 output (PKL)
SMPLX_NPZ_FOLDER   = r"D:\Hi4D\pair00\hug00\bev_test\smplx_npz"  # Stage 3 output (NPZ)

REPO_ROOT          = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo"
PYTHON_EXE         = r"C:\TuDelft\Thesis\dmytro-2025\.venv_py10\Scripts\python.exe"
TEMPLATE_CFG       = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_template.yaml")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smpl_model_path = os.path.join(SMPL_MODEL_FOLDER, "smpl", "SMPL_NEUTRAL.pkl")




# ── Stage 1: BEV NPZ → SMPL OBJ ──────────────────────────────────────────────

def process_bev_npz(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    results = data["results"].item()

    out_dir = OBJ_OUTPUT_FOLDER
    os.makedirs(out_dir, exist_ok=True)
    frame_name = os.path.splitext(os.path.basename(npz_path))[0]

    thetas    = torch.tensor(results["smpl_thetas"], dtype=torch.float32, device=device)  # (N, 72)
    betas     = torch.tensor(results["smpl_betas"],  dtype=torch.float32, device=device)[:, :10]
    cam_trans = torch.tensor(results["cam_trans"],   dtype=torch.float32, device=device)  # (N, 3)

    N = thetas.shape[0]
    global_orient = thetas[:, :3]
    body_pose     = thetas[:, 3:]

    smpl_local = SMPL(model_path=smpl_model_path, gender="neutral", batch_size=N).to(device)
    smpl_out = smpl_local(
        betas=betas,
        global_orient=global_orient.view(N, 1, 3),
        body_pose=body_pose.view(N, 23, 3),
        transl=cam_trans,
        pose2rot=True,
    )
    verts_all = smpl_out.vertices.detach().cpu().numpy()
    faces = smpl_local.faces

    R_x180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float32)

    for i in range(N):
        verts_rotated = verts_all[i] @ R_x180.T  # (6890, 3)
        mesh = trimesh.Trimesh(vertices=verts_rotated, faces=faces, process=False)
        mesh.export(os.path.join(out_dir, f"{frame_name}_person{i}.obj"))


def stage1_bev_to_obj():
    print("\n=== Stage 1: BEV NPZ → SMPL OBJ ===")
    npz_files = glob.glob(os.path.join(BEV_OUTPUT_FOLDER, "**", "*.npz"), recursive=True)
    print(f"Found {len(npz_files)} BEV NPZ files")
    for npz_path in tqdm(sorted(npz_files)):
        try:
            process_bev_npz(npz_path)
        except Exception as e:
            print(f"Failed {npz_path}: {e}")


# ── Stage 2: SMPL OBJ → SMPLX PKL (via transfer_model) ──────────────────────

def stage2_smpl_to_smplx():
    print("\n=== Stage 2: SMPL OBJ → SMPLX PKL ===")
    os.makedirs(SMPLX_PKL_FOLDER, exist_ok=True)

    cfg_path = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_bev.yaml")
    with open(TEMPLATE_CFG, "r") as f:
        txt = f.read()
    txt = txt.replace("__DATA_FOLDER__",   OBJ_OUTPUT_FOLDER.replace("\\", "/"))
    txt = txt.replace("__OUTPUT_FOLDER__", SMPLX_PKL_FOLDER.replace("\\", "/"))
    with open(cfg_path, "w") as f:
        f.write(txt)

    os.chdir(REPO_ROOT)
    subprocess.run(
        [PYTHON_EXE, "-m", "transfer_model", "--exp-cfg", cfg_path],
        check=True,
    )

    import pickle
    pkls = sorted(Path(SMPLX_PKL_FOLDER).glob("*.pkl"))
    for p in pkls[:4]:
        with open(p, "rb") as f:
            d = pickle.load(f)
        print(p.name, d["body_pose"].shape, d["body_pose"][0, :3])


# ── Stage 3: SMPLX PKL → SMPLX NPZ ──────────────────────────────────────────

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

    return {
        "body_pose": to_numpy_cpu(d["body_pose"]).astype(np.float32),
        "global_orient": to_numpy_cpu(d["global_orient"]).astype(np.float32),
        "transl": to_numpy_cpu(d["transl"]).astype(np.float32),
        "betas": to_numpy_cpu(d["betas"]).astype(np.float32),
    }


def extract_person_from_data(data, idx=None):
    body_pose = data["body_pose"]
    global_orient = data["global_orient"]
    transl = data["transl"]
    betas = data["betas"]

    # Case A: single-person PKL
    if body_pose.ndim == 2:   # (21, 3)
        return (
            body_pose,
            global_orient.reshape(3),
            transl.reshape(3),
            betas.reshape(-1),
        )

    # Case B: batched PKL duplicated for every output file
    if body_pose.ndim == 3:   # (B, 21, 3)
        if idx is None:
            raise ValueError("Need batch index for batched PKL")
        return (
            body_pose[idx],
            global_orient[idx],
            transl[idx],
            betas[idx],
        )

    raise ValueError(f"Unexpected body_pose shape: {body_pose.shape}")


def stage3_pkl_to_npz():
    print("\n=== Stage 3: SMPLX PKL → SMPLX NPZ ===")
    out_dir = Path(SMPLX_NPZ_FOLDER)
    out_dir.mkdir(parents=True, exist_ok=True)

    pkls = sorted(Path(SMPLX_PKL_FOLDER).glob("*.pkl"))
    print(f"Found {len(pkls)} pkl files")
    if not pkls:
        return

    loaded = [(p, load_smplx_pkl(p)) for p in pkls]
    loaded = [(p, d) for p, d in loaded if d is not None]
    if not loaded:
        return

    sample_shape = loaded[0][1]["body_pose"].shape
    batched_mode = (len(sample_shape) == 3)

    from collections import defaultdict
    frame_map = defaultdict(list)

    if batched_mode:
        # Every PKL may be identical and contain the full batch.
        # We trust sorted filenames to match batch row order.
        batch_size = loaded[0][1]["body_pose"].shape[0]
        if batch_size != len(loaded):
            print(
                f"[WARN] Batched PKL size ({batch_size}) != num PKLs ({len(loaded)}). "
                f"Proceeding with min size."
            )
        usable = min(batch_size, len(loaded))

        for global_idx, (p, d) in enumerate(loaded[:usable]):
            parts = p.stem.rsplit("_person", 1)
            if len(parts) != 2:
                print(f"[WARN] Unexpected filename format: {p.name}")
                continue

            frame_name = parts[0]
            try:
                person_id = int(parts[1])
            except ValueError:
                print(f"[WARN] Bad person id in: {p.name}")
                continue

            bp, go, tr, be = extract_person_from_data(d, idx=global_idx)
            frame_map[frame_name].append((person_id, bp, go, tr, be))
    else:
        for p, d in loaded:
            parts = p.stem.rsplit("_person", 1)
            if len(parts) != 2:
                print(f"[WARN] Unexpected filename format: {p.name}")
                continue

            frame_name = parts[0]
            try:
                person_id = int(parts[1])
            except ValueError:
                print(f"[WARN] Bad person id in: {p.name}")
                continue

            bp, go, tr, be = extract_person_from_data(d)
            frame_map[frame_name].append((person_id, bp, go, tr, be))

    print(f"Found {len(frame_map)} frames")
    saved, skipped = 0, 0

    for frame_name, people in sorted(frame_map.items()):
        people = sorted(people, key=lambda x: x[0])  # sort by person id

        if len(people) < 2:
            print(f"[WARN] Skipping {frame_name}: only {len(people)} person(s)")
            skipped += 1
            continue

        out_path = out_dir / f"{frame_name}.npz"
        np.savez_compressed(
            out_path,
            body_pose=np.stack([x[1] for x in people]),       # (N, 21, 3)
            global_orient=np.stack([x[2] for x in people]),   # (N, 3)
            transl=np.stack([x[3] for x in people]),          # (N, 3)
            betas=np.stack([x[4] for x in people]),           # (N, 10) usually
        )
        saved += 1

    print(f"Done: {saved} frames saved, {skipped} skipped → {out_dir}")




# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    # stage1_bev_to_obj()
    # stage2_smpl_to_smplx()
    stage3_pkl_to_npz()
    print("\nDone! Final output: ", Path(SMPLX_NPZ_FOLDER) / "bev_smplx.npz")


if __name__ == "__main__":
    main()
