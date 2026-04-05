import glob
import os
import pickle
import subprocess
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from smplx import SMPL
import trimesh
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

DATASET_ROOT       = r"D:\Hi4D\pair00"
SMPL_MODEL_FOLDER  = r"C:\TuDelft\Thesis\dmytro-2025\external\smplx_repo\models"

REPO_ROOT          = r"C:\TuDelft\Thesis\dmytro-2025\external\smplx_repo"
PYTHON_EXE         = r"C:\TuDelft\Thesis\dmytro-2025\.venv_py10\Scripts\python.exe"
TEMPLATE_CFG       = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_template.yaml")

# Optional filters
ONLY_CATEGORIES = ["hug00"]
ONLY_CAMERAS = ["4", "52"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smpl_model_path = os.path.join(SMPL_MODEL_FOLDER, "smpl", "SMPL_NEUTRAL.pkl")


# ── Discovery ─────────────────────────────────────────────────────────────────

def discover_runs(root: Path):
    runs = []
    for bev_dir in sorted(root.glob("*/bev_test/*/bev_out")):
        if not bev_dir.is_dir():
            continue
        if not any(bev_dir.glob("*.npz")):
            continue

        camera_id = bev_dir.parent.name
        category = bev_dir.parent.parent.parent.name

        if ONLY_CATEGORIES and category not in ONLY_CATEGORIES:
            continue
        if ONLY_CAMERAS and camera_id not in ONLY_CAMERAS:
            continue

        runs.append((category, camera_id))
    return runs


def get_paths(category: str, camera_id: str):
    base = Path(DATASET_ROOT) / category / "bev_test" / camera_id
    return {
        "bev_out": base / "bev_out",
        "obj": base / "obj",
        "smplx": base / "smplx",
        "smplx_npz": base / "smplx_npz",
    }


# ── Stage 1: BEV NPZ → SMPL OBJ ──────────────────────────────────────────────

def process_bev_npz(npz_path: str, out_dir: str):
    data = np.load(npz_path, allow_pickle=True)
    results = data["results"].item()

    os.makedirs(out_dir, exist_ok=True)
    frame_name = os.path.splitext(os.path.basename(npz_path))[0]

    thetas = torch.tensor(results["smpl_thetas"], dtype=torch.float32, device=device)
    betas = torch.tensor(results["smpl_betas"], dtype=torch.float32, device=device)[:, :10]
    cam_trans = torch.tensor(results["cam_trans"], dtype=torch.float32, device=device)

    N = thetas.shape[0]
    global_orient = thetas[:, :3]
    body_pose = thetas[:, 3:]

    smpl_local = SMPL(model_path=smpl_model_path, gender="neutral", batch_size=N).to(device)
    smpl_out = smpl_local(
        betas=betas,
        global_orient=global_orient.view(N, 1, 3),
        body_pose=body_pose.view(N, 23, 3),
        transl=cam_trans.view(N, 3),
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
        verts_rotated = verts_all[i] @ R_x180.T
        mesh = trimesh.Trimesh(vertices=verts_rotated, faces=faces, process=False)
        mesh.export(os.path.join(out_dir, f"{frame_name}_person{i}.obj"))


def process_bev_npz_verts_from_BEV(npz_path: str, out_dir: str):
    data = np.load(npz_path, allow_pickle=True)
    results = data["results"].item()

    os.makedirs(out_dir, exist_ok=True)
    frame_name = os.path.splitext(os.path.basename(npz_path))[0]

    verts_all = results["verts"]
    cam_trans = results["cam_trans"]
    verts_all += cam_trans[:, None, :]

    smpl_model = SMPL(
        model_path=smpl_model_path,
        gender="neutral",
        batch_size=1,
    ).to(device)

    faces = smpl_model.faces
    if hasattr(faces, "cpu"):
        faces = faces.cpu().numpy()
    faces = np.asarray(faces, dtype=np.int64)

    if hasattr(verts_all, "cpu"):
        verts_all = verts_all.cpu().numpy()

    R_x180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float32)

    verts_all = verts_all @ R_x180.T

    for i in range(len(verts_all)):
        mesh = trimesh.Trimesh(vertices=verts_all[i], faces=faces, process=False)
        mesh.export(os.path.join(out_dir, f"{frame_name}_person{i}.obj"))


def stage1_bev_to_obj(category: str, camera_id: str):
    paths = get_paths(category, camera_id)
    bev_output_folder = paths["bev_out"]
    obj_output_folder = paths["obj"]

    print(f"\n=== Stage 1: BEV NPZ → SMPL OBJ [{category} / camera {camera_id}] ===")
    npz_files = glob.glob(os.path.join(str(bev_output_folder), "**", "*.npz"), recursive=True)
    print(f"Found {len(npz_files)} BEV NPZ files")
    for npz_path in tqdm(sorted(npz_files), desc=f"stage1 {category} cam {camera_id}"):
        try:
            process_bev_npz_verts_from_BEV(npz_path, str(obj_output_folder))
        except Exception as e:
            print(f"Failed {npz_path}: {e}")


# ── Stage 2: SMPL OBJ → SMPLX PKL (via transfer_model) ──────────────────────

def stage2_smpl_to_smplx(category: str, camera_id: str):
    paths = get_paths(category, camera_id)
    obj_output_folder = paths["obj"]
    smplx_pkl_folder = paths["smplx"]

    print(f"\n=== Stage 2: SMPL OBJ → SMPLX PKL [{category} / camera {camera_id}] ===")
    os.makedirs(smplx_pkl_folder, exist_ok=True)

    cfg_path = os.path.join(REPO_ROOT, "config_files", f"smpl2smplx_{category}_cam{camera_id}.yaml")
    with open(TEMPLATE_CFG, "r") as f:
        txt = f.read()
    txt = txt.replace("__DATA_FOLDER__", str(obj_output_folder).replace("\\", "/"))
    txt = txt.replace("__OUTPUT_FOLDER__", str(smplx_pkl_folder).replace("\\", "/"))
    with open(cfg_path, "w") as f:
        f.write(txt)

    os.chdir(REPO_ROOT)
    subprocess.run(
        [PYTHON_EXE, "-m", "transfer_model", "--exp-cfg", cfg_path],
        check=True,
    )

    pkls = sorted(Path(smplx_pkl_folder).glob("*.pkl"))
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

    if body_pose.ndim == 2:
        return (
            body_pose,
            global_orient.reshape(3),
            transl.reshape(3),
            betas.reshape(-1),
        )

    if body_pose.ndim == 3:
        if idx is None:
            raise ValueError("Need batch index for batched PKL")
        return (
            body_pose[idx],
            global_orient[idx],
            transl[idx],
            betas[idx],
        )

    raise ValueError(f"Unexpected body_pose shape: {body_pose.shape}")


def stage3_pkl_to_npz(category: str, camera_id: str):
    paths = get_paths(category, camera_id)
    smplx_pkl_folder = paths["smplx"]
    smplx_npz_folder = paths["smplx_npz"]

    print(f"\n=== Stage 3: SMPLX PKL → SMPLX NPZ [{category} / camera {camera_id}] ===")
    out_dir = Path(smplx_npz_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    pkls = sorted(Path(smplx_pkl_folder).glob("*.pkl"))
    print(f"Found {len(pkls)} pkl files")
    if not pkls:
        return

    loaded = [(p, load_smplx_pkl(p)) for p in pkls]
    loaded = [(p, d) for p, d in loaded if d is not None]
    if not loaded:
        return

    sample_shape = loaded[0][1]["body_pose"].shape
    batched_mode = (len(sample_shape) == 3)

    frame_map = defaultdict(list)

    if batched_mode:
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
        people = sorted(people, key=lambda x: x[0])

        if len(people) < 2:
            print(f"[WARN] Skipping {frame_name}: only {len(people)} person(s)")
            skipped += 1
            continue

        out_path = out_dir / f"{frame_name}.npz"
        np.savez_compressed(
            out_path,
            body_pose=np.stack([x[1] for x in people]),
            global_orient=np.stack([x[2] for x in people]),
            transl=np.stack([x[3] for x in people]),
            betas=np.stack([x[4] for x in people]),
        )
        saved += 1

    print(f"Done: {saved} frames saved, {skipped} skipped → {out_dir}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    root = Path(DATASET_ROOT)
    runs = discover_runs(root)

    if not runs:
        print(f"No category/camera BEV outputs found under: {root}")
        print("Expected structure: {DATASET_ROOT}/{category}/bev_test/{camera_id}/bev_out/*.npz")
        return

    print(f"Discovered {len(runs)} run(s):")
    for category, camera_id in runs:
        print(f"  - {category} / camera {camera_id}")

    failures = []
    for category, camera_id in runs:
        try:
            # stage1_bev_to_obj(category, camera_id)
            # stage2_smpl_to_smplx(category, camera_id)
            stage3_pkl_to_npz(category, camera_id)
            print(f"\nDone run: {category} / camera {camera_id}")
            print(f"Final output: {get_paths(category, camera_id)['smplx_npz']}")
        except Exception as e:
            print(f"\n[ERROR] Run failed: {category} / camera {camera_id} -> {e}")
            failures.append((category, camera_id))

    print("\n=== Summary ===")
    print(f"Succeeded: {len(runs) - len(failures)}/{len(runs)}")
    if failures:
        print("Failed runs:")
        for category, camera_id in failures:
            print(f"  - {category} / camera {camera_id}")


if __name__ == "__main__":
    main()