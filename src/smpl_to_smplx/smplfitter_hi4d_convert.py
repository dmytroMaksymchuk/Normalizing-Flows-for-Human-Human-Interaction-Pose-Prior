import os
import glob
import pickle
import numpy as np
import torch
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────
HI4D_ROOT = r"E:\TUDelft\Thesis\Hi4D"
BODY_MODELS_DIR = r"C:\Users\Dima\AppData\Local\smplfitter\smplfitter\body_models"
os.environ["DATA_ROOT"] = r"C:\Users\Dima\AppData\Local\smplfitter\smplfitter"

SKIP_CONVERTED = True
BATCH_SIZE = 512        
NUM_ITER = 3          
NUM_BETAS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── SETUP ────────────────────────────────────────────────────────────────────
os.environ["SMPLFITTER_BODY_MODELS"] = BODY_MODELS_DIR

from smplfitter.pt import BodyModel, BodyConverter

print(f"Using device: {DEVICE}")
bm_in  = BodyModel('smpl',  'neutral', num_betas=NUM_BETAS).to(DEVICE)
bm_out = BodyModel('smplx', 'neutral', num_betas=NUM_BETAS).to(DEVICE)
converter = BodyConverter(bm_in, bm_out).to(DEVICE)
converter = torch.jit.script(converter)
print("Converter ready.")

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def find_action_folders(root):
    all_paths = []
    for i in range(0, 20):  # pair00 to pair19
        pair_name = f"pair{i:02d}"
        pattern = os.path.join(root, pair_name, "*", "smpl_obj")
        all_paths.extend(glob.glob(pattern))
    return sorted(all_paths)


def load_smpl_from_pkl(pkl_path):
    """Load a single SMPL frame from a .pkl file (Hi4D format)."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    # Hi4D stores pose (72,) and shape (10,) and trans (3,)
    pose  = np.array(data["pose"],  dtype=np.float32)   # (72,) axis-angle
    shape = np.array(data["shape"], dtype=np.float32)   # (10,)
    trans = np.array(data["trans"], dtype=np.float32)   # (3,)
    return pose, shape, trans


def load_smpl_from_obj(obj_path):
    """
    If Hi4D stores raw .obj meshes (vertices only, no parameters),
    we cannot use BodyConverter directly — we need BodyFitter instead.
    This function loads vertices from an .obj file.
    """
    vertices = []
    with open(obj_path, "r") as f:
        for line in f:
            if line.startswith("v "):
                _, x, y, z = line.split()
                vertices.append([float(x), float(y), float(z)])
    return np.array(vertices, dtype=np.float32)  # (6890, 3)


def convert_batch_from_params(pose_list, shape_list, trans_list):
    """Run BodyConverter on a batch of SMPL parameters."""
    pose_t  = torch.tensor(np.stack(pose_list),  device=DEVICE)  # (B, 72)
    shape_t = torch.tensor(np.stack(shape_list), device=DEVICE)  # (B, 10)
    trans_t = torch.tensor(np.stack(trans_list), device=DEVICE)  # (B, 3)

    with torch.no_grad():
        out = converter.convert(
            pose_rotvecs=pose_t,
            shape_betas=shape_t,
            trans=trans_t,
        )
    return out


def convert_batch_from_vertices(vertices_list):
    """
    Fallback: fit SMPL-X to raw vertices using BodyFitter (two-step).
    First fit SMPL to the vertices, then convert to SMPL-X.
    """
    from smplfitter.pt import BodyFitter
    fitter = BodyFitter(bm_in).to(DEVICE)
    fitter = torch.jit.script(fitter)

    verts_t = torch.tensor(np.stack(vertices_list), device=DEVICE)  # (B, 6890, 3)
    with torch.no_grad():
        fit = fitter.fit(
            target_vertices=verts_t,
            num_iter=NUM_ITER,
            beta_regularizer=1.0,
        )
    return convert_batch_from_params(
        fit["pose_rotvecs"].cpu().numpy(),
        fit["shape_betas"].cpu().numpy(),
        fit["trans"].cpu().numpy(),
    )


def save_result(out_dict, frame_idx, out_folder, frame_name):
    """Save one frame's SMPL-X result as a .pkl file."""
    result = {
        "pose_rotvecs": out_dict["pose_rotvecs"][frame_idx].cpu().numpy(),   # (55*3,) or (165,)
        "shape_betas":  out_dict["shape_betas"][frame_idx].cpu().numpy(),    # (10,)
        "trans":        out_dict["trans"][frame_idx].cpu().numpy(),           # (3,)
    }
    out_path = os.path.join(out_folder, frame_name.replace(".pkl", "_smplx.pkl")
                                                   .replace(".obj", "_smplx.pkl"))
    with open(out_path, "wb") as f:
        pickle.dump(result, f)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def process_folder(smpl_folder):
    """
    Process one action folder. Detects whether Hi4D stores
    .pkl parameter files or raw .obj meshes.
    """
    out_folder = os.path.join(os.path.dirname(smpl_folder), "smplx_new")
    os.makedirs(out_folder, exist_ok=True)

    # Detect input format
    pkl_files = sorted(f for f in os.listdir(smpl_folder) if f.endswith(".pkl"))
    obj_files = sorted(f for f in os.listdir(smpl_folder) if f.endswith(".obj"))

    if pkl_files:
        in_files, mode = pkl_files, "pkl"
    elif obj_files:
        in_files, mode = obj_files, "obj"
    else:
        print(f"  [SKIP] No input files in {smpl_folder}")
        return

    # Skip if already fully converted
    if SKIP_CONVERTED:
        done = {f for f in os.listdir(out_folder) if f.endswith(".pkl")}
        in_files = [f for f in in_files
                    if f.replace(".pkl", "_smplx.pkl")
                        .replace(".obj", "_smplx.pkl") not in done]
        if not in_files:
            return

    # Process in batches
    for batch_start in range(0, len(in_files), BATCH_SIZE):
        batch_files = in_files[batch_start : batch_start + BATCH_SIZE]

        if mode == "pkl":
            poses, shapes, transes = [], [], []
            for fname in batch_files:
                p, s, t = load_smpl_from_pkl(os.path.join(smpl_folder, fname))
                poses.append(p); shapes.append(s); transes.append(t)
            out = convert_batch_from_params(poses, shapes, transes)
        else:  # obj
            verts = [load_smpl_from_obj(os.path.join(smpl_folder, f)) for f in batch_files]
            out = convert_batch_from_vertices(verts)

        for i, fname in enumerate(batch_files):
            save_result(out, i, out_folder, fname)


def main():
    action_folders = find_action_folders(HI4D_ROOT)
    print(f"Found {len(action_folders)} action folders")

    for smpl_folder in tqdm(action_folders, desc="Folders"):
        try:
            process_folder(smpl_folder)
        except Exception as e:
            print(f"\n[ERROR] {smpl_folder}: {e}")

    print("All done.")


if __name__ == "__main__":
    main()