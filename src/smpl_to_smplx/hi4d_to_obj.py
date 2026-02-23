import os
import glob
import numpy as np
import torch
from smplx import SMPL
import trimesh
from tqdm import tqdm

# --------- paths to adjust ---------
HI4D_ROOT = r"D:\Hi4D"
SMPL_MODEL_FOLDER = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo\models"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

# Load SMPL model once
smpl_model_path = os.path.join(SMPL_MODEL_FOLDER, "smpl", "SMPL_NEUTRAL.pkl")
smpl = SMPL(model_path=smpl_model_path, gender='neutral', batch_size=2).to(device)


def process_npz(npz_path: str):
    rel = os.path.relpath(npz_path, HI4D_ROOT)
    parts = rel.split(os.sep)
    if len(parts) < 4:
        return
    pair_id, action_id, smpl_dir, fname = parts[0], parts[1], parts[2], parts[3]
    if smpl_dir != "smpl":
        return

    frame_id = os.path.splitext(fname)[0]

    # Output folder: same level as 'smpl', named 'smpl_obj'
    action_folder = os.path.join(HI4D_ROOT, pair_id, action_id)
    out_dir = os.path.join(action_folder, "smpl_obj")
    os.makedirs(out_dir, exist_ok=True)

    # Load Hi4D NPZ
    data = np.load(npz_path, allow_pickle=True)

    betas = torch.tensor(data['betas'], dtype=torch.float32, device=device)           # (B,10)
    global_orient = torch.tensor(data['global_orient'], dtype=torch.float32, device=device)  # (B,3)
    body_pose = torch.tensor(data['body_pose'], dtype=torch.float32, device=device)   # (B,69)
    transl = torch.tensor(data['transl'], dtype=torch.float32, device=device)         # (B,3)

    B = betas.shape[0]
    smpl_out = smpl(
        betas=betas,
        global_orient=global_orient.view(B, 1, 3),
        body_pose=body_pose.view(B, -1, 3),
        transl=transl,
        pose2rot=True,
        get_skin=True,
    )
    verts = smpl_out.vertices.detach().cpu().numpy()  # (B, 6890, 3)
    faces = smpl.faces

    # One OBJ per person
    for i in range(B):
        mesh = trimesh.Trimesh(vertices=verts[i], faces=faces, process=False)
        out_path = os.path.join(out_dir, f"{frame_id}_person{i}.obj")
        mesh.export(out_path)


def main():
    pattern = os.path.join(HI4D_ROOT, "pair*", "*", "smpl", "*.npz")
    npz_files = glob.glob(pattern)
    print(f"Found {len(npz_files)} npz files")

    for npz_path in tqdm(sorted(npz_files)):
        process_npz(npz_path)


if __name__ == "__main__":
    main()
