import os
import glob
import numpy as np
import torch
from smplx import SMPL
import trimesh
from tqdm import tqdm

BEV_OUTPUT_FOLDER = r"D:\ImageMesh\BEV"  # folder with per-image .npz files
SMPL_MODEL_FOLDER = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo\models"
OBJ_OUTPUT_FOLDER = r"D:\ImageMesh\BEV"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

smpl_model_path = os.path.join(SMPL_MODEL_FOLDER, "smpl", "SMPL_NEUTRAL.pkl")


def process_bev_npz(npz_path: str, smpl: SMPL):
    data = np.load(npz_path, allow_pickle=True)

    # Unwrap the nested dict stored under 'results'
    results = data['results'].item()

    image_name = os.path.splitext(os.path.basename(npz_path))[0]
    out_dir = os.path.join(OBJ_OUTPUT_FOLDER, image_name)
    os.makedirs(out_dir, exist_ok=True)

    # BEV already saves vertices — use them directly, no SMPL forward pass needed
    # if 'verts' in results:
    #     verts_all = results['verts']  # (N, 6890, 3)
    #     faces = smpl.faces
    #     for i, verts in enumerate(verts_all):
    #         mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    #         mesh.export(os.path.join(out_dir, f"person{i}.obj"))
    #     return

    # Fallback: reconstruct from parameters
    thetas = torch.tensor(results['smpl_thetas'], dtype=torch.float32, device=device)  # (N, 72)
    betas = torch.tensor(results['smpl_betas'], dtype=torch.float32, device=device)  # (N, 10)
    betas = betas[:, :10]
    cam_trans = torch.tensor(results['cam_trans'], dtype=torch.float32, device=device)  # (N, 3)

    N = thetas.shape[0]
    global_orient = thetas[:, :3]
    body_pose = thetas[:, 3:]

    smpl_local = SMPL(model_path=smpl_model_path, gender='neutral', batch_size=N).to(device)
    smpl_out = smpl_local(
        betas=betas,
        global_orient=global_orient.view(N, 1, 3),
        body_pose=body_pose.view(N, 23, 3),
        transl=cam_trans,
        pose2rot=True,
    )
    verts_all = smpl_out.vertices.detach().cpu().numpy()
    faces = smpl_local.faces

    for i in range(N):
        mesh = trimesh.Trimesh(vertices=verts_all[i], faces=faces, process=False)
        mesh.export(os.path.join(out_dir, f"person{i}.obj"))


def main():
    # BEV saves one .npz per input image
    npz_files = glob.glob(os.path.join(BEV_OUTPUT_FOLDER, "**", "*.npz"), recursive=True)
    print(f"Found {len(npz_files)} BEV NPZ files")

    # Load SMPL once with batch_size=1 as a dummy; will reinit per image
    smpl = SMPL(model_path=smpl_model_path, gender='neutral', batch_size=1).to(device)

    for npz_path in tqdm(sorted(npz_files)):
        try:
            process_bev_npz(npz_path, smpl)
        except Exception as e:
            print(f"Failed {npz_path}: {e}")


if __name__ == "__main__":
    main()
