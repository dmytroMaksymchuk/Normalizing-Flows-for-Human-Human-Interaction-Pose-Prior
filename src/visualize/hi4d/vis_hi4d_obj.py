import os
from pathlib import Path
import numpy as np
import torch
import smplx
import trimesh


def make_smplx_model(model_folder, device="cpu", gender="neutral", num_betas=10):
    """Create a single-person SMPL-X model"""
    model = smplx.create(
        model_path=model_folder,
        model_type="smplx",
        gender=gender,
        num_betas=num_betas,
        ext="npz",
    ).to(device)
    model.eval()
    return model


@torch.no_grad()
def export_hi4d_npz_to_obj(npz_path, smplx_model_a, smplx_model_b, out_dir, tag=None, device="cpu"):
    """Export two-person frame to a single combined OBJ file"""
    npz_path = str(npz_path)
    d = np.load(npz_path, allow_pickle=True)

    body_pose = d["body_pose"].astype(np.float32)  # (2, 69)
    global_orient = d["global_orient"].astype(np.float32)  # (2, 3)
    transl = d["transl"].astype(np.float32)  # (2, 3)

    if "betas" in d.files:
        betas = d["betas"].astype(np.float32)
    else:
        betas = np.zeros((10,), dtype=np.float32)

    # Normalize betas shape to (2, num_betas)
    num_betas = smplx_model_a.num_betas
    if betas.ndim == 1:
        betas = np.tile(betas[None, :num_betas], (2, 1))
    elif betas.ndim == 2:
        betas = betas[:, :num_betas]
    else:
        raise ValueError(f"Unexpected betas shape: {betas.shape}")

    body_pose63 = body_pose[:, :63]  # (2, 63)

    # Forward pass for person A
    betas_a = torch.from_numpy(betas[0:1]).to(device)
    go_a = torch.from_numpy(global_orient[0:1]).to(device)
    bp_a = torch.from_numpy(body_pose63[0:1]).to(device)
    tr_a = torch.from_numpy(transl[0:1]).to(device)

    out_a = smplx_model_a(
        betas=betas_a,
        global_orient=go_a,
        body_pose=bp_a,
        transl=tr_a,
        return_verts=True
    )
    verts_a = out_a.vertices[0].detach().cpu().numpy()  # (V, 3)
    faces_a = smplx_model_a.faces  # (F, 3)

    # Forward pass for person B
    betas_b = torch.from_numpy(betas[1:2]).to(device)
    go_b = torch.from_numpy(global_orient[1:2]).to(device)
    bp_b = torch.from_numpy(body_pose63[1:2]).to(device)
    tr_b = torch.from_numpy(transl[1:2]).to(device)

    out_b = smplx_model_b(
        betas=betas_b,
        global_orient=go_b,
        body_pose=bp_b,
        transl=tr_b,
        return_verts=True
    )
    verts_b = out_b.vertices[0].detach().cpu().numpy()  # (V, 3)
    faces_b = smplx_model_b.faces  # (F, 3)

    # Combine into single mesh (concatenate verts, offset face indices for person B) [web:63]
    n_verts_a = len(verts_a)
    verts_combined = np.vstack([verts_a, verts_b])
    faces_combined = np.vstack([faces_a, faces_b + n_verts_a])

    # Export to single OBJ
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    stem = tag if tag is not None else Path(npz_path).stem
    out_path = os.path.join(out_dir, f"{stem}_combined.obj")

    mesh_combined = trimesh.Trimesh(
        vertices=verts_combined,
        faces=faces_combined,
        process=False
    )
    mesh_combined.export(out_path)

    return out_path


# --------- Example usage ----------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    SMPLX_FOLDER = r"../../../smplx"

    # Create two separate SMPL-X models (one per person)
    smplx_model_a = make_smplx_model(SMPLX_FOLDER, device=device, gender="neutral", num_betas=10)
    smplx_model_b = make_smplx_model(SMPLX_FOLDER, device=device, gender="neutral", num_betas=10)

    npz_path = r"D:/Hi4D/pair00/dance00/smpl/000131.npz"
    out_dir = r"./output/obj_from_npz"

    combined_path = export_hi4d_npz_to_obj(
        npz_path,
        smplx_model_a,
        smplx_model_b,
        out_dir,
        tag="pair00_dance00_000131",
        device=device
    )
    print("Wrote combined mesh:", combined_path)
