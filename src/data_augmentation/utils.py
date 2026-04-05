from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """[B, 3] -> [B, 3, 3]"""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = aa / angle
    ca, sa = angle.cos(), angle.sin()
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1).reshape(-1, 3, 3)
    I = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0)
    return I + sa.unsqueeze(-1) * K + (1 - ca).unsqueeze(-1) * (K @ K)


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] -> [B, 3] via log map."""
    # Uses the Rodrigues log map
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    angle = torch.acos(((trace - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))  # [B]
    denom = (2 * angle.sin()).unsqueeze(-1).clamp(min=1e-8)
    axis = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1) / denom  # [B, 3]
    return axis * angle.unsqueeze(-1)


def random_small_rotation(batch_size: int, sigma_rad: float, device: torch.device) -> torch.Tensor:
    """
    Sample small random rotation matrices by perturbing around identity.
    Returns [B, 3, 3].
    """
    axis = torch.randn(batch_size, 3, device=device)
    axis = torch.nn.functional.normalize(axis, dim=-1)
    angle = torch.randn(batch_size, device=device) * sigma_rad  # [B]
    aa = axis * angle.unsqueeze(-1)  # [B, 3]
    return axis_angle_to_matrix(aa)  # [B, 3, 3]

def write_obj(
    path: Path,
    verts: torch.Tensor,           # [V, 3]
    faces: torch.Tensor,           # [F, 3]  zero-indexed
    contact_verts: torch.Tensor | None = None,  # 1-D index tensor of contact vertices
) -> None:
    """
    Write mesh to OBJ with an MTL material file.
    Faces that contain at least one contact vertex are coloured red,
    all others are grey.

    Args:
        path:           output .obj path
        verts:          [V, 3] vertex positions
        faces:          [F, 3] zero-indexed triangle indices
        contact_verts:  optional 1-D tensor of vertex indices in contact
    """
    verts_np = verts.detach().cpu().numpy()
    faces_np = (
        faces.detach().cpu().numpy()
        if isinstance(faces, torch.Tensor)
        else np.array(faces)
    )

    mtl_path = path.with_suffix(".mtl")
    write_mtl(mtl_path)

    # Build a boolean mask over vertices
    contact_mask = np.zeros(len(verts_np), dtype=bool)
    if contact_verts is not None and len(contact_verts) > 0:
        idx = contact_verts.detach().cpu().numpy()
        contact_mask[idx] = True

    # A face is "contact" if ANY of its 3 vertices is a contact vertex
    face_is_contact = contact_mask[faces_np].any(axis=1)  # [F]

    with open(path, "w") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("# SMPL-X mesh\n")

        for v in verts_np:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Write default (grey) faces
        default_faces = faces_np[~face_is_contact]
        if len(default_faces):
            f.write("usemtl default\n")
            for face in default_faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        # Write contact (red) faces
        contact_faces = faces_np[face_is_contact]
        if len(contact_faces):
            f.write("usemtl contact\n")
            for face in contact_faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

def write_combined_obj(
    path: Path,
    vA: torch.Tensor,              # [V, 3]
    vB: torch.Tensor,              # [V, 3]
    faces: torch.Tensor,           # [F, 3] zero-indexed, same topology for both
    contact_iA: torch.Tensor | None = None,  # contact vertex indices in A
    contact_iB: torch.Tensor | None = None,  # contact vertex indices in B
) -> None:
    """
    Write both persons into a single OBJ file.
    Person A vertices come first, person B vertices are offset by len(vA).
    Contact faces are red, all others grey.
    """
    vA_np = vA.detach().cpu().numpy()
    vB_np = vB.detach().cpu().numpy()
    faces_np = (
        faces.detach().cpu().numpy()
        if isinstance(faces, torch.Tensor)
        else np.array(faces)
    )

    mtl_path = path.with_suffix(".mtl")
    write_mtl(mtl_path)

    V = len(vA_np)  # vertex count per person (same for both, shared SMPL-X topology)

    # Contact masks per person
    mask_A = np.zeros(V, dtype=bool)
    mask_B = np.zeros(V, dtype=bool)
    if contact_iA is not None and len(contact_iA):
        mask_A[contact_iA.detach().cpu().numpy()] = True
    if contact_iB is not None and len(contact_iB):
        mask_B[contact_iB.detach().cpu().numpy()] = True

    # Face-level contact flag per person
    A_face_contact = mask_A[faces_np].any(axis=1)  # [F]
    B_face_contact = mask_B[faces_np].any(axis=1)  # [F]

    # Person B faces are offset by V so they index into the second block of vertices
    faces_B = faces_np + V

    with open(path, "w") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("# SMPL-X combined mesh — person A + person B\n\n")

        # ── Vertices: A first, then B ────────────────────────────────
        f.write("# Person A vertices\n")
        for v in vA_np:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        f.write("# Person B vertices\n")
        for v in vB_np:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # ── Person A faces ───────────────────────────────────────────
        f.write("\ng person_A\n")

        default_A = faces_np[~A_face_contact]
        if len(default_A):
            f.write("usemtl default\n")
            for face in default_A:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        contact_A = faces_np[A_face_contact]
        if len(contact_A):
            f.write("usemtl contact\n")
            for face in contact_A:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        # ── Person B faces (offset indices) ─────────────────────────
        f.write("\ng person_B\n")

        default_B = faces_B[~B_face_contact]
        if len(default_B):
            f.write("usemtl default\n")
            for face in default_B:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        contact_B = faces_B[B_face_contact]
        if len(contact_B):
            f.write("usemtl contact\n")
            for face in contact_B:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
def write_mtl(path: Path) -> None:
    """Write a minimal MTL file with two materials: default (grey) and contact (red)."""
    with open(path, "w") as f:
        f.write("# SMPL-X materials\n\n")

        f.write("newmtl default\n")
        f.write("Kd 0.7 0.7 0.7\n")   # diffuse grey
        f.write("Ka 0.1 0.1 0.1\n")   # ambient
        f.write("Ks 0.0 0.0 0.0\n\n") # no specular

        f.write("newmtl contact\n")
        f.write("Kd 0.9 0.1 0.1\n")   # diffuse red
        f.write("Ka 0.2 0.0 0.0\n")
        f.write("Ks 0.0 0.0 0.0\n")