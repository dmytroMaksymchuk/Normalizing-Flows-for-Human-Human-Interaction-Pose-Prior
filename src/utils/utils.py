from pathlib import Path

import torch


@torch.no_grad()
def export_pair_obj(bm, poseA, poseB, goA, goB, trA, trB, betasA, betasB, out, out_dir, tag):
    out_dir = Path(out_dir)

    # Flatten body poses for BodyModel: [B,63]
    A_gt = poseA.reshape(poseA.shape[0], -1).cpu()
    B_gt = poseB.reshape(poseB.shape[0], -1).cpu()
    A_rec = out["poseA_hat"].reshape(out["poseA_hat"].shape[0], -1).cpu()
    B_rec = out["poseB_hat"].reshape(out["poseB_hat"].shape[0], -1).cpu()

    goA = goA.cpu()
    goB = goB.cpu()
    trA = trA.cpu()
    trB = trB.cpu()
    betasA = betasA.cpu()
    betasB = betasB.cpu()

    # Forward pass uses global_orient + body_pose + transl. [web:106]
    bodyA_gt = bm(pose_body=A_gt, root_orient=goA, trans=trA, betas=betasA)
    bodyB_gt = bm(pose_body=B_gt, root_orient=goB, trans=trB, betas=betasB)

    bodyA_rec = bm(pose_body=A_rec, root_orient=goA, trans=trA, betas=betasA)
    bodyB_rec = bm(pose_body=B_rec, root_orient=goB, trans=trB, betas=betasB)

    faces = bm.f.detach().cpu().numpy()

    Agt_v = bodyA_gt.v[0].detach().cpu().numpy()
    Bgt_v = bodyB_gt.v[0].detach().cpu().numpy()
    Arc_v = bodyA_rec.v[0].detach().cpu().numpy()
    Brc_v = bodyB_rec.v[0].detach().cpu().numpy()

    write_obj_combined(out_dir / f"{tag}_gt_pair.obj",  Agt_v, faces, Bgt_v, faces)
    write_obj_combined(out_dir / f"{tag}_rec_pair.obj", Arc_v, faces, Brc_v, faces)

@torch.no_grad()
def export_single_pair_obj(
    bm,
    poseA, poseB,   # reconstructed poses [B,21,3]
    goA, goB,               # global_orient [B,3] (axis-angle)
    trA, trB,               # transl [B,3]
    betasA, betasB,         # shape [B, num_betas]
    out_dir,
    tag,
):
    """
    Export a single pair (A_hat, B_hat) into one OBJ:
      - both people in the same file, as two groups personA / personB.
    """

    out_dir = Path(out_dir)

    # Flatten body poses for BodyModel: [B,63]
    A_rec = poseA.reshape(poseA.shape[0], -1).cpu()
    B_rec = poseB.reshape(poseB.shape[0], -1).cpu()

    goA = goA.cpu()
    goB = goB.cpu()
    trA = trA.cpu()
    trB = trB.cpu()
    betasA = betasA.cpu()
    betasB = betasB.cpu()

    # Forward pass uses global_orient + body_pose + transl.
    bodyA_rec = bm(pose_body=A_rec, root_orient=goA, trans=trA, betas=betasA)
    bodyB_rec = bm(pose_body=B_rec, root_orient=goB, trans=trB, betas=betasB)

    faces = bm.f.detach().cpu().numpy()

    Arc_v = bodyA_rec.v[0].detach().cpu().numpy()
    Brc_v = bodyB_rec.v[0].detach().cpu().numpy()

    # One OBJ with both people
    write_obj_combined(out_dir / f"{tag}_pair.obj", Arc_v, faces, Brc_v, faces)

def write_obj_combined(path, verts_a, faces_a, verts_b, faces_b):
    """
    Write one OBJ with 2 meshes:
      - vertices: [verts_a; verts_b]
      - faces_b indices must be offset by len(verts_a)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    nA = verts_a.shape[0]
    with path.open("w") as f:
        for v in verts_a:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for v in verts_b:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Group A
        f.write("g personA\n")
        for tri in faces_a:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

        # Group B (offset indices)
        f.write("g personB\n")
        for tri in faces_b:
            f.write(f"f {tri[0]+1+nA} {tri[1]+1+nA} {tri[2]+1+nA}\n")



# -------------------------
# OBJ export helpers
# -------------------------
def write_obj(path, verts, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        # OBJ is 1-indexed
        for tri in faces:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
