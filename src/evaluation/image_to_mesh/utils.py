import csv
import os

import cv2
import matplotlib
matplotlib.use("TkAgg")
from matplotlib import pyplot as plt

def to_np(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def get_pair_vertices(bm, poseA, poseB, goA, goB, trA, trB, betasA, betasB):
    # flaten body poses for BodyModel: [B,63]
    poseA = poseA.reshape(poseA.shape[0], -1).cpu()
    poseB = poseB.reshape(poseB.shape[0], -1).cpu()
    with torch.no_grad():
        outA = bm(
            root_orient=goA,
            pose_body=poseA,
            trans=trA,
            betas=betasA,
        )
        outB = bm(
            root_orient=goB,
            pose_body=poseB,
            trans=trB,
            betas=betasB,
        )
    vA = outA.v.detach().cpu().numpy()[0]   # [V, 3]
    vB = outB.v.detach().cpu().numpy()[0]
    return vA, vB

def load_hi4d_camera(camera_npz_path, cam_id):
    cam_data = np.load(camera_npz_path)
    idx = np.where(cam_data['ids'] == int(cam_id))[0][0]

    K = cam_data['intrinsics'][idx]         # [3, 3]
    extr = cam_data['extrinsics'][idx]      # [3, 4]
    R = extr[:, :3]                         # [3, 3]
    t = extr[:, 3:]                         # [3, 1]
    print(f"t of the camera {cam_id}:", t.flatten())
    return K, R, t

def project_points(points_3d, K, R, t):
    pts_cam = (R @ points_3d.T) + t         # [3, N]
    z = pts_cam[2:3, :]
    valid = z[0] > 1e-6

    pts_2d_h = K @ pts_cam                  # [3, N]
    pts_2d = (pts_2d_h[:2, :] / pts_2d_h[2:3, :]).T  # [N, 2]
    print(f"Pts2d, ", pts_2d.min(0), pts_2d.max(0))

    print(f"z depth after projection", pts_cam[2].mean())
    return pts_2d, valid

def project_points_no_extrinsics(points_3d, K):
    """
    points_3d: [N, 3] already in camera coordinates
    K: [3, 3]
    """
    pts_cam = points_3d.T  # [3, N]
    z = pts_cam[2:3, :]
    valid = z[0] > 1e-6

    pts_2d_h = K @ pts_cam
    pts_2d = (pts_2d_h[:2, :] / pts_2d_h[2:3, :]).T
    return pts_2d, valid


def draw_points(img, pts, valid, color, radius=1, alpha=0.7):
    overlay = img.copy()
    h, w = img.shape[:2]
    for (x, y), ok in zip(pts, valid):
        if not ok:
            continue
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            cv2.circle(overlay, (xi, yi), radius, color, -1)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

def draw_mesh_wireframe(img, pts, valid, faces, color, alpha=0.8):
    overlay = img.copy()
    h, w = img.shape[:2]

    for f in faces:
        ids = f.astype(int)
        if not (valid[ids[0]] and valid[ids[1]] and valid[ids[2]]):
            continue

        tri = pts[ids].copy()
        if np.any(np.isnan(tri)) or np.any(np.isinf(tri)):
            continue

        tri_int = np.round(tri).astype(np.int32)
        if np.all((tri_int[:, 0] >= 0) & (tri_int[:, 0] < w) &
                  (tri_int[:, 1] >= 0) & (tri_int[:, 1] < h)):
            cv2.polylines(overlay, [tri_int], isClosed=True, color=color, thickness=1)

    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

def load_npz_as_dict(npz_path: str, num_betas: int = 16) -> dict:
    """Load a Hi4D-style npz into a plain sample dict, identical layout to the dataloader."""
    data = np.load(npz_path)

    body_pose = torch.tensor(data["body_pose"], dtype=torch.float32)
    global_orient = torch.tensor(data["global_orient"], dtype=torch.float32)
    transl = torch.tensor(data["transl"], dtype=torch.float32)
    betas = torch.tensor(data["betas"], dtype=torch.float32)

    if betas.shape[1] != num_betas:
        raise ValueError(f"Expected betas with {num_betas} coefficients, but got {betas.shape[1]} from {npz_path}")

    return {
        "poseA":   body_pose[0],                    # [21, 3]
        "poseB":   body_pose[1],                    # [21, 3]
        "goA":     global_orient[0],                # [1, 3]
        "goB":     global_orient[1],                # [1, 3]
        "trA":     transl[0].unsqueeze(0),          # [1, 3]
        "trB":     transl[1].unsqueeze(0),          # [1, 3]
        "betasA":  betas[0].unsqueeze(0),           # [1, num_betas]
        "betasB":  betas[1].unsqueeze(0),           # [1, num_betas]
        "frame_id": os.path.splitext(os.path.basename(npz_path))[0],
    }


# ── Metrics CSV ───────────────────────────────────────────────────────────────

def _metric_higher_is_better(metric_name: str) -> bool:
    return metric_name.startswith("pcc_")


def _metric_gain(metric_name: str, bev_value: float, refined_value: float) -> float:
    # Positive gain always means refinement improved.
    if _metric_higher_is_better(metric_name):
        return refined_value - bev_value
    return bev_value - refined_value

def save_metrics_csv(csv_path, frame_id, lambda_data, lambda_prior, bev_metrics, refined_metrics):
    fieldnames = ["frame_id", "lambda_data", "lambda_prior", "metric", "bev", "refined", "gain", "status"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for k in bev_metrics.keys():
            bev_v = float(bev_metrics[k])
            ref_v = float(refined_metrics[k])
            gain = _metric_gain(k, bev_v, ref_v)
            writer.writerow({
                "frame_id":     frame_id,
                "lambda_data":  lambda_data,
                "lambda_prior": lambda_prior,
                "metric":       k,
                "bev":          round(bev_v, 4),
                "refined":      round(ref_v, 4),
                "gain":         round(gain, 4),
                "status":       "better" if gain > 0 else "worse" if gain < 0 else "same",
            })

def render_bev_vs_refined_overlay(
    bm, bev, bev_batch,
    refinedA, refinedB,
    go_A_ref, go_B_ref, tr_A_ref, tr_B_ref,
    image_path, camera_npz_path, cam_id,
    out_path,
):
    img = cv2.imread(image_path)

    bev_vA, bev_vB = get_pair_vertices(
        bm,
        bev_batch["poseA"].cpu(), bev_batch["poseB"].cpu(),
        bev["goA"], bev["goB"], bev["trA"], bev["trB"],
        bev["betasA"], bev["betasB"],
    )
    ref_vA, ref_vB = get_pair_vertices(
        bm,
        refinedA.cpu(), refinedB.cpu(),
        go_A_ref, go_B_ref, tr_A_ref, tr_B_ref,
        bev["betasA"], bev["betasB"],
    )

    K, R, t = load_hi4d_camera(camera_npz_path, cam_id)

    bev2d_A, bev_valid_A = project_points(bev_vA, K, R, t)
    bev2d_B, bev_valid_B = project_points(bev_vB, K, R, t)
    ref2d_A, ref_valid_A = project_points(ref_vA, K, R, t)
    ref2d_B, ref_valid_B = project_points(ref_vB, K, R, t)

    faces = bm.f.detach().cpu().numpy()
    vis = img.copy()
    vis = draw_mesh_wireframe(vis, bev2d_A, bev_valid_A, faces, color=(255,   0,   0))
    vis = draw_mesh_wireframe(vis, bev2d_B, bev_valid_B, faces, color=(255, 255,   0))
    vis = draw_mesh_wireframe(vis, ref2d_A, ref_valid_A, faces, color=(  0,   0, 255))
    vis = draw_mesh_wireframe(vis, ref2d_B, ref_valid_B, faces, color=(  0, 255,   0))
    cv2.imwrite(out_path, vis)


import torch
import numpy as np

BEV_FOCAL_LENGTH = 5000.0  # BEV default (args().focal_length)
INPUT_SIZE = 512

def perspective_projection_bev(points, translation, focal_length=BEV_FOCAL_LENGTH, normalize=True):
    """Minimal replication of BEV's perspective_projection."""
    B = points.shape[0]
    K = torch.zeros(B, 3, 3)
    K[:, 0, 0] = focal_length
    K[:, 1, 1] = focal_length
    K[:, 2, 2] = 1.0

    points = points + translation.unsqueeze(1)
    projected = points / (points[:, :, -1:] + 1e-4)
    projected = torch.matmul(projected, K)[:, :, :2]

    if normalize:
        projected = projected / float(INPUT_SIZE) * 2.0
    return projected


def project_refined_vertices(vertices_refined, cam_trans_bev, pj2d_org_bev, img):
    """
    vertices_refined: (2, 6890, 3) — from your body model forward pass, root-relative
    cam_trans_bev:    (2, 3)       — from bev['cam_trans'], already in BEV camera space
    pj2d_org_bev:     (2, 71, 2)  — from bev['pj2d_org'], used to back-solve offsets
    img:              HxWx3 numpy array (original image)
    """
    cam_trans = torch.from_numpy(cam_trans_bev).float()
    verts = torch.from_numpy(vertices_refined).float()

    # Project in BEV camera space to normalized [-1,1] coords
    verts_norm = perspective_projection_bev(verts, cam_trans, normalize=True)  # (2, 6890, 2)

    # Back-solve the un-crop offset from pj2d vs pj2d_org
    # (or use offsets if you saved them; here we derive scale from image size)
    H, W = img.shape[:2]
    scale = max(H, W) / 2.0
    cx = W / 2.0
    cy = H / 2.0

    # Convert [-1,1] → pixel coords (approximate, valid if BEV cropped to square)
    verts_px = verts_norm.numpy().copy()
    verts_px[..., 0] = verts_norm[..., 0].numpy() * scale + cx
    verts_px[..., 1] = verts_norm[..., 1].numpy() * scale + cy

    return verts_px  # (2, 6890, 2) pixel coordinates

def render_overlay(img, verts_px_2d, verts_3d, faces, alpha=0.6):
    overlay = img.copy()
    for person_verts_2d in verts_px_2d:  # iterate over 2 people
        # Use cv2 to draw filled triangles for each face
        for face in faces:
            pts = person_verts_2d[face].astype(np.int32)
            cv2.fillConvexPoly(overlay, pts, color=(0, 120, 255))
    return cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

def plot_3d_compare(A, B, title, labels=("BEV", "SMPLX")):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(A[:, 0], A[:, 1], A[:, 2], c="red", s=35, label=labels[0])
    ax.scatter(B[:, 0], B[:, 1], B[:, 2], c="blue", s=35, label=labels[1])

    for j in range(min(len(A), len(B))):
        ax.plot(
            [A[j, 0], B[j, 0]],
            [A[j, 1], B[j, 1]],
            [A[j, 2], B[j, 2]],
            c="gray", alpha=0.5, linewidth=1
        )
        ax.text(A[j, 0], A[j, 1], A[j, 2], str(j), color="darkred", fontsize=8)
        ax.text(B[j, 0], B[j, 1], B[j, 2], str(j), color="darkblue", fontsize=8)

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()

    all_pts = np.vstack([A, B])
    center = all_pts.mean(axis=0)
    scale = np.max(np.ptp(all_pts, axis=0)) / 2.0
    scale = max(scale, 1e-6)

    ax.set_xlim(center[0] - scale, center[0] + scale)
    ax.set_ylim(center[1] - scale, center[1] + scale)
    ax.set_zlim(center[2] - scale, center[2] + scale)

    plt.tight_layout()
    return fig



# NEW:

def extract_joints_from_source(source_type, source_path=None, body_model=None, **kwargs):
    """
    API: Get 22 joints from BEV output or SMPLX fit.

    source_type: "bev" | "smplx_bev" | "smplx_gt"
    source_path: npz path for bev/smplx
    body_model: BodyModel instance
    """
    import torch
    from evaluation.image_to_mesh.utils import load_npz_as_dict, to_np

    if source_type == "bev":
        data = np.load(source_path, allow_pickle=True)
        results = data["results"].item() if "results" in data else dict(data)
        joints_local = to_np(results["joints"])[0, :22, :]
        cam_trans = to_np(results["cam_trans"])[0]
        joints_abs = joints_local + cam_trans[None, :]
        return {"joints_local": joints_local, "joints_abs": joints_abs, "cam_trans": cam_trans}

    elif source_type in ["smplx_bev", "smplx_gt"]:
        smplx_data = load_npz_as_dict(source_path, num_betas=kwargs.get("num_betas", 10))
        poseA = smplx_data["poseA"].unsqueeze(0).reshape(1, -1).cpu()
        body = body_model(
            pose_body=poseA,
            root_orient=smplx_data["goA"],
            trans=smplx_data["trA"],
            betas=smplx_data["betasA"],
        )

        R_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)

        joints_world = body.Jtr.detach().cpu().numpy()[0, :22, :]
        verts_world = body.v.detach().cpu().numpy()[0]

        # BEV coordinate flip
        joints_world_flipped = (R_x180 @ joints_world.T).T
        verts_world_flipped = (R_x180 @ verts_world.T).T

        trans_flipped = smplx_data["trA"][0].cpu().numpy()
        trans_bev = trans_flipped @ R_x180.T

        joints_local = joints_world_flipped - trans_bev[None, :]
        verts_local = verts_world_flipped - trans_bev[None, :]

        return {
            "joints_world": joints_world_flipped,
            "joints_local": joints_local,
            "trans": trans_bev,
            "verts_local": verts_local,
        }

    else:
        raise ValueError(f"Unknown source_type: {source_type}")


def wrap_axis_angle(pose: torch.Tensor) -> torch.Tensor:
    """
    Wrap axis-angle vectors so their norm stays in [0, π].
    pose: (..., 3) or (..., 63)
    """
    orig_shape = pose.shape
    pose = pose.reshape(-1, 3)

    angle = pose.norm(dim=-1, keepdim=True)
    axis = pose / angle.clamp(min=1e-8)

    angle_wrapped = (angle + torch.pi) % (2 * torch.pi) - torch.pi

    # Flip axis for negative angles
    flip = (angle_wrapped < 0).float()
    angle_wrapped = angle_wrapped.abs()
    axis = axis * (1 - 2 * flip)

    return (axis * angle_wrapped).reshape(orig_shape)