import os
import numpy as np
import cv2
import torch
import matplotlib

from evaluation.image_to_mesh.visualize_utils import draw_joints

matplotlib.use("TkAgg")
from matplotlib import pyplot as plt

from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.project_bev_image import (
    project_points_perspective,
    hi4d_world_to_bev_camera,
)
from evaluation.image_to_mesh.utils import (
    load_hi4d_camera,
    load_npz_as_dict,
    plot_3d_compare,
    to_np,
)
from evaluation.utils import load_vposer
from external.human_body_prior.body_model.body_model import BodyModel

def draw_points(img, pts2d, color, radius=1, alpha=1.0, stride=1):
    out = img.copy()
    pts2d = pts2d[::stride]
    overlay = out.copy()

    for x, y in pts2d:
        x_i, y_i = int(round(x)), int(round(y))
        if 0 <= x_i < out.shape[1] and 0 <= y_i < out.shape[0]:
            cv2.circle(overlay, (x_i, y_i), radius, color, -1)

    if alpha < 1.0:
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    else:
        out = overlay
    return out

def render_mesh_overlay(
    image,
    verts_3d,
    faces,
    trans_3d=None,
    color=(0, 255, 0),
    alpha=0.5,
    fov_deg=60.0,
    z_clip=1e-4,
    backface_cull=True,
    shading="normal",  # "none", "depth", "normal"
):
    H, W = image.shape[:2]

    if trans_3d is not None:
        verts_cam = verts_3d + trans_3d[None, :]
    else:
        verts_cam = verts_3d.copy()

    verts_2d = project_points_perspective(
        verts_3d,
        trans_3d if trans_3d is not None else np.zeros(3, dtype=np.float32),
        H,
        W,
        fov_deg=fov_deg,
    )

    valid_z = verts_cam[:, 2] > z_clip
    overlay = image.copy()
    tri_data = []

    light_dir = np.array([0.7, 0.3, 1.0])
    light_dir /= np.linalg.norm(light_dir)

    for f in faces:
        i, j, k = map(int, f)
        if i >= len(valid_z) or j >= len(valid_z) or k >= len(valid_z):
            continue
        if not (valid_z[i] and valid_z[j] and valid_z[k]):
            continue

        tri_3d = verts_cam[[i, j, k]]
        tri_2d = verts_2d[[i, j, k]]

        if np.any(~np.isfinite(tri_2d)):
            continue

        pts = np.round(tri_2d).astype(np.int32)

        if backface_cull:
            v1 = pts[1] - pts[0]
            v2 = pts[2] - pts[0]
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            if cross >= 0:
                continue

        # compute shading
        if shading == "normal":
            v1 = tri_3d[1] - tri_3d[0]
            v2 = tri_3d[2] - tri_3d[0]
            normal = np.cross(v1, v2)
            normal /= np.linalg.norm(normal) + 1e-8
            intensity = max(0.25, np.dot(normal, light_dir))
        elif shading == "depth":
            z_mean = tri_3d[:, 2].mean()
            intensity = max(0.25, 1.0 - z_mean * 0.003)
        else:
            intensity = 1.0

        shaded_color = tuple(int(c * intensity) for c in color)
        tri_data.append((tri_3d[:, 2].mean(), pts, shaded_color))

    tri_data.sort(key=lambda x: x[0], reverse=True)

    for _, pts, shaded_color in tri_data:
        cv2.fillConvexPoly(overlay, pts, shaded_color)

    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)
def compare_rendered_meshes(img, H, W, out_dir, faces):
    bev_fit = get_bev_verts_and_smplx_fit()
    gt_data = get_hi4d_gt_joints_and_verts_in_bev_camera(H, W)

    bev_verts_local = bev_fit["bev_verts_local"]
    bev_cam_trans = bev_fit["bev_cam_trans"]

    smplx_verts_local = bev_fit["smplx_verts_local"]
    smplx_trans = bev_fit["bev_smplx_trans"]

    hi4d_verts_bev = gt_data["hi4d_verts_bev"]

    # img_bev = render_mesh_overlay(
    #     image=img.copy(),
    #     verts_3d=bev_verts_local,
    #     faces=faces,
    #     trans_3d=bev_cam_trans,
    #     color=(0, 0, 255),
    #     alpha=0.45,
    #     fov_deg=60.0,
    # )
    # cv2.imwrite(os.path.join(out_dir, "mesh_overlay_bev_only.jpg"), img_bev)

    img_smplx = render_mesh_overlay(
        image=img.copy(),
        verts_3d=smplx_verts_local,
        faces=faces,
        trans_3d=smplx_trans,
        color=(255, 0, 0),
        alpha=0.45,
        fov_deg=60.0,
    )
    cv2.imwrite(os.path.join(out_dir, "mesh_overlay_smplx_only.jpg"), img_smplx)

    img_hi4d = render_mesh_overlay(
        image=img.copy(),
        verts_3d=hi4d_verts_bev,
        faces=faces,
        trans_3d=None,
        color=(0, 255, 0),
        alpha=0.45,
        fov_deg=60.0,
    )
    cv2.imwrite(os.path.join(out_dir, "mesh_overlay_hi4d_only.jpg"), img_hi4d)

    img_all = img.copy()
    img_all = render_mesh_overlay(
        image=img_all,
        verts_3d=bev_verts_local,
        faces=faces,
        trans_3d=bev_cam_trans,
        color=(0, 0, 255),
        alpha=0.28,
        fov_deg=60.0,
    )
    img_all = render_mesh_overlay(
        image=img_all,
        verts_3d=smplx_verts_local,
        faces=faces,
        trans_3d=smplx_trans,
        color=(255, 0, 0),
        alpha=0.28,
        fov_deg=60.0,
    )
    img_all = render_mesh_overlay(
        image=img_all,
        verts_3d=hi4d_verts_bev,
        faces=faces,
        trans_3d=None,
        color=(0, 255, 0),
        alpha=0.28,
        fov_deg=60.0,
    )
    cv2.imwrite(os.path.join(out_dir, "mesh_overlay_bev_smplx_hi4d.jpg"), img_all)

    print("Saved mesh overlays:")
    print("  mesh_overlay_bev_only.jpg")
    print("  mesh_overlay_smplx_only.jpg")
    print("  mesh_overlay_hi4d_only.jpg")
    print("  mesh_overlay_bev_smplx_hi4d.jpg")
def get_bev_verts_and_smplx_fit():
    bev_data = np.load(cfg.bev_camera_npz_path, allow_pickle=True)
    bev_results = bev_data["results"].item() if "results" in bev_data else dict(bev_data)

    smplx_bev = load_npz_as_dict(cfg.bev_npz_path, num_betas=cfg.num_betas)
    poseA = smplx_bev["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(
        pose_body=poseA,
        root_orient=smplx_bev["goA"],
        trans=smplx_bev["trA"],
        betas=smplx_bev["betasA"],
    )

    R_x180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float32)

    bev_joints_world_flipped = bodyA.Jtr.detach().cpu().numpy()[0, :22, :]
    bev_joints_world_smplx = (R_x180 @ bev_joints_world_flipped.T).T

    smplx_verts_world_flipped = bodyA.v.detach().cpu().numpy()[0]
    smplx_verts_world = (R_x180 @ smplx_verts_world_flipped.T).T

    trans_smplx_flipped = smplx_bev["trA"][0].cpu().numpy()
    trans_bev_smplx = trans_smplx_flipped @ R_x180.T

    bev_local = to_np(bev_results["joints"])[0, :22, :]
    bev_cam_trans = to_np(bev_results["cam_trans"])[0]
    bev_abs = bev_local + bev_cam_trans[None, :]

    bev_smplx_local = bev_joints_world_smplx - trans_bev_smplx[None, :]
    smplx_verts_local = smplx_verts_world - trans_bev_smplx[None, :]

    bev_verts_local = to_np(bev_results["verts"])[0]   # BEV verts are local body verts

    return {
        "bev_results": bev_results,
        "bev_local": bev_local,
        "bev_cam_trans": bev_cam_trans,
        "bev_abs": bev_abs,
        "bev_verts_local": bev_verts_local,
        "bev_smplx_local": bev_smplx_local,
        "bev_smplx_world": bev_joints_world_smplx,
        "bev_smplx_trans": trans_bev_smplx,
        "smplx_verts_local": smplx_verts_local,
        "smplx_verts_world": smplx_verts_world,
    }


def get_hi4d_gt_joints_and_verts_in_bev_camera(H, W):
    gt = load_npz_as_dict(cfg.gt_npz_path, num_betas=cfg.num_betas)
    poseA = gt["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(
        pose_body=poseA,
        root_orient=gt["goA"],
        trans=gt["trA"],
        betas=gt["betasA"],
    )

    hi4d_joints_world = bodyA.Jtr.detach().cpu().numpy()[0, :22, :]
    hi4d_verts_world = bodyA.v.detach().cpu().numpy()[0]

    K, R, t = load_hi4d_camera(cfg.camera_npz_path, cfg.cam_id)

    hi4d_joints_bev, hi4d_joints_real, hi4d_pts2d = hi4d_world_to_bev_camera(
        joints_world=hi4d_joints_world,
        K_real=K,
        R_real=R,
        t_real=t.flatten(),
        img_h=H,
        img_w=W,
        fov_deg=60.0,
        dist_coeffs=None,
    )

    hi4d_verts_bev, hi4d_verts_real, hi4d_verts_pts2d = hi4d_world_to_bev_camera(
        joints_world=hi4d_verts_world,
        K_real=K,
        R_real=R,
        t_real=t.flatten(),
        img_h=H,
        img_w=W,
        fov_deg=60.0,
        dist_coeffs=None,
    )

    return {
        "hi4d_world": hi4d_joints_world,
        "hi4d_bev": hi4d_joints_bev,
        "hi4d_real": hi4d_joints_real,
        "hi4d_pts2d": hi4d_pts2d,
        "hi4d_verts_world": hi4d_verts_world,
        "hi4d_verts_bev": hi4d_verts_bev,
        "hi4d_verts_real": hi4d_verts_real,
        "hi4d_verts_pts2d": hi4d_verts_pts2d,
    }

def compare_projected_vertices(img, H, W, out_dir, vert_stride=10):
    bev_fit = get_bev_verts_and_smplx_fit()
    gt_data = get_hi4d_gt_joints_and_verts_in_bev_camera(H, W)

    bev_verts_local = bev_fit["bev_verts_local"]
    bev_cam_trans = bev_fit["bev_cam_trans"]

    smplx_verts_local = bev_fit["smplx_verts_local"]
    smplx_trans = bev_fit["bev_smplx_trans"]

    hi4d_verts_bev = gt_data["hi4d_verts_bev"]
    hi4d_verts_local = hi4d_verts_bev - hi4d_verts_bev[[0]]
    hi4d_verts_pts2d = gt_data["hi4d_verts_pts2d"]

    bev_verts_proj = project_points_perspective(
        bev_verts_local, bev_cam_trans, H, W, fov_deg=60.0
    )
    smplx_verts_proj = project_points_perspective(
        smplx_verts_local, smplx_trans, H, W, fov_deg=60.0
    )

    img_bev_verts = draw_points(img.copy(), bev_verts_proj, (0, 0, 255), radius=1, alpha=0.9, stride=vert_stride)
    cv2.imwrite(os.path.join(out_dir, "verts_overlay_bev_only.jpg"), img_bev_verts)

    img_smplx_verts = draw_points(img.copy(), smplx_verts_proj, (255, 0, 0), radius=1, alpha=0.9, stride=vert_stride)
    cv2.imwrite(os.path.join(out_dir, "verts_overlay_smplx_only.jpg"), img_smplx_verts)

    img_hi4d_verts = draw_points(img.copy(), hi4d_verts_pts2d, (0, 255, 0), radius=1, alpha=0.9, stride=vert_stride)
    cv2.imwrite(os.path.join(out_dir, "verts_overlay_hi4d_only.jpg"), img_hi4d_verts)

    img_overlay = img.copy()
    img_overlay = draw_points(img_overlay, bev_verts_proj, (0, 0, 255), radius=1, alpha=0.55, stride=vert_stride)
    img_overlay = draw_points(img_overlay, smplx_verts_proj, (255, 0, 0), radius=1, alpha=0.55, stride=vert_stride)
    img_overlay = draw_points(img_overlay, hi4d_verts_pts2d, (0, 255, 0), radius=1, alpha=0.55, stride=vert_stride)
    cv2.imwrite(os.path.join(out_dir, "verts_overlay_bev_smplx_hi4d.jpg"), img_overlay)

    print("Saved vertex overlays:")
    print("  verts_overlay_bev_only.jpg")
    print("  verts_overlay_smplx_only.jpg")
    print("  verts_overlay_hi4d_only.jpg")
    print("  verts_overlay_bev_smplx_hi4d.jpg")

def print_joint_diffs(name, A, B):
    diff = np.linalg.norm(A - B, axis=1)
    print(f"\nPer-joint diff ({name}):")
    for j, d in enumerate(diff):
        print(f"joint {j:2d}: {d:.4f} m")
    print(f"Mean {name}: {diff.mean():.4f} m | Max: {diff.max():.4f} m")
    return diff


def ensure_outdir():
    out_dir = "output/understand_joints"
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def get_bev_and_smplx_fit():
    bev_data = np.load(cfg.bev_camera_npz_path, allow_pickle=True)
    bev_results = bev_data["results"].item() if "results" in bev_data else dict(bev_data)

    smplx_bev = load_npz_as_dict(cfg.bev_npz_path, num_betas=cfg.num_betas)
    poseA = smplx_bev["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(
        pose_body=poseA,
        root_orient=smplx_bev["goA"],
        trans=smplx_bev["trA"],
        betas=smplx_bev["betasA"],
    )

    R_x180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float32)

    bev_joints_world_flipped = bodyA.Jtr.detach().cpu().numpy()[0, :22, :]
    bev_joints_world_smplx = (R_x180 @ bev_joints_world_flipped.T).T

    trans_smplx_flipped = smplx_bev["trA"][0].cpu().numpy()
    trans_bev_smplx = trans_smplx_flipped @ R_x180.T

    bev_local = to_np(bev_results["joints"])[0, :22, :]
    bev_cam_trans = to_np(bev_results["cam_trans"])[0]
    bev_abs = bev_local + bev_cam_trans[None, :]

    bev_smplx_local = bev_joints_world_smplx - trans_bev_smplx[None, :]

    return {
        "bev_results": bev_results,
        "bev_local": bev_local,
        "bev_cam_trans": bev_cam_trans,
        "bev_abs": bev_abs,
        "bev_smplx_local": bev_smplx_local,
        "bev_smplx_world": bev_joints_world_smplx,
        "bev_smplx_trans": trans_bev_smplx,
    }


def get_hi4d_gt_in_bev_camera(H, W):
    gt = load_npz_as_dict(cfg.gt_npz_path, num_betas=cfg.num_betas)
    poseA = gt["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(
        pose_body=poseA,
        root_orient=gt["goA"],
        trans=gt["trA"],
        betas=gt["betasA"],
    )
    hi4d_joints_world = bodyA.Jtr.detach().cpu().numpy()[0, :22, :]

    K, R, t = load_hi4d_camera(cfg.camera_npz_path, cfg.cam_id)

    hi4d_joints_bev, hi4d_joints_real, hi4d_pts2d = hi4d_world_to_bev_camera(
        joints_world=hi4d_joints_world,
        K_real=K,
        R_real=R,
        t_real=t.flatten(),
        img_h=H,
        img_w=W,
        fov_deg=60.0,
        dist_coeffs=None,
    )

    return {
        "hi4d_world": hi4d_joints_world,
        "hi4d_bev": hi4d_joints_bev,
        "hi4d_real": hi4d_joints_real,
        "hi4d_pts2d": hi4d_pts2d,
    }


def compare_org_bev_vs_smplx_fit(img, H, W, out_dir):
    data = get_bev_and_smplx_fit()

    bev_local = data["bev_local"]
    bev_abs = data["bev_abs"]
    bev_cam_trans = data["bev_cam_trans"]

    bev_smplx_local = data["bev_smplx_local"]
    bev_smplx_world = data["bev_smplx_world"]
    bev_smplx_trans = data["bev_smplx_trans"]

    print_joint_diffs("BEV absolute vs SMPL-X fit world", bev_abs, bev_smplx_world)
    print_joint_diffs("BEV local vs SMPL-X fit local", bev_local, bev_smplx_local)

    fig1 = plot_3d_compare(bev_abs, bev_smplx_world, "Absolute joints: BEV vs SMPL-X")
    fig1.savefig(os.path.join(out_dir, "joints_abs_compare_bev_vs_smplx.png"), dpi=180)

    fig2 = plot_3d_compare(bev_local, bev_smplx_local, "Local joints: BEV vs SMPL-X")
    fig2.savefig(os.path.join(out_dir, "joints_local_compare_bev_vs_smplx.png"), dpi=180)

    bev_pts2d = project_points_perspective(bev_local, bev_cam_trans, H, W, fov_deg=60.0)
    smplx_pts2d = project_points_perspective(bev_smplx_local, bev_smplx_trans, H, W, fov_deg=60.0)

    img_overlay = img.copy()
    img_overlay = draw_joints(img_overlay, bev_pts2d, (0, 0, 255), radius=4, draw_idx=True)
    img_overlay = draw_joints(img_overlay, smplx_pts2d, (255, 0, 0), radius=3, draw_idx=False)
    cv2.imwrite(os.path.join(out_dir, "joints_overlay_bev_vs_smplx.jpg"), img_overlay)

    cv2.imwrite(
        os.path.join(out_dir, "joints_overlay_bev_only.jpg"),
        draw_joints(img.copy(), bev_pts2d, (0, 0, 255), radius=4, draw_idx=True),
    )
    cv2.imwrite(
        os.path.join(out_dir, "joints_overlay_smplx_only.jpg"),
        draw_joints(img.copy(), smplx_pts2d, (255, 0, 0), radius=4, draw_idx=True),
    )

    plt.close("all")


def compare_smplx_fit_vs_hi4d_gt(img, H, W, out_dir):
    bev_fit = get_bev_and_smplx_fit()
    gt_data = get_hi4d_gt_in_bev_camera(H, W)

    smplx_world = bev_fit["bev_smplx_world"]
    smplx_trans = bev_fit["bev_smplx_trans"]
    smplx_local = bev_fit["bev_smplx_local"]

    hi4d_bev = gt_data["hi4d_bev"]
    hi4d_pts2d = gt_data["hi4d_pts2d"]

    # Root-relative / local GT in the same pseudo-BEV frame
    hi4d_local = hi4d_bev - hi4d_bev[[0]]

    print_joint_diffs("SMPL-X fit world vs Hi4D GT pseudo-BEV", smplx_world, hi4d_bev)
    print_joint_diffs("SMPL-X fit local vs Hi4D GT root-relative", smplx_local, hi4d_local)

    fig1 = plot_3d_compare(
        smplx_world,
        hi4d_bev,
        "Absolute joints: SMPL-X fit vs Hi4D GT"
    )
    fig1.savefig(os.path.join(out_dir, "joints_abs_compare_smplx_vs_hi4d.png"), dpi=180)

    fig2 = plot_3d_compare(
        smplx_local,
        hi4d_local,
        "Local joints: SMPL-X fit vs Hi4D GT"
    )
    fig2.savefig(os.path.join(out_dir, "joints_local_compare_smplx_vs_hi4d.png"), dpi=180)

    smplx_pts2d = project_points_perspective(
        smplx_local,
        smplx_trans,
        H,
        W,
        fov_deg=60.0,
    )

    img_overlay = img.copy()
    img_overlay = draw_joints(img_overlay, smplx_pts2d, (255, 0, 0), radius=4, draw_idx=True)
    img_overlay = draw_joints(img_overlay, hi4d_pts2d, (0, 255, 0), radius=3, draw_idx=False)
    cv2.imwrite(os.path.join(out_dir, "joints_overlay_smplx_vs_hi4d.jpg"), img_overlay)

    cv2.imwrite(
        os.path.join(out_dir, "joints_overlay_hi4d_only.jpg"),
        draw_joints(img.copy(), hi4d_pts2d, (0, 255, 0), radius=4, draw_idx=True),
    )

    plt.close("all")


def compare_bev_vs_hi4d_camera_projection(img, H, W, out_dir):
    bev_data = np.load(cfg.bev_camera_npz_path, allow_pickle=True)
    bev_results = bev_data["results"].item() if "results" in bev_data else dict(bev_data)

    bev_joints = bev_results["joints"][:, :22, :]
    bev_cam_trans = bev_results["cam_trans"]

    gt_data = get_hi4d_gt_in_bev_camera(H, W)
    hi4d_joints_bev = gt_data["hi4d_bev"]
    hi4d_pts2d = gt_data["hi4d_pts2d"]

    bev_abs = to_np(bev_joints)[0] + to_np(bev_cam_trans)[0][None, :]
    print_joint_diffs("BEV absolute vs Hi4D GT pseudo-BEV", bev_abs, hi4d_joints_bev)

    img_vis = draw_joints(img.copy(), hi4d_pts2d, (0, 255, 0), radius=5, draw_idx=True)
    cv2.imwrite(os.path.join(out_dir, "projected_Hi4D_joints.jpg"), img_vis)

    bev_proj = project_points_perspective(to_np(bev_joints)[0], to_np(bev_cam_trans)[0], H, W, fov_deg=60.0)
    img_vis_bev = draw_joints(img.copy(), bev_proj, (0, 0, 255), radius=5, draw_idx=True)
    cv2.imwrite(os.path.join(out_dir, "projected_BEV_joints.jpg"), img_vis_bev)

    img_overlay = img.copy()
    img_overlay = draw_joints(img_overlay, bev_proj, (0, 0, 255), radius=4, draw_idx=True)
    img_overlay = draw_joints(img_overlay, hi4d_pts2d, (0, 255, 0), radius=3, draw_idx=False)
    cv2.imwrite(os.path.join(out_dir, "projected_BEV_vs_Hi4D_overlay.jpg"), img_overlay)


if __name__ == "__main__":
    cfg = BEVRefineConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vp = load_vposer(cfg.vposer_dir, device)
    bm = BodyModel(bm_fname=cfg.smplx_npz, num_betas=cfg.num_betas).to("cpu")

    faces = bm.f.detach().cpu().numpy() if hasattr(bm, "f") else bm.faces

    out_dir = ensure_outdir()

    img = cv2.imread(cfg.image_path)
    H, W = img.shape[:2]

    compare_org_bev_vs_smplx_fit(img, H, W, out_dir)
    compare_smplx_fit_vs_hi4d_gt(img, H, W, out_dir)
    compare_bev_vs_hi4d_camera_projection(img, H, W, out_dir)
    compare_rendered_meshes(img, H, W, out_dir, faces)

    print(f"\nSaved outputs to: {out_dir}")