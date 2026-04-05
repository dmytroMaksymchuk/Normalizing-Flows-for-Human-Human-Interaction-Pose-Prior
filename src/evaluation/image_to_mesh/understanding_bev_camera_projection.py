import numpy as np
import cv2
import torch
import matplotlib

from evaluation.image_to_mesh.visualize_utils import draw_joints

matplotlib.use("TkAgg")

from matplotlib import pyplot as plt

from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.project_bev_image import project_points_perspective, hi4d_world_to_bev_camera
from evaluation.image_to_mesh.utils import load_hi4d_camera, load_npz_as_dict, plot_3d_compare, to_np
from evaluation.utils import load_vposer
from external.human_body_prior.body_model.body_model import BodyModel


def compare_org_bev_vs_smplx_fit():
    bev_data = np.load(cfg.bev_camera_npz_path, allow_pickle=True)
    bev_results = bev_data["results"].item() if "results" in bev_data else dict(bev_data)

    smplx_bev = load_npz_as_dict(cfg.bev_npz_path, num_betas=cfg.num_betas)
    poseA = smplx_bev["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(pose_body=poseA, root_orient=smplx_bev["goA"], trans=smplx_bev["trA"], betas=smplx_bev["betasA"])

    R_x180 = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float32)

    BEV_joints_world_flipped = bodyA.Jtr.detach().cpu().numpy()[0, :22, :]
    bev_joints_world_smplx = (R_x180 @ BEV_joints_world_flipped.T).T

    trans_smplx_flipped = smplx_bev["trA"][0].cpu().numpy()
    trans_bev_smplx = trans_smplx_flipped @ R_x180.T

    bev_local = to_np(bev_results["joints"])[0, :22, :]  # BEV saved joints
    bev_cam_trans = to_np(bev_results["cam_trans"])[0]  # (3,)
    bev_abs = bev_local + bev_cam_trans[None, :]  # absolute / camera-space candidate

    # My SMPL-X reconstruction from BEV
    bev_smplx_local = bev_joints_world_smplx - trans_bev_smplx[None, :]  # local candidate

    abs_diff = np.linalg.norm(bev_abs - bev_joints_world_smplx, axis=1)
    local_diff = np.linalg.norm(bev_local - bev_smplx_local, axis=1)

    print("\nPer-joint absolute diff (BEV+cam_trans vs SMPLX world):")
    for j, d in enumerate(abs_diff):
        print(f"joint {j:2d}: {d:.4f} m")
    print("Mean absolute diff:", abs_diff.mean(), " Max:", abs_diff.max())

    print("\nPer-joint local diff (BEV local vs SMPLX local):")
    for j, d in enumerate(local_diff):
        print(f"joint {j:2d}: {d:.4f} m")
    print("Mean local diff:", local_diff.mean(), " Max:", local_diff.max())

    fig1 = plot_3d_compare(bev_abs, bev_joints_world_smplx, "Absolute joints: BEV vs SMPL-X")
    fig1.savefig("joints_abs_compare.png", dpi=180)

    fig2 = plot_3d_compare(bev_local, bev_smplx_local, "Local joints: BEV vs SMPL-X")
    fig2.savefig("joints_local_compare.png", dpi=180)

    img = cv2.imread(cfg.image_path)
    H, W = img.shape[:2]

    bev_pts2d = project_points_perspective(bev_local, bev_cam_trans, H, W, fov_deg=60.0)
    smplx_pts2d = project_points_perspective(bev_smplx_local, trans_bev_smplx, H, W, fov_deg=60.0)

    img_overlay = img.copy()
    img_overlay = draw_joints(img_overlay, bev_pts2d, (0, 0, 255), radius=4, draw_idx=True)  # red = BEV
    img_overlay = draw_joints(img_overlay, smplx_pts2d, (255, 0, 0), radius=3, draw_idx=False)  # blue = SMPL-X
    cv2.imwrite("output/understand_joints/joints_overlay_bev_vs_smplx.jpg", img_overlay)

    img_bev_only = draw_joints(img.copy(), bev_pts2d, (0, 0, 255), radius=4, draw_idx=True)
    img_smplx_only = draw_joints(img.copy(), smplx_pts2d, (255, 0, 0), radius=4, draw_idx=True)
    cv2.imwrite("output/understand_joints/joints_overlay_bev_only.jpg", img_bev_only)
    cv2.imwrite("output/understand_joints/joints_overlay_smplx_only.jpg", img_smplx_only)

    plt.close("all")
    print("Saved:")
    print("  joints_abs_compare.png")
    print("  joints_local_compare.png")
    print("  joints_centered_compare.png")
    print("  joints_overlay_bev_vs_smplx.jpg")
    print("  joints_overlay_bev_only.jpg")
    print("  joints_overlay_smplx_only.jpg")

def compare_bev_vs_hi4d_camera_projection():
    # BEV original joints
    bev_data = np.load(cfg.bev_camera_npz_path, allow_pickle=True)
    bev_results = bev_data["results"].item() if "results" in bev_data else dict(bev_data)
    bev_joints = bev_results["joints"][:, :22, :]  # (B, J, 3)

    # Hi4D SMPL-X ground truth joints
    gt = load_npz_as_dict(cfg.gt_npz_path, num_betas=cfg.num_betas)
    poseA = gt["poseA"].unsqueeze(0).reshape(1, -1).cpu()
    bodyA = bm(pose_body=poseA, root_orient=gt["goA"], trans=gt["trA"], betas=gt["betasA"])
    hi4d_joints_world = bodyA.Jtr.detach().cpu().numpy()[:, :22, :]

    # Hi4D Camera Parameters - Intrinsics and Extrinsics
    K, R, t = load_hi4d_camera(cfg.camera_npz_path, cfg.cam_id)

    img = cv2.imread(cfg.image_path)
    H, W = img.shape[:2]

    # Project Hi4D joints to image using the same BEV camera model
    hi4d_joints_bev, hi4d_joints_real, hi4d_pts2d = hi4d_world_to_bev_camera(
        joints_world=hi4d_joints_world[0],  # (J, 3)
        K_real=K,
        R_real=R,
        t_real=t.flatten(),
        img_h=H,
        img_w=W,
        fov_deg=60.0,
        dist_coeffs=None,
    )
    bev_cam_trans = bev_results["cam_trans"]

    # Draw on the image
    img_vis = img.copy()
    img_vis_bev = img.copy()

    for (x, y) in hi4d_pts2d:
        cv2.circle(img_vis, (int(round(x)), int(round(y))), 5, (0, 255, 0), -1)
    cv2.imwrite("output/understand_joints/projected_Hi4D_joints.jpg", img_vis)

    # Draw BEV joints projected to image
    bev_proj = project_points_perspective(bev_joints[0], bev_cam_trans[0], H, W, fov_deg=60.0)
    for (x, y) in bev_proj:
        cv2.circle(img_vis_bev, (int(round(x)), int(round(y))), 5, (0, 0, 255), -1)
    cv2.imwrite("output/understand_joints/projected_BEV_joints.jpg", img_vis_bev)

if __name__ == "__main__":
    cfg = BEVRefineConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vp = load_vposer(cfg.vposer_dir, device)
    bm = BodyModel(bm_fname=cfg.smplx_npz, num_betas=cfg.num_betas).to("cpu")

    compare_org_bev_vs_smplx_fit()
    compare_bev_vs_hi4d_camera_projection()


    # Load in BEV obj output that was converted to smplx and project to image









