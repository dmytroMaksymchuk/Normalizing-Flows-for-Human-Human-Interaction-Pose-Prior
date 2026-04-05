import numpy as np
import cv2


def hi4d_world_to_bev_camera(
    joints_world,          # (J, 3)
    K_real,                # (3, 3)
    R_real,              # (3, 3)
    t_real,              # (3,)
    img_h,
    img_w,
    fov_deg=60.0,
    dist_coeffs=None,
):

    # 1) world -> real camera space
    joints_real = (R_real @ joints_world.T).T + t_real[None, :]   # (J,3)

    # 2) real camera space -> image pixels
    if dist_coeffs is not None:
        rvec, _ = cv2.Rodrigues(R_real)
        tvec = t_real.reshape(3, 1)
        pts2d, _ = cv2.projectPoints(
            joints_world.astype(np.float32),
            rvec.astype(np.float32),
            tvec.astype(np.float32),
            K_real.astype(np.float32),
            dist_coeffs.astype(np.float32),
        )
        pts2d = pts2d[:, 0, :]  # (J,2)
    else:
        X = joints_real[:, 0]
        Y = joints_real[:, 1]
        Z = joints_real[:, 2]
        u = K_real[0, 0] * (X / Z) + K_real[0, 2]
        v = K_real[1, 1] * (Y / Z) + K_real[1, 2]
        pts2d = np.stack([u, v], axis=-1)

    # 3) define BEV camera intrinsics
    f_bev = max(img_w, img_h) / (2.0 * np.tan(np.deg2rad(fov_deg / 2.0)))
    fx_b = fy_b = f_bev
    cx_b = img_w / 2.0
    cy_b = img_h / 2.0

    # 4) image pixels + preserved depth -> BEV camera coordinates
    Zb = joints_real[:, 2]
    Xb = (pts2d[:, 0] - cx_b) * Zb / fx_b
    Yb = (pts2d[:, 1] - cy_b) * Zb / fy_b
    joints_bev = np.stack([Xb, Yb, Zb], axis=-1)

    return joints_bev, joints_real, pts2d
def project_points_perspective(points_3d, trans_3d, H, W, fov_deg=60.0):
    """
    points_3d: (N, 3) in model/body coordinates
    trans_3d:  (3,) translation in camera space, expected as (x, y, d)
    returns:   (N, 2) pixel coords on original image
    """
    pts = points_3d + trans_3d[None, :]  # move into camera coordinates

    f = max(H, W) / (2.0 * np.tan(np.deg2rad(fov_deg / 2.0)))
    cx, cy = W / 2.0, H / 2.0

    X = pts[:, 0]
    Y = pts[:, 1]
    Z = pts[:, 2]

    eps = 1e-9
    u = f * (X / (Z + eps)) + cx
    v = f * (Y / (Z + eps)) + cy
    return np.stack([u, v], axis=-1)


def project_joints_check(
        bev_npz_path,
        image_path,
        out_path="overlay_compare.jpg",
        fov_deg=60.0,
):
    npz = np.load(bev_npz_path, allow_pickle=True)
    data = npz["results"].item() if "results" in npz else dict(npz)

    joints = data["joints"]  # (B, J, 3)
    pj2d_org = data["pj2d_org"]  # (B, J, 2)
    cam = data["cam"]  # likely normalized camera params
    cam_trans = data["cam_trans"]  # likely 3D translation (x, y, d)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    H, W = img.shape[:2]

    print("joints shape:", joints.shape)
    print("pj2d_org shape:", pj2d_org.shape)
    print("cam shape:", cam.shape, "sample:", cam[0])
    print("cam_trans shape:", cam_trans.shape, "sample:", cam_trans[0])

    overlay = img.copy()

    all_errors = []

    for b in range(joints.shape[0]):
        j3d = joints[b].astype(np.float32)
        t3d = cam_trans[b].astype(np.float32)

        proj = project_points_perspective(j3d, t3d, H, W, fov_deg=fov_deg)
        gt2d = pj2d_org[b].astype(np.float32)

        err = np.linalg.norm(proj - gt2d, axis=1)
        all_errors.append(err)

        for p in proj:
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(overlay, (x, y), 3, (0, 255, 0), -1)  # green = reprojection

        for p in gt2d:
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(overlay, (x, y), 2, (0, 0, 255), -1)  # red = stored pj2d_org

    all_errors = np.concatenate(all_errors, axis=0)
    print("Mean pixel error:", float(all_errors.mean()))
    print("Median pixel error:", float(np.median(all_errors)))

    cv2.imwrite(out_path, overlay)
    return overlay, all_errors



def project_verts(
    bev_npz_path,
    image_path,
    out_path="overlay_compare.jpg",
    fov_deg=60.0,
):
    npz = np.load(bev_npz_path, allow_pickle=True)
    data = npz["results"].item() if "results" in npz else dict(npz)

    joints = data["joints"]  # (B, J, 3)
    pj2d_org = data["pj2d_org"]  # (B, J, 2)
    cam = data["cam"]  # likely normalized camera params
    cam_trans = data["cam_trans"]  # likely 3D translation (x, y, d)
    verts = data["verts"]  # (B, V, 3)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    H, W = img.shape[:2]

    print("verts shape:", verts.shape)

    overlay = img.copy()

    for b in range(joints.shape[0]):
        verts_b = verts[b].astype(np.float32)  # (V, 3)
        t3d = cam_trans[b].astype(np.float32)

        proj = project_points_perspective(verts_b, t3d, H, W, fov_deg=fov_deg)

        for p in proj:
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(overlay, (x, y), 3, (0, 255, 0), -1)  # green = reprojection


    cv2.imwrite(out_path, overlay)
    return overlay

if __name__ == "__main__":
    bev_npz_path = r"D:/Hi4D/pair00/hug00/bev_test/bev_out/000129__2_0.08.npz"
    image_path   = r"D:/Hi4D/pair00/hug00/bev_test/images/000129.jpg"

    # joint_overlay, errors = project_joints_check(bev_npz_path, image_path, out_path="overlay_compare.jpg")
    verts_overlay = project_verts(bev_npz_path, image_path, out_path="output/understand_joints/overlay_verts.jpg")