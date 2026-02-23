import os
import glob
import numpy as np
import torch
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib import animation

import smplx

# ----------------- user settings -----------------
npz_folder = r"D:/Hi4D"
npz_pattern = "pair28/basketball28/smplx_npz/*.npz"
fps = 30

smplx_model_folder = r"C:\TuDelft\Thesis\dmytro-2025\smplx_repo\models"
gender = "neutral"
device = "cuda" if torch.cuda.is_available() else "cpu"
# -------------------------------------------------


def load_smplx_model():
    body_model = smplx.create(
        model_path=smplx_model_folder,
        model_type="smplx",
        gender=gender,
        num_betas=16,
        use_pca=False,
        batch_size=1,
    ).to(device)
    body_model.eval()
    return body_model


def load_pose_params(file_path):
    """
    Each file: one pose for 2 humans.
    Assumes:
      body_pose: (2, 21, 3)
      global_orient: (2, 1, 3) or (2, 3)
      transl: (2, 3)
      betas: (2, 16) or (16,)
    """
    data = np.load(file_path, allow_pickle=True)

    body_pose = data["body_pose"]           # (2, 21, 3)
    global_orient = data["global_orient"]  # (2, 1, 3)
    transl = data["transl"]                # (2, 3)
    betas = data["betas"]                  # (2, 16) or (16,)

    # Ensure batch dimension = 2
    assert body_pose.shape[0] == 2, f"Expected 2 people, got {body_pose.shape[0]}"

    # Make global_orient shape (2, 3)
    if global_orient.ndim == 3 and global_orient.shape[1] == 1 and global_orient.shape[2] == 3:
        global_orient = global_orient[:, 0, :]   # (2, 3)
    elif global_orient.ndim == 2 and global_orient.shape[1] == 3:
        pass  # already (2, 3)
    else:
        raise ValueError(f"Unexpected global_orient shape: {global_orient.shape}")

    # Ensure betas shape (2, 16)
    if betas.ndim == 1:
        # one shape for both; duplicate
        betas = np.stack([betas, betas], axis=0)
    elif betas.ndim == 2 and betas.shape[0] == 2:
        pass
    else:
        raise ValueError(f"Unexpected betas shape: {betas.shape}")

    return body_pose, global_orient, transl, betas


def smplx_to_joints_frame(body_model, body_pose, global_orient, transl, betas):
    """
    body_pose: (2, 21, 3)
    global_orient: (2, 3)
    transl: (2, 3)
    betas: (2, 16)
    """
    B = 2

    # body: (B, 21*3)
    bp = body_pose.reshape(B, -1)       # (2, 63)
    go = global_orient.reshape(B, 3)    # (2, 3)
    tr = transl.reshape(B, 3)           # (2, 3)
    bt = betas.reshape(B, 16)           # (2, 16)

    # face & hands (all batch = 2)
    jaw_pose = torch.zeros(B, 3, device=device)
    leye_pose = torch.zeros(B, 3, device=device)
    reye_pose = torch.zeros(B, 3, device=device)
    left_hand_pose = torch.zeros(B, 15, 3, device=device)
    right_hand_pose = torch.zeros(B, 15, 3, device=device)

    # expression: (2, 10)  <-- key change
    expr = torch.zeros(B, body_model.num_expression_coeffs, device=device)
    # If your model does not have num_expression_coeffs attribute, set 10 directly:
    # expr = torch.zeros(B, 10, device=device)

    bp_t = torch.from_numpy(bp).float().to(device)
    go_t = torch.from_numpy(go).float().to(device)
    tr_t = torch.from_numpy(tr).float().to(device)
    bt_t = torch.from_numpy(bt).float().to(device)

    with torch.no_grad():
        output = body_model(
            betas=bt_t,
            body_pose=bp_t,
            global_orient=go_t,
            transl=tr_t,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            expression=expr,          # ensure batch 2 here
            pose2rot=True,
            return_verts=False,
        )

    joints = output.joints.detach().cpu().numpy()  # (2, J, 3)
    return joints



def build_joints_sequence(body_model, files):
    """
    For a list of npz files, build joints array of shape (T, 2, J, 3)
    where T = number of files.
    """
    all_joints = []
    for f in files:
        body_pose, global_orient, transl, betas = load_pose_params(f)
        joints = smplx_to_joints_frame(body_model, body_pose, global_orient, transl, betas)
        all_joints.append(joints)
    joints_seq = np.stack(all_joints, axis=0)  # (T, 2, J, 3)
    return joints_seq


def get_global_bounds(joints_seq):
    # joints_seq: (T, 2, J, 3)
    all_points = joints_seq.reshape(-1, 3)
    xyz_min = all_points.min(axis=0)
    xyz_max = all_points.max(axis=0)
    return xyz_min, xyz_max


def animate_sequence(files, body_model):
    print(f"Animating {len(files)} frames from folder")
    joints_seq = build_joints_sequence(body_model, files)  # (T, 2, J, 3)
    T, _, J, _ = joints_seq.shape

    xyz_min, xyz_max = get_global_bounds(joints_seq)
    center = (xyz_min + xyz_max) / 2.0
    radius = (xyz_max - xyz_min).max() / 2.0
    lim_min = center - radius
    lim_max = center + radius

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(lim_min[0], lim_max[0])
    ax.set_ylim(lim_min[1], lim_max[1])
    ax.set_zlim(lim_min[2], lim_max[2])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(os.path.dirname(files[0]))

    # initial scatter
    p1 = joints_seq[0, 0]  # (J, 3)
    p2 = joints_seq[0, 1]
    scat1 = ax.scatter(p1[:, 0], p1[:, 1], p1[:, 2], c="b", s=10, label="Person 1")
    scat2 = ax.scatter(p2[:, 0], p2[:, 1], p2[:, 2], c="r", s=10, label="Person 2")
    ax.legend()

    def update(frame):
        p1 = joints_seq[frame, 0]
        p2 = joints_seq[frame, 1]
        scat1._offsets3d = (p1[:, 0], p1[:, 1], p1[:, 2])
        scat2._offsets3d = (p2[:, 0], p2[:, 1], p2[:, 2])
        ax.set_title(f"{os.path.dirname(files[0])} | frame {frame}/{T-1}")
        return scat1, scat2

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=T,
        interval=1000 // fps,
        blit=False,
        repeat=True,
    )

    plt.show()


if __name__ == "__main__":
    body_model = load_smplx_model()
    files = sorted(glob.glob(os.path.join(npz_folder, npz_pattern)))
    if not files:
        raise FileNotFoundError(f"No npz files found in {npz_folder} with pattern {npz_pattern}")

    # Use all files as frames
    animate_sequence(files, body_model)
