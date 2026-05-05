import os
import numpy as np
import torch

from evaluation.utils import load_vposer
from .external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel
from src.utils.utils import export_single_pair_obj


def load_npz(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def to_tensor(arr, device: str) -> torch.Tensor:
    t = torch.tensor(np.array(arr), dtype=torch.float32)
    if t.ndim == 1:
        t = t.unsqueeze(0)  # (63,) → (1, 63)
    return t.to(device)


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


def vposer_encode_decode(vposer: VPoser, pose: torch.Tensor) -> dict:
    """Full encode → decode round-trip. pose: (B, 63)"""
    with torch.no_grad():
        q_z      = vposer.encode(pose)
        z_mean   = q_z.mean
        z_std    = q_z.scale
        z_sample = q_z.rsample()
        decoded  = vposer.decode(z_mean)
        decoded_aa     = decoded["pose_body"]         # (B, 63)
        decoded_rotmat = decoded["pose_body_matrot"]  # (B, 21, 9) or (B, 21, 3, 3)
    return {
        "z_mean":        z_mean,
        "z_std":         z_std,
        "z_sample":      z_sample,
        "decoded_aa":    decoded_aa,
        "decoded_rotmat": decoded_rotmat,
    }


def main():
    # ── Config ────────────────────────────────────────────────────────────────
    #npz_file   = r"E:\TUDelft\Thesis\Hi4D\pair09\hug09\BEV_test\64\smplx_npz\000021__2_0.08.npz"
    npz_file = r"E:\TUDelft\Thesis\Hi4D\pair09\hug09\smplx_npz\000021.npz"
    vp_path    = r"../../../external/vposer/V02_05"
    smplx_npz  = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    output_dir = "./output/testingVPoser"
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device      : {device}")
    print(f"[INFO] Input NPZ   : {npz_file}")
    print(f"[INFO] VPoser ckpt : {vp_path}")

    # ── Load VPoser ───────────────────────────────────────────────────────────
    vposer = load_vposer(vp_path, device)
    print("[INFO] VPoser loaded.")

    # ── Load body model (CPU is fine for export) ──────────────────────────────
    bm = BodyModel(bm_fname=smplx_npz, num_betas=16, num_expressions=None).to("cpu")
    print("[INFO] BodyModel loaded.")

    # ── Load NPZ ──────────────────────────────────────────────────────────────
    npz = load_npz(npz_file)
    print(f"[INFO] NPZ keys    : {list(npz.keys())}")
    frame_id = os.path.splitext(os.path.basename(npz_file))[0]
    body_pose = npz["body_pose"]
    raw_A = body_pose[0].reshape(63)
    raw_B = body_pose[1].reshape(63)

    pose_A = to_tensor(raw_A, device)
    pose_B = to_tensor(raw_B, device)

    pose_A = wrap_axis_angle(pose_A)
    pose_B = wrap_axis_angle(pose_B)

    def _get_person(key, idx, fallback_shape=(3,)):
        arr = npz.get(key)
        if arr is None:
            return to_tensor(np.zeros(fallback_shape), "cpu")
        arr = np.array(arr)
        if arr.shape[0] == 2:  # (2, 3) → pick person
            arr = arr[idx]
        return to_tensor(arr, "cpu")

    goA = _get_person("global_orient", 0)  # (1, 3)
    goB = _get_person("global_orient", 1)
    trA = _get_person("transl", 0)  # (1, 3)
    trB = _get_person("transl", 1)
    betasA = _get_person("betas", 0, fallback_shape=(16,))
    betasB = _get_person("betas", 1, fallback_shape=(16,))

    save_dict   = {}
    decoded_poses = {}

    for label, pose_t, raw in [("A", pose_A, raw_A), ("B", pose_B, raw_B)]:
        results = vposer_encode_decode(vposer, pose_t)
        decoded_np = results["decoded_aa"].cpu().numpy()
        diff = np.abs(raw.reshape(1, 63) - decoded_np.reshape(1, 63))

        print(f"\n[Person {label}]  z_mean shape  : {results['z_mean'].shape}")
        print(f"[Person {label}]  decoded shape : {decoded_np.shape}")
        print(f"[Person {label}]  Recon MAE     : {diff.mean():.6f}")
        print(f"[Person {label}]  Recon Max err : {diff.max():.6f}")

        decoded_poses[label] = results["decoded_aa"].cpu()  # (1, 63) CPU tensor

        save_dict[f"original_pose{label}"] = raw.reshape(1, 63)
        save_dict[f"z_mean_{label}"] = results["z_mean"].cpu().numpy()
        save_dict[f"z_std_{label}"] = results["z_std"].cpu().numpy()
        save_dict[f"z_sample_{label}"] = results["z_sample"].cpu().numpy()
        save_dict[f"decoded_pose{label}"] = decoded_np
        save_dict[f"decoded_rotmat_{label}"] = results["decoded_rotmat"].cpu().numpy()

        # ── Save NPZ ──────────────────────────────────────────────────────────────
    out_npz = os.path.join(output_dir, "debug_vposer_out.npz")
    np.savez(out_npz, **save_dict)
    print(f"\n[INFO] NPZ saved → {out_npz}")

    # ── Export OBJ: original vs VPoser round-trip ─────────────────────────────
    export_single_pair_obj(
        bm=bm, out_dir=output_dir, tag=f"{frame_id}_ORIGINAL",
        poseA=to_tensor(raw_A, "cpu"), poseB=to_tensor(raw_B, "cpu"),
        goA=goA, goB=goB, trA=trA, trB=trB,
        betasA=betasA, betasB=betasB,
    )
    print(f"[INFO] Saved ORIGINAL        → {output_dir}/{frame_id}_ORIGINAL")

    export_single_pair_obj(
        bm=bm, out_dir=output_dir, tag=f"{frame_id}_VPoser_RoundTrip",
        poseA=decoded_poses["A"], poseB=decoded_poses["B"],
        goA=goA, goB=goB, trA=trA, trB=trB,
        betasA=betasA, betasB=betasB,
    )
    print(f"[INFO] Saved VPoser RoundTrip → {output_dir}/{frame_id}_VPoser_RoundTrip")


if __name__ == "__main__":
    main()