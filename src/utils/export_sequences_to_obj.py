"""Export sequences from InterX and Hi4D as per-frame OBJ files.

Usage example:
  python -m src.utils.export_sequences_to_obj \
    --interx-root /path/to/Inter-X-dataset \
    --hi4d-root /path/to/Hi4D-root \
    --smplx-model /path/to/smplx_model.pkl \
    --interx-start 0 --interx-end 200 \
    --hi4d-start 0 --hi4d-end 200 \
     
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import os
import numpy as np
import torch

from evaluation.utils import unpack_sample
from evaluation.image_to_mesh.lib.body_model import wrap_axis_angle
from old.data_augmentation.utils import axis_angle_to_matrix, matrix_to_axis_angle
from external.human_body_prior.body_model.body_model import BodyModel
from utils.utils import export_single_pair_obj, write_obj
from data_loader.InterX_Dataloader import build_interx_splits
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence


HI4D_POSE_OFFSETS_DEG: dict[int, tuple[float, float, float]] = {
    # Left hip:
    0: (-10.0, -30.0, 0.0),
    3: (0.0, 30.0, 0.0),
    6: (0.0, 30.0, 0.0),
    14: (0.0, 30.0, 0.0),
    16: (0.0, 0.0, -45.0),
    18: (0.0, 0.0, -25.0),
}


def _sample_to_pose_arrays(ds, index: int):
    sample = unpack_sample(ds[index])

    pose = _as_tensor_cpu(sample.get("poseA"))
    go = _as_tensor_cpu(sample.get("goA"))
    tr = _as_tensor_cpu(sample.get("trA"))

    pose = wrap_axis_angle(pose)
    go = wrap_axis_angle(go)

    if pose.ndim == 2 and pose.shape[-1] == 3:
        pose = pose.reshape(-1, 3)
    elif pose.ndim == 1 and pose.numel() % 3 == 0:
        pose = pose.reshape(-1, 3)
    else:
        raise ValueError(f"Unexpected pose shape {tuple(pose.shape)} at index {index}")

    if go.ndim == 2 and go.shape[0] == 1 and go.shape[-1] == 3:
        go = go.reshape(3)
    elif go.ndim != 1 or go.shape[0] != 3:
        raise ValueError(f"Unexpected goA shape {tuple(go.shape)} at index {index}")

    if tr.ndim == 2 and tr.shape[0] == 1 and tr.shape[-1] == 3:
        tr = tr.reshape(3)
    elif tr.ndim != 1 or tr.shape[0] != 3:
        raise ValueError(f"Unexpected trA shape {tuple(tr.shape)} at index {index}")

    return {
        "pose": pose,
        "go": go,
        "tr": tr,
        "frame_id": sample.get("frame_id", str(index)),
    }


def _print_pose0_joint_rotation_report(interx_sample: dict, hi4d_sample: dict, out_dir: Path):
    interx_pose = interx_sample["pose"].detach().cpu().numpy()
    hi4d_pose = hi4d_sample["pose"].detach().cpu().numpy()

    if interx_pose.shape != hi4d_pose.shape:
        raise ValueError(f"Pose shape mismatch for comparison: {interx_pose.shape} vs {hi4d_pose.shape}")

    rad_to_deg = 180.0 / np.pi
    interx_pose_deg = interx_pose * rad_to_deg
    hi4d_pose_deg = hi4d_pose * rad_to_deg
    diff_deg = interx_pose_deg - hi4d_pose_deg
    diff_norm = np.linalg.norm(diff_deg, axis=1)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pose0_joint_rotation_compare.csv"

    header = [
        "joint",
        "interx_x", "interx_y", "interx_z",
        "hi4d_x", "hi4d_y", "hi4d_z",
        "diff_x", "diff_y", "diff_z",
        "diff_norm",
    ]
    rows = []

    print("[Pose0Compare] Per-joint axis-angle rotation comparison (InterX pose 0 vs Hi4D pose 0)")
    print("[Pose0Compare] Values shown in degrees for readability; underlying data stays axis-angle")
    print("[Pose0Compare] joint | InterX(x,y,z) deg -> Hi4D(x,y,z) deg | diff(x,y,z) deg | diff_norm")
    for j in range(interx_pose.shape[0]):
        ix = interx_pose_deg[j]
        h4 = hi4d_pose_deg[j]
        d = diff_deg[j]
        rows.append([
            f"j{j:02d}",
            float(ix[0]), float(ix[1]), float(ix[2]),
            float(h4[0]), float(h4[1]), float(h4[2]),
            float(d[0]), float(d[1]), float(d[2]),
            float(diff_norm[j]),
        ])
        print(
            f"[Pose0Compare] j{j:02d} | "
            f"({ix[0]: .4f}, {ix[1]: .4f}, {ix[2]: .4f}) -> "
            f"({h4[0]: .4f}, {h4[1]: .4f}, {h4[2]: .4f}) | "
            f"({d[0]: .4f}, {d[1]: .4f}, {d[2]: .4f}) | {diff_norm[j]: .4f}"
        )

    np.savetxt(csv_path, rows, delimiter=",", header=",".join(header), comments="", fmt="%s")
    print(f"[Pose0Compare] Saved CSV to {csv_path}")


def _load_hi4d_npz_pose(npz_path: Path) -> dict:
    """Load a Hi4D NPZ file and return pose arrays for the first person/frame.

    Supports the common Hi4D `body_pose`, `global_orient`, `transl`, and `betas`
    fields. The returned body pose is truncated to the first 21 joints so it can
    be compared with the SMPL-X body-pose convention used elsewhere here.
    """
    data = np.load(npz_path, allow_pickle=True)

    body_pose = np.asarray(data["body_pose"], dtype=np.float32)
    global_orient = np.asarray(data["global_orient"], dtype=np.float32)
    transl = np.asarray(data["transl"], dtype=np.float32)
    betas = np.asarray(data["betas"], dtype=np.float32)

    if body_pose.ndim == 3:
        body_pose = body_pose[0]
    if global_orient.ndim == 3:
        global_orient = global_orient[0]
    if transl.ndim == 3:
        transl = transl[0]
    if betas.ndim == 3:
        betas = betas[0]

    print(
        f"[Hi4DLoad] Loaded body_pose shape {body_pose.shape}, global_orient shape {global_orient.shape}, "
        f"transl shape {transl.shape}, betas shape {betas.shape} from {npz_path}"
    )

    if body_pose.ndim == 1:
        body_pose = body_pose[:63].reshape(21, 3)
    elif body_pose.ndim == 2 and body_pose.shape[-1] == 3:
        body_pose = body_pose[:21]
    elif body_pose.ndim == 2 and body_pose.shape[-1] >= 63:
        body_pose = body_pose[0, :63].reshape(21, 3)
    else:
        raise ValueError(f"Unexpected body_pose shape {body_pose.shape} in {npz_path}")

    if global_orient.ndim == 1:
        global_orient = global_orient.reshape(1, 3)
    elif global_orient.ndim == 2 and global_orient.shape[-1] == 3:
        global_orient = global_orient[:1]
    else:
        raise ValueError(f"Unexpected global_orient shape {global_orient.shape} in {npz_path}")

    if transl.ndim == 1:
        transl = transl.reshape(3)
    elif transl.ndim == 2 and transl.shape[-1] == 3:
        transl = transl[0]
    else:
        raise ValueError(f"Unexpected transl shape {transl.shape} in {npz_path}")

    if betas.ndim == 1:
        pass
    elif betas.ndim == 2:
        betas = betas[0]
    else:
        raise ValueError(f"Unexpected betas shape {betas.shape} in {npz_path}")

    return {
        "body_pose": wrap_axis_angle(torch.from_numpy(body_pose)),
        "global_orient": wrap_axis_angle(torch.from_numpy(global_orient)),
        "transl": torch.from_numpy(np.asarray(transl, dtype=np.float32)),
        "betas": torch.from_numpy(np.asarray(betas, dtype=np.float32)),
    }


def _export_hi4d_npz_mesh(npz_path: Path, bm: BodyModel, out_path: Path):
    """Export a single Hi4D pose from one npz file as an OBJ mesh."""
    data = _load_hi4d_npz_pose(npz_path)

    pose_body = _to_body_pose(data["body_pose"])
    root_orient = _to_root_orient(data["global_orient"])
    trans = _to_trans(data["transl"])
    betas = data["betas"].detach().cpu().float()
    if betas.ndim == 1:
        betas = betas.unsqueeze(0)

    with torch.no_grad():
        body = bm(pose_body=pose_body.reshape(pose_body.shape[0], -1), root_orient=root_orient, trans=trans, betas=betas)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_obj(out_path, body.v[0].detach().cpu(), bm.f.detach().cpu())
    print(f"[NPZCompare] Saved SMPL mesh to {out_path}")


def _print_npz_joint_rotation_report(left_name: str, left_pose: torch.Tensor, right_name: str, right_pose: torch.Tensor, out_dir: Path, csv_name: str):
    """Print and save a per-joint comparison between two axis-angle body poses."""
    left_pose_np = left_pose.detach().cpu().numpy()
    right_pose_np = right_pose.detach().cpu().numpy()

    if left_pose_np.shape != right_pose_np.shape:
        raise ValueError(f"Pose shape mismatch for comparison: {left_pose_np.shape} vs {right_pose_np.shape}")

    rad_to_deg = 180.0 / np.pi
    left_pose_deg = left_pose_np * rad_to_deg
    right_pose_deg = right_pose_np * rad_to_deg
    diff_deg = left_pose_deg - right_pose_deg
    diff_norm = np.linalg.norm(diff_deg, axis=1)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / csv_name

    header = [
        "joint",
        f"{left_name}_x", f"{left_name}_y", f"{left_name}_z",
        f"{right_name}_x", f"{right_name}_y", f"{right_name}_z",
        "diff_x", "diff_y", "diff_z",
        "diff_norm",
    ]
    rows = []

    print(f"[NPZCompare] Per-joint axis-angle comparison ({left_name} vs {right_name})")
    print("[NPZCompare] Values shown in degrees for readability; underlying data stays axis-angle")
    print(f"[NPZCompare] joint | {left_name}(x,y,z) deg -> {right_name}(x,y,z) deg | diff(x,y,z) deg | diff_norm")
    for j in range(left_pose_np.shape[0]):
        l = left_pose_deg[j]
        r = right_pose_deg[j]
        d = diff_deg[j]
        rows.append([
            f"j{j:02d}",
            float(l[0]), float(l[1]), float(l[2]),
            float(r[0]), float(r[1]), float(r[2]),
            float(d[0]), float(d[1]), float(d[2]),
            float(diff_norm[j]),
        ])
        print(
            f"[NPZCompare] j{j:02d} | "
            f"({l[0]: .4f}, {l[1]: .4f}, {l[2]: .4f}) -> "
            f"({r[0]: .4f}, {r[1]: .4f}, {r[2]: .4f}) | "
            f"({d[0]: .4f}, {d[1]: .4f}, {d[2]: .4f}) | {diff_norm[j]: .4f}"
        )

    np.savetxt(csv_path, rows, delimiter=",", header=",".join(header), comments="", fmt="%s")
    print(f"[NPZCompare] Saved CSV to {csv_path}")


def export_hi4d_smpl_vs_smplx_report(hi4d_root: str, out_dir: Path):
    """Load the first matching Hi4D `smplx_npz/files.npz` and `smpl/files.npz` pair and compare pose 0."""
    hi4d_root = Path(hi4d_root)
    smplx_candidates = sorted(hi4d_root.glob("pair*/*/smplx_npz/*.npz"))

    if not smplx_candidates:
        print("[NPZCompare] No Hi4D smplx_npz/*.npz files found; skipping SMPL-vs-SMPLX comparison.")
        return

    smplx_path = smplx_candidates[0]
    smpl_path = smplx_path.parent.parent / "smpl" / f"{smplx_path.stem}.npz"

    if not smpl_path.exists():
        print(f"[NPZCompare] Matching SMPL file not found for {smplx_path}; expected {smpl_path}")
        return

    smplx_data = _load_hi4d_npz_pose(smplx_path)
    smpl_data = _load_hi4d_npz_pose(smpl_path)

    print(f"[NPZCompare] Comparing SMPLX file: {smplx_path}")
    print(f"[NPZCompare]   against SMPL file: {smpl_path}")
    print(
        f"[NPZCompare] smplx body_pose shape={tuple(smplx_data['body_pose'].shape)} "
        f"global_orient shape={tuple(smplx_data['global_orient'].shape)} transl shape={tuple(smplx_data['transl'].shape)}"
    )
    print(
        f"[NPZCompare] smpl  body_pose shape={tuple(smpl_data['body_pose'].shape)} "
        f"global_orient shape={tuple(smpl_data['global_orient'].shape)} transl shape={tuple(smpl_data['transl'].shape)}"
    )

    compare_dir = out_dir / "hi4d_smpl_compare"
    _print_npz_joint_rotation_report(
        "smplx",
        smplx_data["body_pose"],
        "smpl",
        smpl_data["body_pose"],
        compare_dir,
        "smpl_vs_smplx_pose0_body_compare.csv",
    )

    np.savez_compressed(
        compare_dir / "smpl_vs_smplx_pose0_body_pose.npz",
        smplx_body_pose=smplx_data["body_pose"].detach().cpu().numpy(),
        smpl_body_pose=smpl_data["body_pose"].detach().cpu().numpy(),
        smplx_global_orient=smplx_data["global_orient"].detach().cpu().numpy(),
        smpl_global_orient=smpl_data["global_orient"].detach().cpu().numpy(),
        smplx_transl=smplx_data["transl"].detach().cpu().numpy(),
        smpl_transl=smpl_data["transl"].detach().cpu().numpy(),
    )
    print(f"[NPZCompare] Saved body arrays to {compare_dir / 'smpl_vs_smplx_pose0_body_pose.npz'}")


def export_hi4d_smpl_mesh(hi4d_root: str, bm: BodyModel, out_dir: Path):
    """Export the first matched Hi4D SMPL npz file as a single OBJ mesh."""
    hi4d_root = Path(hi4d_root)
    smplx_candidates = sorted(hi4d_root.glob("pair*/*/smplx_npz/*.npz"))

    if not smplx_candidates:
        print("[NPZCompare] No Hi4D smplx_npz/*.npz files found; skipping SMPL mesh export.")
        return

    smplx_path = smplx_candidates[0]
    smpl_path = smplx_path.parent.parent / "smpl" / f"{smplx_path.stem}.npz"

    if not smpl_path.exists():
        print(f"[NPZCompare] Matching SMPL file not found for {smplx_path}; expected {smpl_path}")
        return

    export_dir = out_dir / "hi4d_smpl_mesh"
    export_dir.mkdir(parents=True, exist_ok=True)
    #_export_hi4d_npz_mesh(smpl_path, bm, export_dir / f"{smpl_path.stem}_smpl.obj")


def _as_tensor_cpu(vec) -> torch.Tensor:
    if isinstance(vec, torch.Tensor):
        return vec.detach().cpu().float()
    return torch.from_numpy(np.asarray(vec)).float().detach().cpu()


def _to_body_pose(pose) -> torch.Tensor:
    """Return batched body pose in [B, J, 3] or [B, 63] shape without extra singleton dims."""
    pose_t = _as_tensor_cpu(pose)
    while pose_t.ndim > 3 and pose_t.shape[0] == 1:
        pose_t = pose_t.squeeze(0)
    pose_t = wrap_axis_angle(pose_t)
    if pose_t.ndim == 2 and pose_t.shape[0] != 1:
        pose_t = pose_t.unsqueeze(0)
    return pose_t


def _to_root_orient(go) -> torch.Tensor:
    """Return batched root orientation in [B, 3]."""
    go_t = _as_tensor_cpu(go)
    while go_t.ndim > 2 and go_t.shape[0] == 1:
        go_t = go_t.squeeze(0)
    go_t = wrap_axis_angle(go_t)
    if go_t.ndim == 1:
        go_t = go_t.unsqueeze(0)
    return go_t


def _to_trans(vec) -> torch.Tensor:
    """Return batched translation in [B, 3]."""
    tr_t = _as_tensor_cpu(vec)
    while tr_t.ndim > 2 and tr_t.shape[0] == 1:
        tr_t = tr_t.squeeze(0)
    if tr_t.ndim == 1:
        tr_t = tr_t.unsqueeze(0)
    return tr_t


def _apply_joint_rotation_offsets(pose: torch.Tensor, offsets_deg: dict[int, tuple[float, float, float]]) -> torch.Tensor:
    """Compose per-joint axis-angle offsets onto a batched body pose.

    pose is expected to be [B, J, 3]. Offsets are specified in degrees and
    composed as R_new = R_offset @ R_original for each selected joint.
    """
    if not offsets_deg:
        return pose

    if pose.ndim != 3 or pose.shape[-1] != 3:
        raise ValueError(f"Expected pose shape [B, J, 3], got {tuple(pose.shape)}")

    pose_out = pose.clone()
    device = pose_out.device
    dtype = pose_out.dtype
    deg_to_rad = np.pi / 180.0

    for joint_idx, offset_deg in offsets_deg.items():
        if joint_idx < 0 or joint_idx >= pose_out.shape[1]:
            raise IndexError(f"Joint index {joint_idx} is out of range for pose with {pose_out.shape[1]} joints")

        offset = torch.tensor(offset_deg, dtype=dtype, device=device).view(1, 3) * deg_to_rad
        original = pose_out[:, joint_idx, :]
        rotated = matrix_to_axis_angle(torch.bmm(axis_angle_to_matrix(offset.expand_as(original)), axis_angle_to_matrix(original)))
        pose_out[:, joint_idx, :] = rotated

    return pose_out


def _print_offset_report(original_pose: torch.Tensor, modified_pose: torch.Tensor, offsets_deg: dict[int, tuple[float, float, float]], label: str):
    """Print a concise per-joint report for the joints that were offset."""
    if not offsets_deg:
        print(f"[{label}] No joint offsets configured; exported pose is unchanged.")
        return

    orig_deg = original_pose.detach().cpu().numpy() * (180.0 / np.pi)
    mod_deg = modified_pose.detach().cpu().numpy() * (180.0 / np.pi)

    print(f"[{label}] Applied joint offsets (degrees) and re-exported the modified Hi4D pose:")
    for joint_idx in sorted(offsets_deg):
        o = orig_deg[0, joint_idx]
        m = mod_deg[0, joint_idx]
        delta = m - o
        print(
            f"[{label}] j{joint_idx:02d} offset={offsets_deg[joint_idx]} | "
            f"orig=({o[0]: .4f}, {o[1]: .4f}, {o[2]: .4f}) | "
            f"mod=({m[0]: .4f}, {m[1]: .4f}, {m[2]: .4f}) | "
            f"delta=({delta[0]: .4f}, {delta[1]: .4f}, {delta[2]: .4f})"
        )


def export_sequence(ds, indices, bm, out_dir, tag_prefix="seq"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    betas = torch.zeros((1, 16), dtype=torch.float32)
    zero_root_orient = torch.zeros((1, 3), dtype=torch.float32)
    zero_trans = torch.zeros((1, 3), dtype=torch.float32)

    for idx in indices:
        try:
            sample = ds[idx]
        except Exception:
            print(f"Index {idx} out of range for dataset (len={len(ds)}) - skipping")
            continue

        s = unpack_sample(sample)

        pose = s.get("poseA")
        go = s.get("goA")
        tr = s.get("trA")

        pose_t = _to_body_pose(pose)
        go_t = zero_root_orient
        tr_t = zero_trans

        tag = f"{tag_prefix}_frame_{idx}"
        export_single_pair_obj(
            bm=bm,
            poseA=pose_t,
            poseB=pose_t,
            goA=go_t,
            goB=go_t,
            trA=tr_t,
            trB=tr_t,
            betasA=betas,
            betasB=betas,
            out_dir=out_dir,
            tag=tag,
        )


def export_sequence_with_offsets(ds, indices, bm, out_dir, tag_prefix="seq", offsets_deg=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    offsets_deg = offsets_deg or {}
    betas = torch.zeros((1, 16), dtype=torch.float32)
    zero_root_orient = torch.zeros((1, 3), dtype=torch.float32)
    zero_trans = torch.zeros((1, 3), dtype=torch.float32)

    for idx in indices:
        try:
            sample = ds[idx]
        except Exception:
            print(f"Index {idx} out of range for dataset (len={len(ds)}) - skipping")
            continue

        s = unpack_sample(sample)
        pose_t = _to_body_pose(s.get("poseA"))
        pose_t_offset = _apply_joint_rotation_offsets(pose_t, offsets_deg)

        tag = f"{tag_prefix}_frame_{idx}_offset"
        export_single_pair_obj(
            bm=bm,
            poseA=pose_t_offset,
            poseB=pose_t_offset,
            goA=zero_root_orient,
            goB=zero_root_orient,
            trA=zero_trans,
            trB=zero_trans,
            betasA=betas,
            betasB=betas,
            out_dir=out_dir,
            tag=tag,
        )

        _print_offset_report(pose_t, pose_t_offset, offsets_deg, label=f"{tag_prefix}_frame_{idx}")


def export_pose0_report(interx_ds, hi4d_ds, out_dir):
    interx_sample = _sample_to_pose_arrays(interx_ds, 0)
    hi4d_sample = _sample_to_pose_arrays(hi4d_ds, 0)

    print(
        f"[Pose0Compare] InterX frame_id={interx_sample['frame_id']} pose shape={tuple(interx_sample['pose'].shape)} "
        f"go shape={tuple(interx_sample['go'].shape)} tr shape={tuple(interx_sample['tr'].shape)}"
    )
    print(
        f"[Pose0Compare] Hi4D  frame_id={hi4d_sample['frame_id']} pose shape={tuple(hi4d_sample['pose'].shape)} "
        f"go shape={tuple(hi4d_sample['go'].shape)} tr shape={tuple(hi4d_sample['tr'].shape)}"
    )
    _print_pose0_joint_rotation_report(interx_sample, hi4d_sample, out_dir / "pose0_compare")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interx-root", required=True)
    parser.add_argument("--hi4d-root", required=True)
    parser.add_argument("--smplx-model", required=True, help="SMPL-X model file for BodyModel")
    parser.add_argument("--interx-start", type=int, default=0)
    parser.add_argument("--interx-end", type=int, default=-1)
    parser.add_argument("--hi4d-start", type=int, default=0)
    parser.add_argument("--hi4d-end", type=int, default=-1)
    parser.add_argument("--out-dir", type=str, default="outputs/export_sequences")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    try:
        _, interx_ds = build_interx_splits(args.interx_root, return_full_ds=False, fps_downsample=4, split="test")
    except Exception as e:
        print(f"Failed to load Inter-X test split ({e}), falling back to train split")
        _, interx_ds = build_interx_splits(args.interx_root, return_full_ds=False, fps_downsample=4, split="train")

    hi4d_ds = Hi4DMultiSequence(args.hi4d_root, verbose=False)

    export_pose0_report(interx_ds, hi4d_ds, out_dir)
    export_hi4d_smpl_vs_smplx_report(args.hi4d_root, out_dir)

    bm = BodyModel(bm_fname=args.smplx_model, num_betas=16, num_expressions=None).to("cpu")
    export_hi4d_smpl_mesh(args.hi4d_root, bm, out_dir)

    # determine index ranges
    interx_indices = [0]
    hi4d_indices = [0]

    print(f"Exporting only the first InterX pose -> {out_dir/'interx'}")
    export_sequence(interx_ds, interx_indices, bm, out_dir / "interx", tag_prefix="interx")

    print(f"Exporting only the first Hi4D pose -> {out_dir/'hi4d'}")
    export_sequence(hi4d_ds, hi4d_indices, bm, out_dir / "hi4d", tag_prefix="hi4d")

    if HI4D_POSE_OFFSETS_DEG:
        print(f"Exporting Hi4D pose with joint offsets -> {out_dir/'hi4d_offset'}")
        export_sequence_with_offsets(
            hi4d_ds,
            hi4d_indices,
            bm,
            out_dir / "hi4d_offset",
            tag_prefix="hi4d",
            offsets_deg=HI4D_POSE_OFFSETS_DEG,
        )
    else:
        print("No Hi4D joint offsets configured in HI4D_POSE_OFFSETS_DEG, skipping offset export.")

    print("Done.")


if __name__ == "__main__":
    main()
