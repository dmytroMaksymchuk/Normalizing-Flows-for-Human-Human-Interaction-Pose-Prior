from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_smplx_pkl(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_smpl_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def extract_first_person_pose(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global_orient = to_numpy(data["global_orient"])
    body_pose = to_numpy(data["body_pose"])
    transl = to_numpy(data["transl"])
    betas = to_numpy(data["betas"])

    if global_orient.ndim == 2:
        global_orient = global_orient[0]
    if body_pose.ndim == 2:
        body_pose = body_pose[0]
    if transl.ndim == 2:
        transl = transl[0]
    if betas.ndim == 2:
        betas = betas[0]

    return global_orient, body_pose, transl, betas


def format_vec(values: np.ndarray, precision: int = 6) -> str:
    return "[" + ", ".join(f"{float(v):.{precision}f}" for v in values) + "]"


def to_degrees(values: np.ndarray) -> np.ndarray:
    return np.degrees(np.asarray(values, dtype=np.float64))


def print_pose_table(smplx_body: np.ndarray, smpl_body: np.ndarray) -> None:
    smplx_body = to_degrees(smplx_body).reshape(-1, 3)
    smpl_body = to_degrees(smpl_body).reshape(-1, 3)

    joint_count = min(len(smplx_body), len(smpl_body))
    header = (
        "joint |   SMPL-X x    SMPL-X y    SMPL-X z |   SMPL x      SMPL y      SMPL z |   dx         dy         dz | diff_norm"
    )
    print(header)
    print("-" * len(header))
    for joint_idx in range(joint_count):
        x_row = smplx_body[joint_idx]
        s_row = smpl_body[joint_idx]
        delta = x_row - s_row
        diff_norm = float(np.linalg.norm(delta))
        print(
            f"{joint_idx:>5} | "
            f"{x_row[0]:>10.6f} {x_row[1]:>10.6f} {x_row[2]:>10.6f} | "
            f"{s_row[0]:>10.6f} {s_row[1]:>10.6f} {s_row[2]:>10.6f} | "
            f"{delta[0]:>10.6f} {delta[1]:>10.6f} {delta[2]:>10.6f} | "
            f"{diff_norm:>9.6f}"
        )

    if len(smpl_body) > joint_count:
        print()
        print(f"SMPL has {len(smpl_body)} joints in body_pose; the first {joint_count} are compared above.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a joint-by-joint x/y/z body-pose comparison between SMPL-X pkl and SMPL npz."
    )
    parser.add_argument(
        "smplx_pkl",
        type=Path,
        help="Path to the SMPL-X PKL file, for example output/000010_person0.pkl.",
    )
    parser.add_argument(
        "smpl_npz",
        type=Path,
        help="Path to the SMPL NPZ file, for example Hi4D pair00/dance00/smpl/000010.npz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.smplx_pkl.is_file():
        raise FileNotFoundError(f"SMPL-X PKL not found: {args.smplx_pkl}")
    if not args.smpl_npz.is_file():
        raise FileNotFoundError(f"SMPL NPZ not found: {args.smpl_npz}")

    smplx = load_smplx_pkl(args.smplx_pkl)
    smpl = load_smpl_npz(args.smpl_npz)

    smplx_global, smplx_body, smplx_transl, smplx_betas = extract_first_person_pose(smplx)
    smpl_global = to_numpy(smpl["global_orient"])
    smpl_body = to_numpy(smpl["body_pose"])
    smpl_transl = to_numpy(smpl["transl"])
    smpl_betas = to_numpy(smpl["betas"])

    if smpl_global.ndim == 2:
        smpl_global = smpl_global[0]
    if smpl_body.ndim == 2:
        smpl_body = smpl_body[0]
    if smpl_transl.ndim == 2:
        smpl_transl = smpl_transl[0]
    if smpl_betas.ndim == 2:
        smpl_betas = smpl_betas[0]

    print(f"SMPL-X file: {args.smplx_pkl}")
    print(f"SMPL file:   {args.smpl_npz}")
    print()
    print("Global orient:")
    smplx_global_deg = to_degrees(smplx_global.reshape(-1))
    smpl_global_deg = to_degrees(smpl_global.reshape(-1))
    print(f"  SMPL-X: {format_vec(smplx_global_deg)}")
    print(f"  SMPL:   {format_vec(smpl_global_deg)}")
    print(f"  diff:   {format_vec((smplx_global_deg - smpl_global_deg))}")
    print()
    print("Translation:")
    print(f"  SMPL-X: {format_vec(smplx_transl.reshape(-1))}")
    print(f"  SMPL:   {format_vec(smpl_transl.reshape(-1))}")
    print(f"  diff:   {format_vec((smplx_transl.reshape(-1) - smpl_transl.reshape(-1)))}")
    print()
    print("Betas:")
    print(f"  SMPL-X first 10: {format_vec(smplx_betas.reshape(-1)[:10])}")
    print(f"  SMPL first 10:   {format_vec(smpl_betas.reshape(-1)[:10])}")
    print()
    print("Body pose comparison table:")
    print_pose_table(smplx_body, smpl_body)


if __name__ == "__main__":
    main()