import os

import numpy as np
import torch

from evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator
from evaluation.image_to_mesh.config import BEVRefineConfig
from src.utils.utils import export_single_pair_obj

_g_viz_comparator: BodyReconstructionComparator | None = None


def _viz_init(cfg_dict):
    print(f"[viz init] pid={os.getpid()}", flush=True)
    global _g_viz_comparator
    cfg = BEVRefineConfig(**cfg_dict)
    _g_viz_comparator = BodyReconstructionComparator(cfg)
    print(f"[viz init done] pid={os.getpid()}", flush=True)


def _viz_task(
        label: str, out_dir: str, frame_id: str, l_prior: float,
        image_path: str, bev_npz_path: str, gt_npz_path: str, camera_npz_path: str,
        cam_id: int,
        refinedA_np: np.ndarray, refinedB_np: np.ndarray,
        go_A_np: np.ndarray, go_B_np: np.ndarray,
        tr_A_np: np.ndarray, tr_B_np: np.ndarray,
        betasA_np: np.ndarray, betasB_np: np.ndarray,
) -> str:
    print(f"[viz task start] {label} pid={os.getpid()}", flush=True)

    comp = _g_viz_comparator
    bm = comp.bm_smplx

    # 1. Convert everything back to tensors
    rA = torch.from_numpy(refinedA_np)
    rB = torch.from_numpy(refinedB_np)
    gA = torch.from_numpy(go_A_np)
    gB = torch.from_numpy(go_B_np)
    tA = torch.from_numpy(tr_A_np)
    tB = torch.from_numpy(tr_B_np)
    bA = torch.from_numpy(betasA_np)
    bB = torch.from_numpy(betasB_np)

    # 2. Pass the TENSORS (not the numpy arrays) to your functions
    export_single_pair_obj(
        bm=bm, out_dir=out_dir,
        tag=f"{frame_id}_2_Refined_Lprior{l_prior}",
        poseA=rA, poseB=rB,
        goA=gA, goB=gB, trA=tA, trB=tB,
        betasA=bA, betasB=bB,  # Use the tensors here too
    )

    smplx_source = comp.load_smplx_fit(bev_npz_path)
    hi4d_source = comp.load_hi4d_gt(gt_npz_path, camera_npz_path, cam_id, image_path)

    # Pass the PyTorch tensors to get_refined_source
    refined_source = comp.get_refined_source(
        rA, rB,
        gA, gB,
        tA, tB,
        bA, bB,
        label=f"Refined (\u03bb={l_prior})",
        flip=True,
    )

    sources = {
        "BEV_SMPL-X": smplx_source,
        "GT_Hi4D":    hi4d_source,
        "Refined":    refined_source,
    }

    comp.export_sources_as_objs(
        sources,
        output_dir=os.path.join(out_dir, f"objs_{frame_id}_lprior{l_prior}"),
        scale_to_mm=False,
    )
    comp.visualize_joints(
        sources,
        image_path=image_path,
        output_path=os.path.join(out_dir, f"{frame_id}_joints_lprior{l_prior}.jpg"),
    )
    comp.render_meshes(
        sources,
        image_path=image_path,
        output_path=os.path.join(out_dir, f"{frame_id}_meshes_lprior{l_prior}.jpg"),
    )
    comp.visualize_verts(
        sources, stride=20,
        image_path=image_path,
        output_path=os.path.join(out_dir, f"{frame_id}_verts_lprior{l_prior}.jpg"),
    )
    return f"[viz done] {label}"