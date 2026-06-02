import os

import numpy as np
import torch

from evaluation.image_to_mesh.pipeline.comparator import BodyReconstructionComparator, ReconstructionSource
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.lib.projection import hi4d_world_to_bev_camera
from evaluation.image_to_mesh.lib.camera import load_hi4d_camera
from src.utils.utils import export_single_pair_obj

_g_viz_comparator: BodyReconstructionComparator | None = None


def _with_image_projections(
    source: ReconstructionSource,
    camera_npz_path: str,
    cam_id: int,
    image_path: str,
) -> ReconstructionSource:
    if source.joints_img_px is not None or source.joints_bev_m is None:
        return source

    k_real, r_real, t_real = load_hi4d_camera(camera_npz_path, cam_id)
    h, w = _g_viz_comparator._image_hw(image_path)
    _, _, joints_img_px = hi4d_world_to_bev_camera(
        joints_world=source.joints_bev_m,
        K_real=k_real,
        R_real=r_real,
        t_real=t_real.flatten(),
        img_h=h,
        img_w=w,
        fov_deg=60.0,
        dist_coeffs=None,
    )

    return ReconstructionSource(
        source_type=source.source_type,
        label=source.label,
        joints_bev_m=source.joints_bev_m,
        verts_bev_m=source.verts_bev_m,
        joints_img_px=joints_img_px,
        faces=source.faces,
        camera_translation_m=source.camera_translation_m,
    )


def _viz_init(cfg_dict):
    print(f"[viz init] pid={os.getpid()}", flush=True)
    global _g_viz_comparator
    cfg = BEVRefineConfig(**cfg_dict)
    _g_viz_comparator = BodyReconstructionComparator(cfg)
    print(f"[viz init done] pid={os.getpid()}", flush=True)


def _viz_task(
        label: str, out_dir: str, frame_id: str, l_prior: float,
    image_path: str, gt_npz_path: str, camera_npz_path: str,
        cam_id: int,
    init_poseA_np: np.ndarray, init_poseB_np: np.ndarray,
    init_go_A_np: np.ndarray, init_go_B_np: np.ndarray,
    init_tr_A_np: np.ndarray, init_tr_B_np: np.ndarray,
    init_betasA_np: np.ndarray, init_betasB_np: np.ndarray,
        refinedA_np: np.ndarray, refinedB_np: np.ndarray,
        go_A_np: np.ndarray, go_B_np: np.ndarray,
        tr_A_np: np.ndarray, tr_B_np: np.ndarray,
        betasA_np: np.ndarray, betasB_np: np.ndarray,
) -> str:
    print(f"[viz task start] {label} pid={os.getpid()}", flush=True)

    comp = _g_viz_comparator
    bm = comp.bm_smplx

    # Convert everything back to tensors
    rA = torch.from_numpy(refinedA_np)
    rB = torch.from_numpy(refinedB_np)
    gA = torch.from_numpy(go_A_np)
    gB = torch.from_numpy(go_B_np)
    tA = torch.from_numpy(tr_A_np)
    tB = torch.from_numpy(tr_B_np)
    bA = torch.from_numpy(betasA_np)
    bB = torch.from_numpy(betasB_np)
    iA = torch.from_numpy(init_poseA_np)
    iB = torch.from_numpy(init_poseB_np)
    igA = torch.from_numpy(init_go_A_np)
    igB = torch.from_numpy(init_go_B_np)
    itA = torch.from_numpy(init_tr_A_np)
    itB = torch.from_numpy(init_tr_B_np)
    ibA = torch.from_numpy(init_betasA_np)
    ibB = torch.from_numpy(init_betasB_np)

    export_single_pair_obj(
        bm=bm, out_dir=out_dir,
        tag=f"{frame_id}_2_Refined_Lprior{l_prior}",
        poseA=rA, poseB=rB,
        goA=gA, goB=gB, trA=tA, trB=tB,
        betasA=bA, betasB=bB,  # Use the tensors here too
    )

    hi4d_source = comp.load_hi4d_gt(gt_npz_path, camera_npz_path, cam_id, image_path)
    # Always apply r_x180 flip: body model always outputs Y-up, needs Y-down for BEV projection
    init_source = comp.get_refined_source(
        iA, iB,
        igA, igB,
        itA, itB,
        ibA, ibB,
        label=f"T-Pose Init (l_prior={l_prior})",
        flip=True,
    )

    # Pass the PyTorch tensors to get_refined_source
    refined_source = comp.get_refined_source(
        rA, rB,
        gA, gB,
        tA, tB,
        bA, bB,
        label=f"Refined (l_prior={l_prior})",
        flip=True,
    )

    if comp.cfg.init_mode == "tpose":
        init_source = _with_image_projections(init_source, camera_npz_path, cam_id, image_path)
        refined_source = _with_image_projections(refined_source, camera_npz_path, cam_id, image_path)

    sources = {
        "T-Pose Init": init_source,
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