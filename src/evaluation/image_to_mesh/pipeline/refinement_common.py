"""Shared setup helpers for single-case and batch refinement paths."""
from __future__ import annotations

import torch
from pathlib import Path

from evaluation.image_to_mesh.pipeline.comparator import BodyReconstructionComparator
from evaluation.image_to_mesh.pipeline.initialization import compute_avg_param_from_dataset, create_tpose_dict
from evaluation.image_to_mesh.pipeline.utils import load_openpose_people_from_json
from evaluation.utils import load_my_model, load_vposer
from evaluation.image_to_mesh.lib.io import load_npz_as_dict


def load_refinement_components(cfg, device, debug_mode: bool = False, worker_label: str | None = None):
    """Load the shared refinement models and comparator."""
    if debug_mode and worker_label is not None:
        print(f"[{worker_label}] Loading VPoser and reaction model...")

    vp = load_vposer(cfg.vposer_dir, device)
    reaction_model = load_my_model(
        cfg.cinn_ckpt_path,
        vp,
        device,
        n_layers=cfg.cinn_n_layers,
        hidden_dim=cfg.cinn_hidden_dim,
        use_cond_encoder=cfg.use_cond_encoder,
        use_cond_base=cfg.use_cond_base,
    )
    comparator = BodyReconstructionComparator(cfg)

    avg_betas = None
    avg_transl = None
    avg_go = None
    if cfg.init_mode == "tpose":
        if debug_mode and worker_label is not None:
            print(f"[{worker_label}] Computing average betas from training dataset...")
        avg_betas, avg_transl, avg_go = compute_avg_param_from_dataset(cfg.dataset_root, num_betas=cfg.num_betas)
        if debug_mode and worker_label is not None:
            print(f"[{worker_label}] Average betas computed")

    return vp, reaction_model, comparator, avg_betas, avg_transl, avg_go


def prepare_case_inputs(cfg, pair: str, category: str, cam_id: int, frame_id: str, avg_betas=None, avg_transl=None, avg_go=None):
    """Load the per-frame data used by both batch and single-case refinement.
    
    For t-pose init: Uses average parameters directly in Hi4D world space.
    The r_x180 flip is applied during optimization and visualization to convert
    to BEV camera space for projection and comparison.
    """
    gt_dict = load_npz_as_dict(cfg.gt_npz_path(pair, category, frame_id), num_betas=cfg.num_betas)
    image_path = cfg.image_path(pair, category, frame_id, cam_id)
    
    if cfg.init_mode == "tpose":
        # Use average parameters in Hi4D world space (no transformation)
        # Both transl and global_orient stay in Hi4D Y-up coordinate frame
        if avg_transl is not None:
            print(f"[T-Pose Init] Using average parameters in Hi4D world space")
            print(f"  avg_transl (Hi4D): {avg_transl}")
            print(f"  avg_global_orient (Hi4D): {avg_go}")
            print(f"  Note: r_x180 flip applied during optimization/visualization")
        
        init_dict = create_tpose_dict(
            num_betas=cfg.num_betas,
            avg_betas=avg_betas,
            avg_transl=avg_transl,
            avg_go=avg_go,            
        )
    else:
        bev_path = cfg.bev_npz_path(pair, category, frame_id, cam_id)
        try:
            init_dict = load_npz_as_dict(bev_path, num_betas=cfg.num_betas)
        except FileNotFoundError:
            # Try to find a matching BEV NPZ with suffixes (e.g. 000111__2_0.08.npz)
            bev_dir = Path(cfg._bev_npz_dir(pair, category, cam_id))
            candidates = sorted(bev_dir.glob(f"{frame_id}*.npz")) if bev_dir.exists() else []
            if candidates:
                chosen = str(candidates[0])
                print(f"[WARN] Exact BEV NPZ not found ({bev_path}); using {chosen}")
                init_dict = load_npz_as_dict(chosen, num_betas=cfg.num_betas)
            else:
                raise

    openpose_people = None
    openpose_json_path = None
    if cfg.use_openpose_loss:
        openpose_json_path = cfg.openpose_json_path(pair, category, frame_id, cam_id)
        if openpose_json_path is not None:
            openpose_people = load_openpose_people_from_json(openpose_json_path)

    return init_dict, gt_dict, image_path, openpose_people, openpose_json_path
