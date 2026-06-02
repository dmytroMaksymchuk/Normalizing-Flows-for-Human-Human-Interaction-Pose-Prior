from __future__ import annotations

import os
from typing import Optional
from evaluation.image_to_mesh.lib import projection as proj
import torch
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.pipeline.refinement import denoise_batch_simultaneous
from evaluation.image_to_mesh.pipeline.refinement_common import load_refinement_components, prepare_case_inputs
from evaluation.image_to_mesh.pipeline.utils import (
    match_openpose_people_to_ab,
    save_bev_openpose_overlay,
)
from evaluation.image_to_mesh.lib.io import save_metrics_csv
from evaluation.image_to_mesh.eval_losses import compute_pcc
from src.utils.utils import export_single_pair_obj
from evaluation.utils import to_batch_tensors


def run_single_case(bev_npz_path: str, image_path: str, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    verts_out = os.path.join(out_path, "overlay_verts.jpg")
    joints_out = os.path.join(out_path, "overlay_joints.jpg")

    print(f"Rendering verts overlay -> {verts_out}")
    try:
        proj.project_verts(bev_npz_path, image_path, out_path=verts_out)
    except Exception as e:
        print(f"Warning: project_verts failed: {e}")

    print(f"Rendering joints overlay -> {joints_out}")
    try:
        proj.project_joints_check(bev_npz_path, image_path, out_path=joints_out)
    except Exception as e:
        print(f"Warning: project_joints_check failed: {e}")

    print("Single-case run finished.")


def run_single_refinement(
    pair: str,
    category: str,
    cam_id: int,
    frame_id: str,
    lambda_prior: float,
    cfg=None,
    run_name: str | None = None,
    out_dir_override: str | None = None,
    device_str: str | None = None,
    debug: bool = False,
):
    """Run the full refinement for a single frame, mirroring batch behavior.

    This function mirrors the logic used by the GPU worker for a single
    (pair,category,cam,frame,l_prior) and writes metrics + OBJ outputs to the
    same locations the batch runner would.
    """
    
    cfg = cfg or BEVRefineConfig(run_name=run_name)
    device_str = device_str if device_str is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    print(f"Running single refinement on {pair}/{category}/cam{cam_id}/{frame_id} l_prior={lambda_prior} using device={device}")

    # Load shared models and per-case inputs via the same helpers used by the worker.
    vp, reaction_model, comparator, avg_betas, avg_transl, avg_go = load_refinement_components(cfg, device)
    init_dict, gt_dict, image_path, openpose_people, openpose_json_path = prepare_case_inputs(
        cfg,
        pair,
        category,
        cam_id,
        frame_id,
        avg_betas=avg_betas,
        avg_transl=avg_transl,
        avg_go=avg_go,
    )

    # Optionally save BEV/OpenPose overlay (as worker does)
    if cfg.init_mode == "bev" and openpose_people:
        try:
            h, w = comparator._image_hw(image_path)
            bev_cam_npz_path = cfg.bev_camera_npz_path(pair, category, frame_id, cam_id)
            bev_cam_data = __import__('numpy').load(bev_cam_npz_path, allow_pickle=True)
            bev_results = bev_cam_data["results"].item() if "results" in bev_cam_data else dict(bev_cam_data)

            bev_local = __import__('numpy').asarray(bev_results["joints"], dtype=__import__('numpy').float32)
            bev_trans = __import__('numpy').asarray(bev_results["cam_trans"], dtype=__import__('numpy').float32)

            if bev_local.ndim == 3 and bev_local.shape[0] >= 1:
                import torch as _torch
                from evaluation.image_to_mesh.lib.projection import project_points_perspective
                bev_proj = [
                    project_points_perspective(bev_local[i], bev_trans[i], h, w, fov_deg=60.0)
                    for i in range(bev_local.shape[0])
                ]
                bev_a = torch.from_numpy(bev_proj[0]).float()
                bev_b = torch.from_numpy(bev_proj[1]).float() if len(bev_proj) > 1 else bev_a

                op_a, op_b = match_openpose_people_to_ab(
                    joints2d_a=bev_a,
                    joints2d_b=bev_b,
                    people=openpose_people,
                    conf_threshold=cfg.openpose_conf_threshold,
                )

                out_dir = out_dir_override or cfg.frame_out_dir(pair, category, cam_id, frame_id)
                overlay_path = os.path.join(out_dir, f"{frame_id}_bev_openpose_overlay.jpg")
                os.makedirs(os.path.dirname(overlay_path) or ".", exist_ok=True)
                saved = save_bev_openpose_overlay(
                    image_path=image_path,
                    out_path=overlay_path,
                    bev_a_xy=bev_a,
                    bev_b_xy=bev_b,
                    openpose_a=op_a,
                    openpose_b=op_b,
                    conf_threshold=cfg.openpose_conf_threshold,
                )
                if debug and saved:
                    print(f"Saved BEV/OpenPose overlay: {overlay_path}")
        except Exception as overlay_err:
            if debug:
                print(f"[WARN] Failed to save BEV/OpenPose overlay: {overlay_err}")

    # Run refinement (single pair)
    poseA_ref, poseB_ref, go_A, go_B, tr_A, tr_B, vposer_A, vposer_B = denoise_batch_simultaneous(
        reaction_prior=reaction_model,
        vposer=vp,
        comparator=comparator,
        device=device,
        image_path=image_path,
        pairs=[init_dict],
        lambda_data=cfg.lambda_data,
        lambda_prior=lambda_prior,
        lambda_vposer=cfg.lambda_vposer,
        steps=cfg.steps,
        lr=cfg.lr,
        lr_go=cfg.lr_go,
        lr_tr=cfg.lr_tr,
        verbose_every=cfg.verbose_every,
        verbose=True,  # Always verbose for single-case
        use_openpose_loss=cfg.use_openpose_loss,
        openpose_people=openpose_people,
        openpose_loss_mode=cfg.openpose_loss_mode,
        lambda_openpose=cfg.lambda_openpose,
        openpose_conf_threshold=cfg.openpose_conf_threshold,
        openpose_use_confidence_weights=cfg.openpose_use_confidence_weights,
        debug_mode=True,  # Always debug output for single-case
        lambda_prior_schedule=cfg.lambda_prior_schedule,
        lambda_prior_final_ratio=cfg.lambda_prior_final_ratio,
        lambda_prior_plateau_steps=cfg.lambda_prior_plateau_steps,
        lambda_prior_min=cfg.lambda_prior_min,
    )

    # Prepare outputs and metrics (mirror batch postprocessing)
    out_dir = out_dir_override or cfg.frame_out_dir(pair, category, cam_id, frame_id)
    os.makedirs(out_dir, exist_ok=True)

    # Convert to tensors where needed
    import torch as _torch
    bm = comparator.bm_smplx

    init_batch_i = to_batch_tensors(init_dict, device_str)
    gt_pose_A = _torch.tensor(gt_dict["poseA"], dtype=_torch.float32)
    gt_pose_B = _torch.tensor(gt_dict["poseB"], dtype=_torch.float32)
    betas_A_t = _torch.tensor(init_dict["betasA"], dtype=_torch.float32)
    betas_B_t = _torch.tensor(init_dict["betasB"], dtype=_torch.float32)

    bev_metrics = comparator.compute_reconstruction_metrics(
        gt_npz_path=cfg.gt_npz_path(pair, category, frame_id),
        camera_npz_path=cfg.camera_npz_path(pair, category),
        cam_id=cam_id,
        image_path=image_path,
        poseA_pred=init_batch_i["poseA"].cpu(),
        poseB_pred=init_batch_i["poseB"].cpu(),
        go_A_pred=init_batch_i["goA"].cpu(), go_B_pred=init_batch_i["goB"].cpu(),
        tr_A_pred=init_batch_i["trA"].cpu(), tr_B_pred=init_batch_i["trB"].cpu(),
        betasA=init_dict["betasA"], betasB=init_dict["betasB"],
    )

    refined_metrics = comparator.compute_reconstruction_metrics(
        gt_npz_path=cfg.gt_npz_path(pair, category, frame_id),
        camera_npz_path=cfg.camera_npz_path(pair, category),
        cam_id=cam_id,
        image_path=image_path,
        poseA_pred=poseA_ref.cpu(),
        poseB_pred=poseB_ref.cpu(),
        go_A_pred=go_A, go_B_pred=go_B,
        tr_A_pred=tr_A, tr_B_pred=tr_B,
        betasA=init_dict["betasA"], betasB=init_dict["betasB"],
    )

    pcc_bev = compute_pcc(
        bm=bm,
        pose_A_gt=gt_pose_A, go_A_gt=gt_dict["goA"], tr_A_gt=gt_dict["trA"], betas_A=betas_A_t,
        pose_B_gt=gt_pose_B, go_B_gt=gt_dict["goB"], tr_B_gt=gt_dict["trB"], betas_B=betas_B_t,
        pose_A_pred=init_batch_i["poseA"].cpu(), go_A_pred=init_batch_i["goA"].cpu(), tr_A_pred=init_batch_i["trA"].cpu(),
        pose_B_pred=init_batch_i["poseB"].cpu(), go_B_pred=init_batch_i["goB"].cpu(), tr_B_pred=init_batch_i["trB"].cpu(),
        device=device,
    )

    pcc_refined = compute_pcc(
        bm=bm,
        pose_A_gt=gt_pose_A, go_A_gt=gt_dict["goA"], tr_A_gt=gt_dict["trA"], betas_A=betas_A_t,
        pose_B_gt=gt_pose_B, go_B_gt=gt_dict["goB"], tr_B_gt=gt_dict["trB"], betas_B=betas_B_t,
        pose_A_pred=poseA_ref.cpu(), go_A_pred=go_A, tr_A_pred=tr_A,
        pose_B_pred=poseB_ref.cpu(), go_B_pred=go_B, tr_B_pred=tr_B,
        device=device,
    )

    bev_metrics.update({f"pcc_{k}": v for k, v in pcc_bev.items()})
    refined_metrics.update({f"pcc_{k}": v for k, v in pcc_refined.items()})

    csv_path = os.path.join(out_dir, f"{frame_id}_metrics_lprior_{lambda_prior}.csv")
    save_metrics_csv(csv_path, frame_id, cfg.lambda_data, lambda_prior, bev_metrics, refined_metrics)
    print(f"Saved CSV to: {csv_path}")

    # Export refined OBJ
    try:
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_ref,
            poseB=poseB_ref,
            goA=go_A,
            goB=go_B,
            trA=tr_A,
            trB=tr_B,
            betasA=_torch.tensor(init_dict["betasA"]),
            betasB=_torch.tensor(init_dict["betasB"]),
            out_dir=out_dir,
            tag=f"{frame_id}_Refined_lprior{lambda_prior}",
        )
        print(f"Exported OBJ to {out_dir}")
    except Exception as e:
        print(f"Failed to export OBJ: {e}")

    # Generate full visualization suite (joints, meshes, verts overlays)
    try:
        print("\n[VIZ] Generating visualization overlays...")
        # Always apply r_x180 flip: body model always outputs Y-up, needs Y-down for BEV projection
        init_source = comparator.get_refined_source(
            init_batch_i["poseA"], init_batch_i["poseB"],
            init_batch_i["goA"], init_batch_i["goB"],
            init_batch_i["trA"], init_batch_i["trB"],
            betas_A_t, betas_B_t,
            label=f"T-Pose Init (l_prior={lambda_prior})",
            flip=True,
        )

        refined_source = comparator.get_refined_source(
            poseA_ref, poseB_ref,
            go_A, go_B,
            tr_A, tr_B,
            betas_A_t, betas_B_t,
            label=f"Refined (l_prior={lambda_prior})",
            flip=True,
        )

        hi4d_source = comparator.load_hi4d_gt(
            cfg.gt_npz_path(pair, category, frame_id),
            cfg.camera_npz_path(pair, category),
            cam_id,
            image_path,
        )

        sources = {
            "Init": init_source,
            "GT_Hi4D": hi4d_source,
            "Refined": refined_source,
        }

        # Save OBJ files for all sources
        comparator.export_sources_as_objs(
            sources,
            output_dir=os.path.join(out_dir, f"objs_{frame_id}_lprior{lambda_prior}"),
            scale_to_mm=False,
        )
        print(f"  ✓ Saved OBJ files")

        # Visualize joints on image
        joints_out = os.path.join(out_dir, f"{frame_id}_joints_lprior{lambda_prior}.jpg")
        comparator.visualize_joints(sources, image_path=image_path, output_path=joints_out)
        print(f"  ✓ Saved joints overlay: {joints_out}")

        # Render mesh on image
        meshes_out = os.path.join(out_dir, f"{frame_id}_meshes_lprior{lambda_prior}.jpg")
        comparator.render_meshes(sources, image_path=image_path, output_path=meshes_out)
        print(f"  ✓ Saved mesh overlay: {meshes_out}")

        # Visualize vertices on image
        verts_out = os.path.join(out_dir, f"{frame_id}_verts_lprior{lambda_prior}.jpg")
        comparator.visualize_verts(sources, stride=20, image_path=image_path, output_path=verts_out)
        print(f"  ✓ Saved vertices overlay: {verts_out}")

    except Exception as viz_err:
        print(f"[WARN] Visualization failed: {viz_err}")
        import traceback
        traceback.print_exc()


    print("Single refinement finished.")
