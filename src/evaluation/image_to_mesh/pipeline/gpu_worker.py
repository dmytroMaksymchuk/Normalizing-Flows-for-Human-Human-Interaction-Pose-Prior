from queue import Empty
import os

import numpy as np
import torch

from evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.pipeline.refinement import denoise_batch_simultaneous
from evaluation.image_to_mesh.pipeline.utils import (
    load_openpose_people_from_json,
    match_openpose_people_to_ab,
    save_bev_openpose_overlay,
)
from evaluation.image_to_mesh.project_bev_image import project_points_perspective
from evaluation.image_to_mesh.utils import load_npz_as_dict
from evaluation.image_to_mesh.pipeline.initialization import create_tpose_dict, compute_avg_betas_from_dataset
from evaluation.utils import load_vposer, load_my_model

def worker(task_queue, result_queue, cfg_dict, worker_id, device_str="cuda:0", debug_mode=False):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    cfg = BEVRefineConfig(**cfg_dict)
    vp = load_vposer(cfg.vposer_dir, device)
    reaction_model = load_my_model(cfg.cinn_ckpt_path, vp, device, n_layers=cfg.cinn_n_layers, hidden_dim=cfg.cinn_hidden_dim)
    comparator = BodyReconstructionComparator(cfg)

    # Pre-compute average betas from training dataset if using t-pose mode
    avg_betas = None
    if cfg.init_mode == "tpose":
        if debug_mode:
            print(f"[Worker {worker_id}] Computing average betas from training dataset...")
        avg_betas = compute_avg_betas_from_dataset(cfg.dataset_root, num_betas=cfg.num_betas)
        if debug_mode:
            print(f"[Worker {worker_id}] Average betas computed")

    while True:
        try:
            task = task_queue.get(timeout=3)
        except Empty:
            break

        if task is None:
            break

        pair, category, cam_id, frame_id, l_prior = task
        try:
            # Load initialization dict (either BEV or t-pose)
            if cfg.init_mode == "tpose":
                # Load GT (for other data, even though we use avg betas)
                gt_dict = load_npz_as_dict(
                    cfg.gt_npz_path(pair, category, frame_id),
                    num_betas=cfg.num_betas,
                )
                # Create t-pose initialization using average training betas
                init_dict = create_tpose_dict(
                    num_betas=cfg.num_betas,
                    center_transl=cfg.tpose_center_transl,
                    avg_betas=avg_betas,
                )
            else:  # "bev" mode (default)
                init_dict = load_npz_as_dict(
                    cfg.bev_npz_path(pair, category, frame_id, cam_id),
                    num_betas=cfg.num_betas,
                )
                gt_dict = load_npz_as_dict(
                    cfg.gt_npz_path(pair, category, frame_id),
                    num_betas=cfg.num_betas,
                )

            image_path = cfg.image_path(pair, category, frame_id, cam_id)

            openpose_people = None
            openpose_json_path = None
            if cfg.use_openpose_loss:
                openpose_json_path = cfg.openpose_json_path(pair, category, frame_id, cam_id)
                if openpose_json_path is not None:
                    openpose_people = load_openpose_people_from_json(openpose_json_path)

            # BEV overlay visualization (only in BEV mode)
            if cfg.init_mode == "bev" and openpose_people:
                try:
                    h, w = comparator._image_hw(image_path)
                    bev_cam_npz_path = cfg.bev_camera_npz_path(pair, category, frame_id, cam_id)
                    bev_cam_data = np.load(bev_cam_npz_path, allow_pickle=True)
                    bev_results = bev_cam_data["results"].item() if "results" in bev_cam_data else dict(bev_cam_data)

                    bev_local = np.asarray(bev_results["joints"], dtype=np.float32)      # [B, J, 3]
                    bev_trans = np.asarray(bev_results["cam_trans"], dtype=np.float32)   # [B, 3]

                    if bev_local.ndim == 3 and bev_local.shape[0] >= 1:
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

                        out_dir = cfg.frame_out_dir(pair, category, cam_id, frame_id)
                        overlay_path = os.path.join(out_dir, f"{frame_id}_bev_openpose_overlay.jpg")
                        saved = save_bev_openpose_overlay(
                            image_path=image_path,
                            out_path=overlay_path,
                            bev_a_xy=bev_a,
                            bev_b_xy=bev_b,
                            openpose_a=op_a,
                            openpose_b=op_b,
                            conf_threshold=cfg.openpose_conf_threshold,
                        )
                        if debug_mode and saved:
                            print(f"[DEBUG] Saved BEV/OpenPose overlay: {overlay_path}")
                except Exception as overlay_err:
                    if debug_mode:
                        print(f"[WARN] Failed to save BEV/OpenPose overlay: {overlay_err}")

            poseA_ref, poseB_ref, go_A, go_B, tr_A, tr_B, vposer_A, vposer_B = denoise_batch_simultaneous(
                reaction_prior=reaction_model,
                vposer=vp,
                comparator=comparator,
                device=device,
                image_path=image_path,
                pairs=[init_dict],
                lambda_data=cfg.lambda_data,
                lambda_prior=l_prior,
                steps=cfg.steps,
                lr=cfg.lr,
                lr_go=cfg.lr_go,
                lr_tr=cfg.lr_tr,
                verbose_every=10,
                verbose=debug_mode,
                use_openpose_loss=cfg.use_openpose_loss,
                openpose_people=openpose_people,
                openpose_loss_mode=cfg.openpose_loss_mode,
                lambda_openpose=cfg.lambda_openpose,
                openpose_conf_threshold=cfg.openpose_conf_threshold,
                openpose_use_confidence_weights=cfg.openpose_use_confidence_weights,
                debug_mode=debug_mode,
            )

            results_dict = {
                "ok": True,
                "pair": pair,
                "category": category,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "lambda_prior": l_prior,
                "init": init_dict,
                "gt": gt_dict,
                "openpose_json_path": openpose_json_path,
                "poseA_ref": poseA_ref.numpy(),
                "poseB_ref": poseB_ref.numpy(),
                "go_A": go_A.numpy(),
                "go_B": go_B.numpy(),
                "tr_A": tr_A.numpy(),
                "tr_B": tr_B.numpy(),
            }
            if vposer_A is not None:
                results_dict["vposer_A"] = vposer_A.numpy()
                results_dict["vposer_B"] = vposer_B.numpy()

            result_queue.put(results_dict)

        except Exception as e:  
            import traceback
            traceback.print_exc()  
            result_queue.put({
                "ok": False,
                "pair": pair,
                "category": category,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "lambda_prior": l_prior,
                "error": repr(e),
            })