from queue import Empty

import torch

from evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.pipeline.refinement import denoise_batch_simultaneous
from evaluation.image_to_mesh.utils import load_npz_as_dict
from evaluation.utils import load_vposer, load_my_model


def worker(task_queue, result_queue, cfg_dict, worker_id, device_str="cuda:0", debug_mode=False):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    cfg = BEVRefineConfig(**cfg_dict)
    vp = load_vposer(cfg.vposer_dir, device)
    reaction_model = load_my_model(cfg.cinn_ckpt_path, vp, device, n_layers=cfg.cinn_n_layers, hidden_dim=cfg.cinn_hidden_dim)
    comparator = BodyReconstructionComparator(cfg)

    while True:
        try:
            task = task_queue.get(timeout=3)
        except Empty:
            break

        if task is None:
            break

        pair, category, cam_id, frame_id, l_prior = task
        try:
            bev_dict = load_npz_as_dict(
                cfg.bev_npz_path(pair, category, frame_id, cam_id),
                num_betas=cfg.num_betas,
            )
            gt_dict = load_npz_as_dict(
                cfg.gt_npz_path(pair, category, frame_id),
                num_betas=cfg.num_betas,
            )
            image_path = cfg.image_path(pair, category, frame_id, cam_id)

            poseA_ref, poseB_ref, go_A, go_B, tr_A, tr_B, vposer_A, vposer_B = denoise_batch_simultaneous(
                reaction_prior=reaction_model,
                vposer=vp,
                comparator=comparator,
                device=device,
                image_path=image_path,
                pairs=[bev_dict],
                lambda_data=cfg.lambda_data,
                lambda_prior=l_prior,
                steps=cfg.steps,
                lr=cfg.lr,
                lr_go=cfg.lr_go,
                lr_tr=cfg.lr_tr,
                verbose_every=50,
                debug_mode=debug_mode,
            )

            # Convert to numpy before put() to avoid Windows shared-memory
            # handle errors (error code 2 / ERROR_FILE_NOT_FOUND).
            results_dict = {
                "ok": True,
                "pair": pair,
                "category": category,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "lambda_prior": l_prior,
                "bev": bev_dict,
                "gt": gt_dict,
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

        except Exception as e:  # <-- Changed from RuntimeError
            import traceback
            traceback.print_exc()  # Forces it to print in the console
            result_queue.put({
                "ok": False,
                "pair": pair,
                "category": category,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "lambda_prior": l_prior,
                "error": repr(e),
            })