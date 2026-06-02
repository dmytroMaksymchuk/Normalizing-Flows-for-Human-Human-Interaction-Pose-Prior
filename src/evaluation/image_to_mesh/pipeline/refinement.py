import copy
import math

import numpy as np
import torch
import torch.optim as optim

from evaluation.image_to_mesh.pipeline.comparator import BodyReconstructionComparator
from evaluation.image_to_mesh.pipeline.utils import (
    DEFAULT_BODY25_TO_SMPLX22,
    _smplx_joints_2d_batch,
    match_openpose_people_to_ab,
    openpose_joint_loss,
)
from evaluation.image_to_mesh.lib.body_model import wrap_axis_angle
from evaluation.utils import to_batch_tensors


def compute_lambda_prior_schedule(
    it: int,
    steps: int,
    lambda_prior_base: float,
    schedule_type: str = "constant",
    final_ratio: float = 0.2,
    plateau_steps: int = 600,
    lambda_prior_min: float | None = None,
) -> float:
    """
    Compute lambda_prior multiplier for a given iteration.
    
    Args:
        it: current iteration (0 to steps-1)
        steps: total optimization steps
        lambda_prior_base: initial lambda_prior value
        schedule_type: "constant", "cosine", or "two_stage_cosine"
        final_ratio: multiplier at the end (e.g., 0.2 means 20% of initial)
        plateau_steps: for two_stage_cosine, number of steps to hold full strength
        lambda_prior_min: optional absolute minimum value (None = no clamp)
    
    Returns:
        lambda_prior_t: scaled lambda_prior for this iteration
    """
    if schedule_type == "constant":
        multiplier = 1.0
    elif schedule_type == "cosine":
        # Standard cosine annealing from 1 to final_ratio
        p = min(1.0, it / max(1, steps - 1))  # progress [0, 1]
        r = final_ratio
        multiplier = r + 0.5 * (1.0 - r) * (1.0 + math.cos(math.pi * p))
    elif schedule_type == "two_stage_cosine":
        # Constant for first plateau_steps, then cosine decay
        if it < plateau_steps:
            multiplier = 1.0
        else:
            remaining_steps = max(1, steps - plateau_steps - 1)
            progress_in_decay = (it - plateau_steps) / remaining_steps
            p = min(1.0, progress_in_decay)
            r = final_ratio
            multiplier = r + 0.5 * (1.0 - r) * (1.0 + math.cos(math.pi * p))
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}")
    
    lambda_prior_t = lambda_prior_base * multiplier
    
    if lambda_prior_min is not None:
        lambda_prior_t = max(lambda_prior_min, lambda_prior_t)
    
    return lambda_prior_t

def _estimate_yaw_from_openpose_person(person: dict, conf_threshold: float = 0.3) -> float | None:
    """
    Estimate body yaw (rotation around vertical axis) from 2D shoulder positions.
    
    OpenPose COCO format: right shoulder is index 2, left shoulder is index 5.
    The angle between shoulders in 2D image gives us information about body facing direction.
    
    Args:
        person: OpenPose detection dict with 'xy' and optionally 'conf' tensors
        conf_threshold: Minimum confidence to accept shoulder detection
    
    Returns:
        yaw: Rotation angle in radians around the primary vertical axis, or None if insufficient data
    """
    if 'xy' not in person:
        return None
    
    RIGHT_SHOULDER = 2
    LEFT_SHOULDER = 5
    
    xy = person['xy']
    if hasattr(xy, 'numpy'):
        xy = xy.numpy()
    xy = np.asarray(xy, dtype=np.float32)

    conf = person.get('conf', None)
    if conf is not None:
        if hasattr(conf, 'numpy'):
            conf = conf.numpy()
        conf = np.asarray(conf, dtype=np.float32)
    else:
        conf = None

    r_shou = xy[RIGHT_SHOULDER]  # shape (2,)
    l_shou = xy[LEFT_SHOULDER]   # shape (2,)

    shoulder_vec = r_shou - l_shou
    norm = np.linalg.norm(shoulder_vec)
    if norm < 1e-4:
        # Shoulders too close / unreliable
        return None

    yaw = np.arctan2(shoulder_vec[1], shoulder_vec[0])


    # Candidate facial points (BODY_25): nose=0, reye=14, leye=15, neck=1
    FACE_IDX = [0, 14, 15]
    NECK = 1

    def get_pt(idx):
        if idx < 0 or idx >= xy.shape[0]:
            return None, None
        pt = xy[idx]
        c = None
        if conf is not None and idx < conf.shape[0]:
            c = float(conf[idx])
        return pt, c

    face_pt = None
    face_conf = None
    # Prefer nose, then eyes, then neck
    for idx in FACE_IDX:
        pt, c = get_pt(idx)
        if pt is None:
            continue
        if c is None or c >= conf_threshold:
            face_pt = pt
            face_conf = c
            break

    if face_pt is None:
        # fallback to neck if available and confident
        pt, c = get_pt(NECK)
        if pt is not None and (c is None or c >= conf_threshold):
            face_pt = pt
            face_conf = c

    if face_pt is None:
        # No reliable facial/neck point; cannot robustly decide front/back
        return float(yaw)

    mid_sh = 0.5 * (r_shou + l_shou)

    # Front vector in image space: rotate shoulder_vec by -90 degrees
    front_vec = np.array([shoulder_vec[1], -shoulder_vec[0]], dtype=np.float32)

    dot = float(np.dot(face_pt - mid_sh, front_vec))

    if dot >= 0:
        chosen = yaw
    else:
        chosen = yaw + math.pi

    # Normalize to [-pi, pi]
    chosen = float(math.atan2(math.sin(chosen), math.cos(chosen)))

    return chosen

def denoise_batch_simultaneous(
        reaction_prior,
        vposer,
        comparator: BodyReconstructionComparator,
        device,
        image_path,
        pairs: list[dict],
        lambda_data,
        lambda_prior,
        lambda_vposer: float = 1e-2,
        lambda_betas: float = 1e-3,
        steps=100,
        lr=1e-2,
        lr_go=1e-2,
        lr_tr=1e-2,
        lr_betas: float = 1e-3,
        verbose_every=10,
        num_joints: int = 22,
        fov_deg: float = 60.0,
        use_openpose_loss: bool = False,
        openpose_people: list[dict[str, torch.Tensor]] | None = None,
        openpose_joint_pairs: tuple[tuple[int, int], ...] = DEFAULT_BODY25_TO_SMPLX22,
        openpose_loss_mode: str = "aux",
        lambda_openpose: float = 1.0,
        openpose_conf_threshold: float = 0.2,
        openpose_use_confidence_weights: bool = True,
        verbose=False,
        debug_mode=False,
        lambda_prior_schedule: str = "constant",
        lambda_prior_final_ratio: float = 0.2,
        lambda_prior_plateau_steps: int = 600,
        lambda_prior_min: float | None = None,
        ):
    B = len(pairs)
    reaction_prior.eval()
    vposer.eval()

    batches = [to_batch_tensors(p, device) for p in pairs]

    poseA_org = torch.cat([b["poseA"] for b in batches], dim=0)
    poseA_org = wrap_axis_angle(poseA_org)
    poseB_org = torch.cat([b["poseB"] for b in batches], dim=0)
    poseB_org = wrap_axis_angle(poseB_org)

    goA_org   = torch.cat([b["goA"]   for b in batches], dim=0)
    goB_org   = torch.cat([b["goB"]   for b in batches], dim=0)
    trA_org   = torch.cat([b["trA"]   for b in batches], dim=0)
    trB_org   = torch.cat([b["trB"]   for b in batches], dim=0)
    betas_A   = torch.cat([b["betasA"] for b in batches], dim=0)
    betas_B   = torch.cat([b["betasB"] for b in batches], dim=0)

    with torch.no_grad():
        z_A = reaction_prior.encode_pose(poseA_org).clone().detach().requires_grad_(True)
        z_B = reaction_prior.encode_pose(poseB_org).clone().detach().requires_grad_(True)

    if debug_mode:
        vposer_only_A = vposer.decode(z_A)["pose_body"].detach().cpu()
        vposer_only_B = vposer.decode(z_B)["pose_body"].detach().cpu()
    else:
        vposer_only_A = None
        vposer_only_B = None

    go_A = goA_org.clone().requires_grad_(True)
    go_B = goB_org.clone().requires_grad_(True)
    tr_A = trA_org.clone().requires_grad_(True)
    tr_B = trB_org.clone().requires_grad_(True)
    betas_A_opt = betas_A.clone().requires_grad_(True)
    betas_B_opt = betas_B.clone().requires_grad_(True)

    bm = copy.deepcopy(comparator.bm_smplx).to(device)
    H, W = comparator._image_hw(image_path)

    with torch.no_grad():
        joints2d_A_org = _smplx_joints_2d_batch(
            bm, poseA_org, goA_org, trA_org, betas_A, H, W, num_joints, fov_deg)
        joints2d_B_org = _smplx_joints_2d_batch(
            bm, poseB_org, goB_org, trB_org, betas_B, H, W, num_joints, fov_deg)

    target_openpose_A = None
    target_openpose_B = None
    use_openpose_this_batch = False

    if use_openpose_loss:
        if B != 1:
            print("[WARN] OpenPose loss is currently enabled for B=1 batches only; falling back for this batch.")
        elif openpose_people:
            target_openpose_A, target_openpose_B = match_openpose_people_to_ab(
                joints2d_a=joints2d_A_org[0].detach().cpu(),
                joints2d_b=joints2d_B_org[0].detach().cpu(),
                people=openpose_people,
                joint_pairs=openpose_joint_pairs,
                conf_threshold=openpose_conf_threshold,
            )
            use_openpose_this_batch = (target_openpose_A is not None) or (target_openpose_B is not None)

        if not use_openpose_this_batch:
            print("[WARN] OpenPose enabled but no valid matched detections found; using original reprojection target.")

    # Improve global_orient initialization from detected shoulder direction
    if use_openpose_this_batch:
        if target_openpose_A is not None:
            yaw_a = _estimate_yaw_from_openpose_person(target_openpose_A)
            if yaw_a is not None:
                go_a_improved = torch.from_numpy(np.array([0.0, 0.0, yaw_a], dtype=np.float32)).to(goA_org.device)
                goA_org[0] = go_a_improved
                go_A.data = goA_org.clone()  # Update with full batch tensor
                if verbose:
                    print(f"[Init] Improved goA from OpenPose: yaw={yaw_a:.3f} rad ({np.degrees(yaw_a):.1f}°)")
        
        if target_openpose_B is not None:
            yaw_b = _estimate_yaw_from_openpose_person(target_openpose_B)
            if yaw_b is not None:
                go_b_improved = torch.from_numpy(np.array([0.0, 0.0, yaw_b], dtype=np.float32)).to(goB_org.device)
                goB_org[0] = go_b_improved
                go_B.data = goB_org.clone()  # Update with full batch tensor
                if verbose:
                    print(f"[Init] Improved goB from OpenPose: yaw={yaw_b:.3f} rad ({np.degrees(yaw_b):.1f}°)")
        
        # Recompute 2D targets with improved orientations
        with torch.no_grad():
            joints2d_A_org = _smplx_joints_2d_batch(
                bm, poseA_org, goA_org, trA_org, betas_A, H, W, num_joints, fov_deg)
            joints2d_B_org = _smplx_joints_2d_batch(
                bm, poseB_org, goB_org, trB_org, betas_B, H, W, num_joints, fov_deg)

    # No multi-start warmup: rely on OpenPose yaw estimation (0 vs 180°) for initial orientation

    opt = optim.Adam([
        {"params": [z_A, z_B], "lr": lr},
        {"params": [go_A, go_B], "lr": lr_go},
        {"params": [tr_A, tr_B], "lr": lr_tr},
        {"params": [betas_A_opt, betas_B_opt], "lr": lr_betas},
    ])

    print(f"Refining batch of {B} pairs... lambda_data={lambda_data}, lambda_prior={lambda_prior}")

    for it in range(steps):
        opt.zero_grad()

        poseA_hat = vposer.decode(z_A)["pose_body"]
        poseB_hat = vposer.decode(z_B)["pose_body"]

        joints2d_A_hat = _smplx_joints_2d_batch(
            bm, poseA_hat, go_A, tr_A, betas_A_opt, H, W, num_joints, fov_deg)
        joints2d_B_hat = _smplx_joints_2d_batch(
            bm, poseB_hat, go_B, tr_B, betas_B_opt, H, W, num_joints, fov_deg)

        loss_reproj_A = torch.mean((joints2d_A_hat - joints2d_A_org) ** 2)
        loss_reproj_B = torch.mean((joints2d_B_hat - joints2d_B_org) ** 2)
        loss_data = loss_reproj_A + loss_reproj_B

        loss_openpose_A = None
        loss_openpose_B = None
        if use_openpose_this_batch:
            loss_openpose_A = openpose_joint_loss(
                pred_joints2d=joints2d_A_hat[0],
                target_person=target_openpose_A,
                joint_pairs=openpose_joint_pairs,
                conf_threshold=openpose_conf_threshold,
                use_confidence_weights=openpose_use_confidence_weights,
            )
            loss_openpose_B = openpose_joint_loss(
                pred_joints2d=joints2d_B_hat[0],
                target_person=target_openpose_B,
                joint_pairs=openpose_joint_pairs,
                conf_threshold=openpose_conf_threshold,
                use_confidence_weights=openpose_use_confidence_weights,
            )

            openpose_terms = []
            if loss_openpose_A is not None:
                openpose_terms.append(loss_openpose_A)
            if loss_openpose_B is not None:
                openpose_terms.append(loss_openpose_B)

            if openpose_terms:
                loss_openpose = torch.stack(openpose_terms).mean()
                if openpose_loss_mode == "replace":
                    loss_data = loss_openpose
                else:
                    loss_data = loss_data + lambda_openpose * loss_openpose


        if lambda_prior > 0:
            if getattr(reaction_prior, "target_mode", None) == "pose_only":
                logp_B_given_A = reaction_prior.flow.log_prob(
                    reaction_prior._pack(z_B), c=z_A
                )
                logp_A_given_B = reaction_prior.flow.log_prob(
                    reaction_prior._pack(z_A), c=z_B
                )
            else:
                d_rel,     r_rel     = reaction_prior.compute_relative_transform(tr_A, go_A, tr_B, go_B)
                d_rel_sym, r_rel_sym = reaction_prior.compute_relative_transform(tr_B, go_B, tr_A, go_A)

                logp_B_given_A = reaction_prior.flow.log_prob(
                    reaction_prior._pack(z_B, d_rel, r_rel), c=z_A)
                logp_A_given_B = reaction_prior.flow.log_prob(
                    reaction_prior._pack(z_A, d_rel_sym, r_rel_sym), c=z_B)

            loss_prior = -0.5 * (logp_B_given_A.mean() + logp_A_given_B.mean())
        else:
            loss_prior = torch.tensor(0.0, device=poseA_org.device)
        
        # VPoser latent regularization: encourages poses close to the mean (zero in latent space)
        loss_vposer = lambda_vposer * (z_A.pow(2).sum() + z_B.pow(2).sum())
        
        # Beta (body shape) regularization: encourages mean body shape
        loss_betas = lambda_betas * (betas_A_opt.pow(2).sum() + betas_B_opt.pow(2).sum())
        
        # Compute scheduled lambda_prior for this iteration
        lambda_prior_t = compute_lambda_prior_schedule(
            it=it,
            steps=steps,
            lambda_prior_base=lambda_prior,
            schedule_type=lambda_prior_schedule,
            final_ratio=lambda_prior_final_ratio,
            plateau_steps=lambda_prior_plateau_steps,
            lambda_prior_min=lambda_prior_min,
        )
        
        loss = lambda_data * loss_data + lambda_prior_t * loss_prior + loss_vposer + loss_betas
        loss.backward()

        if verbose and it == 0:
            print("\n--- Gradient Sanity Check (Step 0) ---")
            for name, param in [("z_A", z_A), ("z_B", z_B),
                                 ("go_A", go_A), ("go_B", go_B),
                                 ("tr_A", tr_A), ("tr_B", tr_B)]:
                g = param.grad
                if g is not None:
                    print(f"  {name}: mean={g.mean():.2e}  "
                          f"max={g.abs().max():.2e}  norm={g.norm():.2e}")
                else:
                    print(f"  {name}: grad is None!")
            print("--------------------------------------\n")

        opt.step()

        if verbose and verbose_every and (it % verbose_every == 0 or it == steps - 1):
            print(f"Step {it + 1:03d}/{steps} | "
                  f"lp_t={lambda_prior_t:.4f}  "
                  f"L_tot={loss.item():.4f}  "
                  f"L_data={loss_data.item():.4f}  "
                  f"L_reproj_A={loss_reproj_A.item():.4f}  "
                  f"L_reproj_B={loss_reproj_B.item():.4f}  "
                  f"L_openpose_A={(loss_openpose_A.item() if loss_openpose_A is not None else float('nan')):.4f}  "
                  f"L_openpose_B={(loss_openpose_B.item() if loss_openpose_B is not None else float('nan')):.4f}  "
                  f"L_prior={loss_prior.item():.4f}  "
                  f"L_vposer={loss_vposer.item():.4f}  "
                  f"L_betas={loss_betas.item():.4f}")

    with torch.no_grad():
        poseA_refined = vposer.decode(z_A)["pose_body"]
        poseB_refined = vposer.decode(z_B)["pose_body"]

    return (
        poseA_refined.detach().cpu(),
        poseB_refined.detach().cpu(),
        go_A.detach().cpu(),
        go_B.detach().cpu(),
        tr_A.detach().cpu(),
        tr_B.detach().cpu(),
        vposer_only_A,
        vposer_only_B,
    )