import torch

from old.data_augmentation.utils import axis_angle_to_matrix
from evaluation.utils import unpack_sample, to_batch_tensors


@torch.no_grad()
def sample_with_cinn(cinn_model, sample, n_samples: int, device: str, temperature: float = 0.5):
    batch = unpack_sample(sample)
    batch = to_batch_tensors(batch, device)

    pose_cond = batch["poseA"]
    go_cond = batch["goA"]
    tr_cond = batch["trA"]

    rot_cond = axis_angle_to_matrix(go_cond)

    pose_react_samples, d_rel_samples, R_rel_samples, log_prob = cinn_model.sample_reaction(
        pose_cond,
        trans_A=tr_cond,
        rot_A=rot_cond,
        n_samples=n_samples,
        temperature=temperature,
    )

    return {
        "pose_samples": pose_react_samples.squeeze(0).cpu(),   # [N,21,3]
        "log_prob": log_prob.squeeze(0).cpu(),
        "frame_id": batch["frame_id"],
    }

@torch.no_grad()
def sample_with_dualhuman_latent_gaussian(
    dualhuman_model,
    sample,
    n_samples: int,
    device: str,
    temperature: float = 1.0,
):
    batch = unpack_sample(sample)
    batch = to_batch_tensors(batch, device)

    pose_cond = batch["poseA"]
    tr_react_gt = batch["trB"]

    # Encode conditioning pose to uA = [muA, log_sigmaA]
    uA, _, _ = dualhuman_model.encode_pose_to_u(pose_cond)   # [1, 2D]

    # Predict reaction Gaussian stats uB_pred = [muB_pred, log_sigmaB_pred]
    uB_pred, _ = dualhuman_model.flow(uA)                    # [1, 2D]
    muB_pred, log_sigmaB_pred = torch.split(
        uB_pred, dualhuman_model.latentD, dim=-1
    )                                                        # each [1, D]

    stdB_pred = torch.exp(log_sigmaB_pred)                   # [1, D]

    # Sample z_B in latent space, not in u-space
    # Temperature scales latent noise: 0 -> deterministic around mean, 1 -> default variance.
    eps = temperature * torch.randn(n_samples, dualhuman_model.latentD, device=device)  # [N, D]
    z_samples = muB_pred.expand(n_samples, -1) + eps * stdB_pred.expand(n_samples, -1)

    # Decode latent samples with VPoser
    pose_samples = dualhuman_model.vposer.decode(z_samples)["pose_body"]   # [N, 21, 3]

    return {
        "pose_samples": pose_samples.cpu(),
        "frame_id": batch["frame_id"],
    }
