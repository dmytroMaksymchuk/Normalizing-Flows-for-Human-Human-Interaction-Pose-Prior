import math
import torch

from evaluation.utils import diag_gaussian_log_prob

@torch.no_grad()
def cinn_plausability_one_frame(model, poseA, poseB, trA, goA, trB, goB):
    z_A = model.encode_pose(poseA)
    z_B = model.encode_pose(poseB)

    if getattr(model, "target_mode", None) == "pose_only":
        target = model._pack(z_B)
        z_base, log_prob = model.flow.forward(target, c=z_A)
    else:
        d_rel, r_rel_6d = model.compute_relative_transform(
            trans_A=trA,
            rot_A=goA,
            trans_B=trB,
            rot_B=goB,
        )

        target = model._pack(z_B, d_rel, r_rel_6d)
        z_base, log_prob = model.flow.forward(target, c=z_A)

    # dim = z_base.shape[1]
    # log_pz = -0.5 * torch.sum(z_base ** 2, dim=1) - 0.5 * dim * math.log(2 * math.pi)
    # log_prob = log_pz + log_det

    print(f"CINN Log probability for the frame: {log_prob.item():.4f}")

    return log_prob.item()


@torch.no_grad()
def cinn_plausability_diagnostics_one_frame(model, poseA, poseB, trA, goA, trB, goB):
    """
    Return the flow latent and conditional base statistics for a single pair.

    Useful for comparing how far z_base is from the base-head prediction.
    """
    z_A = model.encode_pose(poseA)
    z_B = model.encode_pose(poseB)

    if getattr(model, "target_mode", None) == "pose_only":
        target = model._pack(z_B)
        z_base, log_prob = model.flow.forward(target, c=z_A)
    else:
        d_rel, r_rel_6d = model.compute_relative_transform(
            trans_A=trA,
            rot_A=goA,
            trans_B=trB,
            rot_B=goB,
        )

        target = model._pack(z_B, d_rel, r_rel_6d)
        z_base, log_prob = model.flow.forward(target, c=z_A)
    h = model.flow._cond_features(z_A)
    base_mu, base_log_sigma = model.flow._base_stats(h)
    base_sigma = torch.exp(base_log_sigma)
    delta = z_base - base_mu
    delta_std = delta / (base_sigma + 1e-8)

    return {
        "log_prob": log_prob,
        "z_base": z_base,
        "base_mu": base_mu,
        "base_log_sigma": base_log_sigma,
        "base_sigma": base_sigma,
        "delta": delta,
        "delta_std": delta_std,
    }

@torch.no_grad()
def dualhuman_plausability_one_frame(model, poseA, poseB):
    """
    Dual-Human fallback score:
    - encode conditioning poseA -> uA
    - predict [mu_B, log_sigma_B]
    - encode poseB with VPoser -> zB
    - evaluate zB under predicted diagonal Gaussian
    """
    if hasattr(model, "log_prob_pair"):
        return model.log_prob_pair(poseA, poseB).reshape(-1)

    uA, _, _ = model.encode_pose_to_u(poseA)
    uB_pred, _ = model.flow(uA)
    muB_pred, log_sigmaB_pred = torch.split(uB_pred, model.latentD, dim=-1)

    zB = model.vposer.encode(poseB).mean
    logp = diag_gaussian_log_prob(zB, muB_pred, log_sigmaB_pred)
    print(f"Dual-Human Log probability for the frame: {logp.item():.4f}")
    return logp.reshape(-1).item()
