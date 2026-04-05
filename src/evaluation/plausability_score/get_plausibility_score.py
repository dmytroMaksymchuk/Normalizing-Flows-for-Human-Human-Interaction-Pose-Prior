import math
import torch

from evaluation.utils import diag_gaussian_log_prob

@torch.no_grad()
def cinn_plausability_one_frame(model, poseA, poseB, trA, goA, trB, goB):
    z_A = model.encode_pose(poseA)
    z_B = model.encode_pose(poseB)

    d_rel, r_rel_6d = model.compute_relative_transform(
        trans_A=trA,
        rot_A=goA,
        trans_B=trB,
        rot_B=goB,
    )

    target = model._pack(z_B, d_rel, r_rel_6d)
    z_base, log_det = model.flow.forward(target, c=z_A)

    dim = z_base.shape[1]
    log_pz = -0.5 * torch.sum(z_base ** 2, dim=1) - 0.5 * dim * math.log(2 * math.pi)
    log_prob = log_pz + log_det

    print(f"CINN Log probability for the frame: {log_prob.item():.4f}")

    return log_prob.item()
    # print("---- raw inputs ----")
    # print("goA:", goA[0].detach().cpu())
    # print("goB:", goB[0].detach().cpu())
    # print("trA:", trA[0].detach().cpu())
    # print("trB:", trB[0].detach().cpu())
    #
    # print("\n---- encoded ----")
    # print("z_A shape:", tuple(z_A.shape))
    # print("z_B shape:", tuple(z_B.shape))
    # print("||z_A||:", torch.norm(z_A, dim=1).item())
    # print("||z_B||:", torch.norm(z_B, dim=1).item())
    #
    # print("\n---- relative transform ----")
    # print("d_rel:", d_rel[0].detach().cpu())
    # print("||d_rel||:", torch.norm(d_rel, dim=1).item())
    # print("r_rel_6d:", r_rel_6d[0].detach().cpu())
    # print("||r_rel_6d||:", torch.norm(r_rel_6d, dim=1).item())
    #
    # print("\n---- flow ----")
    # print("target shape:", tuple(target.shape))
    # print("z_base shape:", tuple(z_base.shape))
    # print("||z_base||^2:", torch.sum(z_base ** 2, dim=1).item())
    # print("log_pz:", log_pz.item())
    # print("log_det:", log_det.item())
    # print("log_prob (manual):", log_prob.item())
    # print("log_prob (flow.log_prob):", log_prob_direct.item())
    # print("abs diff:", (log_prob - log_prob_direct).abs().item())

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
