import copy

import torch
import torch.optim as optim

from evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator
from evaluation.image_to_mesh.pipeline.utils import _smplx_joints_2d_batch
from evaluation.image_to_mesh.utils import wrap_axis_angle
from evaluation.utils import to_batch_tensors


def denoise_batch_simultaneous(
        reaction_prior,
        vposer,
        comparator: BodyReconstructionComparator,
        device,
        image_path,
        pairs: list[dict],
        lambda_data,
        lambda_prior,
        steps=100,
        lr=1e-2,
        lr_go=1e-3,
        lr_tr=1e-3,
        verbose_every=10,
        num_joints: int = 22,
        fov_deg: float = 60.0,
        verbose=False,
        debug_mode=False,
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

    bm = copy.deepcopy(comparator.bm_smplx).to(device)
    H, W = comparator._image_hw(image_path)

    with torch.no_grad():
        joints2d_A_org = _smplx_joints_2d_batch(
            bm, poseA_org, goA_org, trA_org, betas_A, H, W, num_joints, fov_deg)
        joints2d_B_org = _smplx_joints_2d_batch(
            bm, poseB_org, goB_org, trB_org, betas_B, H, W, num_joints, fov_deg)

    opt = optim.Adam([
        {"params": [z_A, z_B], "lr": lr},
        {"params": [go_A, go_B], "lr": lr_go},
        {"params": [tr_A, tr_B], "lr": lr_tr},
    ])

    print(f"Refining batch of {B} pairs... lambda_data={lambda_data}, lambda_prior={lambda_prior}")

    for it in range(steps):
        opt.zero_grad()

        poseA_hat = vposer.decode(z_A)["pose_body"]
        poseB_hat = vposer.decode(z_B)["pose_body"]

        joints2d_A_hat = _smplx_joints_2d_batch(
            bm, poseA_hat, go_A, tr_A, betas_A, H, W, num_joints, fov_deg)
        joints2d_B_hat = _smplx_joints_2d_batch(
            bm, poseB_hat, go_B, tr_B, betas_B, H, W, num_joints, fov_deg)

        loss_reproj_A = torch.mean((joints2d_A_hat - joints2d_A_org) ** 2)
        loss_reproj_B = torch.mean((joints2d_B_hat - joints2d_B_org) ** 2)
        loss_data = loss_reproj_A + loss_reproj_B

        d_rel,     r_rel     = reaction_prior.compute_relative_transform(tr_A, go_A, tr_B, go_B)
        d_rel_sym, r_rel_sym = reaction_prior.compute_relative_transform(tr_B, go_B, tr_A, go_A)

        logp_B_given_A = reaction_prior.flow.log_prob(
            reaction_prior._pack(z_B, d_rel, r_rel), c=z_A)
        logp_A_given_B = reaction_prior.flow.log_prob(
            reaction_prior._pack(z_A, d_rel_sym, r_rel_sym), c=z_B)

        loss_prior = -0.5 * (logp_B_given_A.mean() + logp_A_given_B.mean())
        loss = lambda_data * loss_data + lambda_prior * loss_prior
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
                  f"L_tot={loss.item():.4f}  "
                  f"L_data={loss_data.item():.4f}  "
                  f"L_reproj_A={loss_reproj_A.item():.4f}  "
                  f"L_reproj_B={loss_reproj_B.item():.4f}  "
                  f"L_prior={loss_prior.item():.4f}")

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