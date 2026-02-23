import numpy as np
import torch
from torch import optim

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.cinn_prior import ReactionPrior
from src.utils.utils import export_single_pair_obj
from src.trying.INN.sample_test_cINN import build_test_dataloaders


def denoise_pair_simultaneous(
        reaction_prior,  # your ReactionPrior (cINN)
        vposer,  # frozen VPoser
        poseA_noisy,  # [B,21,3] simulated BEV output for person A
        poseB_noisy,  # [B,21,3] simulated BEV output for person B
        lambda_data=1.0,
        lambda_prior=1e-2,
        steps=100,
        lr=1e-2,
        grad_clip=1.0,
        z_reg=0.01,  # L2 regularization to keep latents reasonable
        verbose_every=10,
):
    """
    Refine BOTH poses simultaneously by minimizing:
      Loss = Data_Term(A) + Data_Term(B) + Prior(A, B)
    """
    device = poseA_noisy.device
    reaction_prior.eval()
    vposer.eval()

    # Initialize latents from the noisy observations
    with torch.no_grad():
        z_A_init = reaction_prior.encode_pose(poseA_noisy)
        z_B_init = reaction_prior.encode_pose(poseB_noisy)

    # We optimize BOTH latent codes
    z_A = z_A_init.clone().detach().requires_grad_(True)
    z_B = z_B_init.clone().detach().requires_grad_(True)

    opt = optim.Adam([z_A, z_B], lr=lr)

    print(f"Refining pair... lambda_data={lambda_data}, lambda_prior={lambda_prior}")

    for it in range(steps):
        opt.zero_grad()

        # 1. Decode current latents to poses
        poseA_hat = vposer.decode(z_A)["pose_body"]  # [B, 21, 3]
        poseB_hat = vposer.decode(z_B)["pose_body"]  # [B, 21, 3]

        # 2. Data terms
        loss_data_A = torch.mean((poseA_hat - poseA_noisy) ** 2)
        loss_data_B = torch.mean((poseB_hat - poseB_noisy) ** 2)
        loss_data = loss_data_A + loss_data_B

        # 3. Prior term: Mutual conditional log-likelihood
        logp_B_given_A = reaction_prior.flow.log_prob(z_B, c=z_A)  # [B]
        logp_A_given_B = reaction_prior.flow.log_prob(z_A, c=z_B)  # [B]

        # Combine: maximizing sum of log probs = minimizing NLL
        loss_prior = -0.5 * (logp_B_given_A.mean() + logp_A_given_B.mean())

        # 4. Regularization
        loss_zreg = torch.mean(z_A ** 2) + torch.mean(z_B ** 2)

        # Total Loss
        loss = lambda_data * loss_data + lambda_prior * loss_prior + z_reg * loss_zreg

        loss.backward()

        # --- GRADIENT TRACKING START ---
        if it == 0:
            print("\n--- Gradient Sanity Check (Step 0) ---")
            for name, param in [('z_A', z_A), ('z_B', z_B)]:
                if param.grad is not None:
                    g = param.grad.data
                    print(f"{name} grad: Mean={g.mean().item():.2e} | "
                          f"Max={g.abs().max().item():.2e} | "
                          f"Norm={g.norm().item():.2e}")
                else:
                    print(f"{name} grad is None!")
            print("--------------------------------------\n")
        # --- GRADIENT TRACKING END ---

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_([z_A, z_B], grad_clip)

        opt.step()

        if verbose_every and (it % verbose_every == 0 or it == steps - 1):
            print(
                f"Step {it + 1:03d}/{steps} | "
                f"L_tot: {loss.item():.4f} | "
                f"L_data: {loss_data.item():.4f} | "
                f"L_prior: {loss_prior.item():.4f} | "
            )

    # Decode final refined poses
    with torch.no_grad():
        poseA_refined = vposer.decode(z_A)["pose_body"]
        poseB_refined = vposer.decode(z_B)["pose_body"]

    return poseA_refined, poseB_refined


def add_joint_noise_axis_angle(
        pose_body,
        joint_ids,
        std=0.1,
        per_joint_std=None,
        seed=None,
):
    pose_noisy = pose_body.clone()
    if seed is not None:
        g = torch.Generator(device=pose_body.device).manual_seed(seed)
        randn = lambda shape: torch.randn(shape, device=pose_body.device, generator=g)
    else:
        randn = lambda shape: torch.randn(shape, device=pose_body.device)

    B, J, C = pose_body.shape
    if per_joint_std is None:
        noise = std * randn((B, len(joint_ids), 3))
        pose_noisy[:, joint_ids, :] += noise
    else:
        # If needed, can pass specific per-joint noise levels here
        pass  # simplified for brevity

    return pose_noisy


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Paths
    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    cinn_ckpt_path = r"../../train/output/trained_models/cinn_best.pt"
    out_vis_dir = r"../output/BEV_refine_simultaneous"

    # Load Models
    vp, _ = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)
    latentD = int(vp.latentD)

    cinn_reaction_model = ReactionPrior(
        vposer=vp,
        latentD=latentD,
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    state = torch.load(cinn_ckpt_path, map_location=device)
    cinn_reaction_model.load_state_dict(state)
    cinn_reaction_model.eval()

    bm = BodyModel(bm_fname=smplx_npz, num_betas=16).to("cpu")

    # Data
    full_ds, _, _ = build_test_dataloaders(
        hi4d_root=hi4d_root,
        batch_size=1,
        test_ratio=0.1,
        val_ratio=0.1,
    )

    pair_path = "D:/Hi4D_fixed/pair15/backhug15/smplx_npz/000057.npz"
    dual_smplx = full_ds.load_sample(pair_path)

    # Prepare Batch [1, 21, 3]
    poseA = dual_smplx.poseA.unsqueeze(0).to(device)
    poseB = dual_smplx.poseB.unsqueeze(0).to(device)

    # Metadata for export
    meta = {
        'goA': dual_smplx.goA.to("cpu"), 'goB': dual_smplx.goB.to("cpu"),
        'trA': dual_smplx.trA.unsqueeze(0).to("cpu"), 'trB': dual_smplx.trB.unsqueeze(0).to("cpu"),
        'betasA': dual_smplx.betasA.unsqueeze(0).to("cpu"), 'betasB': dual_smplx.betasB.unsqueeze(0).to("cpu")
    }

    # 1. Export GT
    frame_id = dual_smplx.frame_id.replace("/", "_")
    export_single_pair_obj(
        bm=bm,
        poseA=poseA.cpu(), poseB=poseB.cpu(),
        out_dir=out_vis_dir,
        tag=f"frame{frame_id}_0_GT",
        **meta
    )


    poseA_noisy = add_joint_noise_axis_angle(poseA, list(range(21)), std=0.1, seed=98)
    poseB_noisy = add_joint_noise_axis_angle(poseB, list(range(21)), std=0.1, seed=678)

    export_single_pair_obj(
        bm=bm,
        poseA=poseA_noisy.cpu(), poseB=poseB_noisy.cpu(),
        out_dir=out_vis_dir,
        tag=f"frame{frame_id}_1_NoisyInput",
        **meta
    )

    # Export Only Vposer encode and decode (no cINN refinement) to see how much it changes
    with torch.no_grad():
        poseA_vp = vp.decode(vp.encode(poseA_noisy).mean)["pose_body"]
        poseB_vp = vp.decode(vp.encode(poseB_noisy).mean)["pose_body"]

    export_single_pair_obj(
        bm=bm,
        poseA=poseA_vp.cpu(), poseB=poseB_vp.cpu(),
        out_dir=out_vis_dir,
        tag=f"frame{frame_id}_VPoserOnly",
        **meta
    )

    # Refine both poses simultaneously
    lambda_priors = [1e-2, 0.1, 1.0, 2.0]
    lambda_data = 1000.0

    for l_prior in lambda_priors:
        print(f"\n--- Running Refinement with lambda_prior={l_prior} ---")

        refinedA, refinedB = denoise_pair_simultaneous(
            reaction_prior=cinn_reaction_model,
            vposer=vp,
            poseA_noisy=poseA_noisy,
            poseB_noisy=poseB_noisy,
            lambda_data=lambda_data,
            lambda_prior=l_prior,
            steps=100,
            lr=1e-3
        )

        export_single_pair_obj(
            bm=bm,
            poseA=refinedA.cpu(), poseB=refinedB.cpu(),
            out_dir=out_vis_dir,
            tag=f"frame{frame_id}_2_Refined_Lprior{l_prior}",
            **meta
        )


if __name__ == "__main__":
    main()
