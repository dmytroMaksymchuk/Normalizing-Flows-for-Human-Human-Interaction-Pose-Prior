import torch
from torch import optim

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.reaction_prior import ReactionPrior
from models.INN_dualhuman.reaction_prior_inn import ReactionPrior as ReactionPriorINN
from src.utils.utils import export_single_pair_obj
from src.trying.INN.sample_test_cINN import build_test_dataloaders


def denoise_poseB_with_dualhuman(reaction_model, vposer, poseA, poseB_noisy, lambda_data = 1.0, lambda_prior = 0.1, steps=20):
    with torch.no_grad():
        q_z_A_init = vposer.encode(poseA)
        q_z_B_init = vposer.encode(poseB_noisy)

        log_sigma_A_init = torch.log(q_z_A_init.scale + 1e-6)
        log_sigma_B_init = torch.log(q_z_B_init.scale + 1e-6)

        z_A_init = torch.cat([q_z_A_init.mean, log_sigma_A_init], dim=-1)
        z_B_init = torch.cat([q_z_B_init.mean, log_sigma_B_init], dim=-1)

    # Make latents optimizable
    z_A = z_A_init.clone().detach().requires_grad_(False)
    z_B = z_B_init.clone().detach().requires_grad_(True)

    optimizer = optim.Adam([z_B], lr=1e-2)

    latentD = vposer.latentD

    for i in range(steps):
        optimizer.zero_grad()

        # Split back into mean and log_sigma
        mu_B = z_B[..., :latentD]

        # Decode using mean (deterministic)
        poseB_hat = vposer.decode(mu_B)['pose_body']

        # Data term
        loss_data = torch.mean((poseB_hat - poseB_noisy) ** 2)

        # Prior term: flow returns (output, log_det_jacobian)
        z_B_predicted, _ = reaction_model.flow(z_A)  # Unpack tuple, ignore log_det
        loss_prior_forward = torch.mean((z_B_predicted - z_B) ** 2)

        # Total loss
        loss = lambda_data * loss_data + lambda_prior * loss_prior_forward

        loss.backward()
        optimizer.step()

        if i % 5 == 0 or i == steps - 1:
            print(f"Step {i + 1}/{steps}: Total={loss.item():.4f}, "
                  f"Data={loss_data.item():.4f}, "
                  f"Forward={loss_prior_forward.item():.4f}, "
                    )

    # Decode final cleaned poses using the optimized mean
    with torch.no_grad():
        mu_B_final = z_B[..., :latentD]
        pose_B_clean = vposer.decode(mu_B_final)['pose_body']

    return pose_B_clean

def denoise_poseB_with_cinn_prior(
    reaction_prior,        # your ReactionPrior (the cINN version)
    vposer,                # frozen VPoser (same instance as in reaction_prior)
    poseA,                 # [B,21,3] clean-ish condition (kept fixed)
    poseB_noisy,           # [B,21,3] noisy observation
    lambda_data=1.0,
    lambda_prior=1e-2,
    steps=80,
    lr=1e-2,
    grad_clip=1.0,
    z_reg=0.0,             # optional L2 regularizer on z_B
    verbose_every=10,
):
    """
    Minimize energy:
      E(z_B) = lambda_data * || decode(z_B) - poseB_noisy ||^2
             + lambda_prior * ( -log p(z_B | z_A) )

    where p(z_B|z_A) is your conditional RealNVP inside reaction_prior.flow.
    """
    device = poseA.device
    reaction_prior.eval()
    vposer.eval()

    with torch.no_grad():
        z_A = reaction_prior.encode_pose(poseA)
        z_B0 = reaction_prior.encode_pose(poseB_noisy)

    # Optimize z_B only
    z_B = z_B0.clone().detach().requires_grad_(True)
    opt = optim.Adam([z_B], lr=lr)

    for it in range(steps):
        opt.zero_grad()

        # Decode current z_B to pose
        poseB_hat = vposer.decode(z_B)["pose_body"]      # [B,21,3]

        # Data term in pose space
        loss_data = torch.mean((poseB_hat - poseB_noisy) ** 2)

        # Prior term: NLL under conditional flow p(z_B | z_A)
        # reaction_prior.flow.log_prob returns log p(z_B | z_A) via change-of-variables. [web:32]
        logp = reaction_prior.flow.log_prob(z_B, c=z_A)  # [B]
        loss_prior = (-logp).mean()

        # Optional: keep z_B from drifting too far (sometimes helps optimization)
        loss_zreg = torch.mean((z_B - z_B0) ** 2) if z_reg > 0 else torch.zeros((), device=device)

        loss = lambda_data * loss_data + lambda_prior * loss_prior + z_reg * loss_zreg
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_([z_B], grad_clip)

        opt.step()

        if verbose_every and (it % verbose_every == 0 or it == steps - 1):
            print(
                f"Step {it+1:03d}/{steps}  "
                f"total={loss.item():.4f}  data={loss_data.item():.4f}  priorNLL={loss_prior.item():.4f}"
                + (f"  zreg={loss_zreg.item():.4f}" if z_reg > 0 else "")
            )

    with torch.no_grad():
        poseB_clean = vposer.decode(z_B)["pose_body"]

    return poseB_clean

def add_joint_noise_axis_angle(
    pose_body,                 # [B,21,3]
    joint_ids,                 # list[int] joints to corrupt
    std=0.1,                   # radians-ish scale in axis-angle space
    per_joint_std=None,        # optional [21] tensor/std list
    seed=None,
):
    pose_noisy = pose_body.clone()

    if seed is not None:
        g = torch.Generator(device=pose_body.device).manual_seed(seed)
        randn = lambda shape: torch.randn(shape, device=pose_body.device, generator=g)
    else:
        randn = lambda shape: torch.randn(shape, device=pose_body.device)

    B, J, C = pose_body.shape
    assert J == 21 and C == 3

    if per_joint_std is None:
        noise = std * randn((B, len(joint_ids), 3))
        pose_noisy[:, joint_ids, :] += noise
    else:
        pj = torch.as_tensor(per_joint_std, device=pose_body.device, dtype=pose_body.dtype)  # [21]
        pj = pj.view(1, 21, 1)  # broadcast
        noise = randn((B, 21, 3)) * pj
        # apply only to selected joints
        mask = torch.zeros((1, 21, 1), device=pose_body.device, dtype=pose_body.dtype)
        mask[:, joint_ids, :] = 1.0
        pose_noisy = pose_noisy + noise * mask

    return pose_noisy

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    ckpt_path = r"../../train/output/trained_models/dual_human_best.pt"
    out_vis_dir = r"../output/inn_optimize_denoise_obj"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    latentD = int(vp.latentD)

    dualhuman_reaction_model = ReactionPrior(
        vposer=vp,
        latentD=latentD,
        hidden_dim=256,
        n_layers=8,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    dualhuman_reaction_model.load_state_dict(state)
    dualhuman_reaction_model.eval()

    cinn_reaction_model = ReactionPriorINN(
        vposer=vp,
        latentD=latentD,
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    cinn_ckpt_path = r"../../train/output/trained_models/cinn_best.pt"
    state = torch.load(cinn_ckpt_path, map_location=device)
    cinn_reaction_model.load_state_dict(state)
    cinn_reaction_model.eval()

    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    full_ds, test_ds, test_dl = build_test_dataloaders(
        hi4d_root=hi4d_root,
        batch_size=1,
        test_ratio=0.1,
        val_ratio=0.1,
    )


    test_index = 60
    poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = full_ds[test_index]

    # put tensors in batch form
    poseA = poseA.unsqueeze(0).to(device)  # [1,21,3]
    poseB = poseB.unsqueeze(0).to(device)

    goA = goA.unsqueeze(0).to("cpu")
    goB = goB.unsqueeze(0).to("cpu")
    trA = trA.unsqueeze(0).to("cpu")
    trB = trB.unsqueeze(0).to("cpu")
    betasA = betasA.unsqueeze(0).to("cpu")
    betasB = betasB.unsqueeze(0).to("cpu")

    # Export the original poses as OBJ files
    export_single_pair_obj(
        bm=bm,
        poseA=poseA.cpu(),
        poseB=poseB.cpu(),
        goA=goA, goB=goB,
        trA=trA, trB=trB,
        betasA=betasA, betasB=betasB,
        out_dir=out_vis_dir,
        tag=f"frame{frame_id}_GT",
    )

    # Add some noise to both poses all joints
    print(poseB.shape)
    poseB_noisy = add_joint_noise_axis_angle(
        poseB,
        joint_ids=list(range(21)),
        std=0.2,
        seed=12,
    )

    # Export the noisy pose as OBJ files
    export_single_pair_obj(
        bm=bm,
        poseA=poseA.cpu(),
        poseB=poseB_noisy.cpu(),
        goA=goA, goB=goB,
        trA=trA, trB=trB,
        betasA=betasA, betasB=betasB,
        out_dir=out_vis_dir,
        tag=f"frame{frame_id}_noisy",
    )

    # LIN SPACE OF LAMBDA VALUES TO TEST
    lambda_priors = [0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
    #lambda_priors = [1.0]
    lambda_data = 1.0
    use_dualhuman = False
    use_cinn = True
    steps = 50

    for lambda_prior in lambda_priors:
        if use_dualhuman:
            pose_B_clean_dualhuman = denoise_poseB_with_dualhuman(
                dualhuman_reaction_model,
                vposer=vp,
                poseA=poseA,
                poseB_noisy=poseB_noisy,
                lambda_data=lambda_data,
                lambda_prior=lambda_prior,
                steps=steps,
            )

            # Export the cleaned poses as OBJ files
            export_single_pair_obj(
                bm=bm,
                poseA=poseA.cpu(),
                poseB=pose_B_clean_dualhuman.cpu(),
                goA=goA, goB=goB,
                trA=trA, trB=trB,
                betasA=betasA, betasB=betasB,
                out_dir=out_vis_dir,
                tag=f"cleaned_dualhuman/frame{frame_id}_cleaned_lambda{lambda_prior}_lambdaData{lambda_data}",
            )
        if use_cinn:
            pose_B_clean_cinn = denoise_poseB_with_cinn_prior(
                reaction_prior=cinn_reaction_model,
                vposer=vp,
                poseA=poseA,
                poseB_noisy=poseB_noisy,
                lambda_data=lambda_data,
                lambda_prior=lambda_prior,
                steps=steps,
                lr=1e-2,
                grad_clip=1.0,
            )

            export_single_pair_obj(
                bm=bm,
                poseA=poseA.cpu(),
                poseB=pose_B_clean_cinn.cpu(),
                goA=goA, goB=goB,
                trA=trA, trB=trB,
                betasA=betasA, betasB=betasB,
                out_dir=out_vis_dir,
                tag=f"cleaned_cinn/frame{frame_id}_cleaned_lambda{lambda_prior},_lambdaData{lambda_data}",
            )

if __name__ == "__main__":
    main()
