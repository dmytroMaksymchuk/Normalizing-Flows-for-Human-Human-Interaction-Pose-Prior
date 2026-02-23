import os

import torch
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.cinn_prior import ReactionPrior as ReactionPriorCINN
from src.utils.utils import export_single_pair_obj
from src.trying.INN.sample_test_cINN import build_test_dataloaders



# Interpolate between two frames (z_A, z_B), at each step decode and export the meshes.
# Also run the cinn log_prob for both A and B at each step, and see if it is smooth. This is a sanity check for the cinn log_prob landscape.


def plot_density_smoothness(alphas, logp_B_orgA, logp_A_orgB, logp_intrpB_intrpA, logp_intrpA_intrpB, out_dir):
    # ========== PLOTS ==========
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 1: Main - interp conditional
    axes[0].plot(alphas, logp_intrpB_intrpA, 'o-', label='log p(zB_int | zA_int)')
    axes[0].plot(alphas, logp_intrpA_intrpB, 's-', label='log p(zA_int | zB_int)')
    axes[0].set_xlabel('α')
    axes[0].set_ylabel('Log Prob')
    axes[0].legend()
    axes[0].set_title(f'Density Smoothness Along Interpolation')
    axes[0].grid(True, alpha=0.3)

    # 2: Fixed context
    axes[1].plot(alphas, logp_B_orgA, 'o-', label='log p(zB_int | z1A fixed)')
    axes[1].plot(alphas, logp_A_orgB, 's-', label='log p(zA_int | z1B fixed)')
    axes[1].set_xlabel('α')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    out_dir = out_dir + "/plots/log_prob_smoothness.png"
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_dir)
    plt.close()


def interpolate_SMPLX_Interaction(frame_1: SMPLX_Interaction, frame_2: SMPLX_Interaction, alpha: float) -> SMPLX_Interaction:
    poseA_interp = (1 - alpha) * frame_1.poseA + alpha * frame_2.poseA
    poseB_interp = (1 - alpha) * frame_1.poseB + alpha * frame_2.poseB
    goA_interp = (1 - alpha) * frame_1.goA + alpha * frame_2.goA
    goB_interp = (1 - alpha) * frame_1.goB + alpha * frame_2.goB
    trA_interp = (1 - alpha) * frame_1.trA + alpha * frame_2.trA
    trB_interp = (1 - alpha) * frame_1.trB + alpha * frame_2.trB
    betasA_interp = (1 - alpha) * frame_1.betasA + alpha * frame_2.betasA
    betasB_interp = (1 - alpha) * frame_1.betasB + alpha * frame_2.betasB

    return SMPLX_Interaction(
        poseA=poseA_interp,
        poseB=poseB_interp,
        goA=goA_interp,
        goB=goB_interp,
        trA=trA_interp,
        trB=trB_interp,
        betasA=betasA_interp,
        betasB=betasB_interp,
        frame_id=f"interp_{alpha:.2f}",
    )
def test_smoothness_of_log_prob(
    frame_1: SMPLX_Interaction,
    frame_2: SMPLX_Interaction,
    cinn_reaction_model: ReactionPriorCINN,
    vposer: VPoser,
    bm: BodyModel,
    out_dir: str,
    num_steps=10,
    ):

    frame_id_1 = frame_1.frame_id.replace("/", "_").replace("\\", "_")
    frame_id_2 = frame_2.frame_id.replace("/", "_").replace("\\", "_")
    out_dir= out_dir + f"/{frame_id_1}_to_{frame_id_2}"
    os.makedirs(out_dir, exist_ok=True)
    device = next(cinn_reaction_model.parameters()).device

        # Encode the two frames to get their latent codes
    with torch.no_grad():
        z_1A = vposer.encode(frame_1.poseA.unsqueeze(0).to(device)).mean
        z_1B = vposer.encode(frame_1.poseB.unsqueeze(0).to(device)).mean
        z_2A = vposer.encode(frame_2.poseA.unsqueeze(0).to(device)).mean
        z_2B = vposer.encode(frame_2.poseB.unsqueeze(0).to(device)).mean


    logp_B_orgA, logp_A_orgB = [], []
    logp_intrpB_intrpA, logp_intrpA_intrpB = [], []


    # Interpolate in latent space
    for i in range(num_steps):
        alpha = i / (num_steps - 1)
        z_interp_A = (1 - alpha) * z_1A + alpha * z_2A
        z_interp_B = (1 - alpha) * z_1B + alpha * z_2B

        with torch.no_grad():
            # Compute log probabilities under the cinn model from original A and B
            log_prob_B_from_org_A = cinn_reaction_model.flow.log_prob(z_interp_B, c=z_1A)
            log_prob_A_from_org_B = cinn_reaction_model.flow.log_prob(z_interp_A, c=z_1B)

            # Compute log probabilities under the cinn model from interpolated A and B
            log_prob_intrp_B_from_intrp_A = cinn_reaction_model.flow.log_prob(z_interp_B, c=z_interp_A)
            log_prob_intrp_A_from_intrp_B = cinn_reaction_model.flow.log_prob(z_interp_A, c=z_interp_B)

        print(f"Step {i+1}/{num_steps}, alpha={alpha:.2f}, log_prob_B_from_org_A={log_prob_B_from_org_A.item():.4f}, log_prob_A_from_org_B={log_prob_A_from_org_B.item():.4f}")
        print(f"Step {i+1}/{num_steps}, alpha={alpha:.2f}, log_prob_intrp_B_from_intrp_A={log_prob_intrp_B_from_intrp_A.item():.4f}, log_prob_intrp_A_from_intrp_B={log_prob_intrp_A_from_intrp_B.item():.4f}")

        logp_B_orgA.append(log_prob_B_from_org_A.item())
        logp_A_orgB.append(log_prob_A_from_org_B.item())
        logp_intrpB_intrpA.append(log_prob_intrp_B_from_intrp_A.item())
        logp_intrpA_intrpB.append(log_prob_intrp_A_from_intrp_B.item())

        # Decode the interpolated latent code to get the pose
        with torch.no_grad():
            pose_interp_A = vposer.decode(z_interp_A)["pose_body"]
            pose_interp_B = vposer.decode(z_interp_B)["pose_body"]


        interpolated_frame = interpolate_SMPLX_Interaction(frame_1, frame_2, alpha)

        # Export the mesh for this interpolated pose
        export_single_pair_obj(
            bm=bm,
            poseA=pose_interp_A.cpu(),
            poseB=pose_interp_B.cpu(),
            goA=interpolated_frame.goA.cpu(),
            goB=interpolated_frame.goB.cpu(),
            trA=interpolated_frame.trA.unsqueeze(0).cpu(),
            trB=interpolated_frame.trB.unsqueeze(0).cpu(),
            betasA=interpolated_frame.betasA.unsqueeze(0).cpu(),
            betasB=interpolated_frame.betasB.unsqueeze(0).cpu(),
            out_dir=out_dir,
            tag=f"interp_{i:02d}_A_from_intrp_B_{log_prob_intrp_A_from_intrp_B.item():.1f}_B_from_intrp_A_{log_prob_intrp_B_from_intrp_A.item():.1f}",
        )

        # Export original A and interpolated B
        export_single_pair_obj(
            bm=bm,
            poseA=frame_1.poseA.unsqueeze(0).cpu(),
            poseB=pose_interp_B.cpu(),
            goA=frame_1.goA.cpu(),
            goB=frame_1.goB.cpu(),
            trA=frame_1.trA.unsqueeze(0).cpu(),
            trB=frame_1.trB.unsqueeze(0).cpu(),
            betasA=frame_1.betasA.unsqueeze(0).cpu(),
            betasB=frame_1.betasB.unsqueeze(0).cpu(),
            out_dir=out_dir,
            tag=f"origA_interpB_{i:02d}_Bfrom_orgA_{log_prob_B_from_org_A.item():.1f}",
        )

         # Export interpolated A and original B
        export_single_pair_obj(
            bm=bm,
            poseA=pose_interp_A.cpu(),
            poseB=frame_1.poseB.unsqueeze(0).cpu(),
            goA=frame_1.goA.cpu(),
            goB=frame_1.goB.cpu(),
            trA=frame_1.trA.unsqueeze(0).cpu(),
            trB=frame_1.trB.unsqueeze(0).cpu(),
            betasA=frame_1.betasA.unsqueeze(0).cpu(),
            betasB=frame_1.betasB.unsqueeze(0).cpu(),
            out_dir=out_dir,
            tag=f"interpA_origB_{i:02d}_Afrom_orgB_{log_prob_A_from_org_B.item():.1f}",
        )

    # After loop, plot the smoothness of log probabilities
    plot_density_smoothness(alphas=np.linspace(0, 1, num_steps), logp_B_orgA=logp_B_orgA, logp_A_orgB=logp_A_orgB,
                            logp_intrpB_intrpA=logp_intrpB_intrpA, logp_intrpA_intrpB=logp_intrpA_intrpB, out_dir=out_dir)





def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    model_path = r"../../train/output/trained_models/cinn_best.pt"
    out_vis_dir = r"../output/cinn_smoothness"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    latentD = int(vp.latentD)

    cinn_reaction_model = ReactionPriorCINN(
        vposer=vp,
        latentD=latentD,
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    cinn_ckpt_path = model_path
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

    pose_1_path = "D:/Hi4D_fixed/pair00/hug00/smplx_npz/000084.npz"
    pose_2_path = "D:/Hi4D_fixed/pair14/highfive14/smplx_npz/000013.npz"

    interaction1 = full_ds.load_sample(pose_1_path)
    interaction2 = full_ds.load_sample(pose_2_path)

    test_smoothness_of_log_prob(interaction1, interaction2, cinn_reaction_model, vp, bm, out_vis_dir, num_steps=10)

if __name__ == '__main__':
    main()


