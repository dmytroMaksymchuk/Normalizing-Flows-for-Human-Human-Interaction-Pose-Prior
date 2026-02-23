import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from src.models.pairVAE import PairVAE
from src.utils.utils import write_obj_combined

hi4d_root = r"D:/Hi4D"
include_patterns = ("*/*/smplx_npz/*.npz",)
vposer_dir = r"../../../vposer/V02_05"
pairvae_ckpt = r"../train/trained_models/whole_smplx_pairvae.pt"
smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

num_samples = 5
out_dir = r"../output/pairvae_realism_swappedA"


@torch.no_grad()
def load_pairvae(device):
    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True
    )
    vp = vp.to(device)

    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=True).to(device)
    model.load_state_dict(torch.load(pairvae_ckpt, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def encode_joint_latent(model, poseA, poseB, device):
    poseA = poseA.to(device)  # [1,21,3]
    poseB = poseB.to(device)
    muZ, logvarZ = model.encode(poseA, poseB)  # [1,latent_dim]
    return muZ.squeeze(0)  # [latent_dim]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_pairvae(device)

    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None
    ).to("cpu")

    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=include_patterns,
    )

    os.makedirs(out_dir, exist_ok=True)

    # Randomly take num_samples indices (base pairs)
    base_indices = np.random.choice(len(ds), size=num_samples, replace=False)

    for idx in base_indices:
        poseA, poseB, goA, goB, trA, trB, betasA, betasB, file_string = ds[idx]

        # original poses [1,21,3]
        poseA = poseA.unsqueeze(0)
        poseB = poseB.unsqueeze(0)

        goA = goA.unsqueeze(0).cpu()      # [1,3]
        goB = goB.unsqueeze(0).cpu()
        trA = trA.unsqueeze(0).cpu()      # [1,3]
        trB = trB.unsqueeze(0).cpu()
        betasA = betasA.unsqueeze(0).cpu()  # [1,16]
        betasB = betasB.unsqueeze(0).cpu()

        tag_base = file_string.replace("/", "_").replace("\\", "_").split(".")[0]
        print(f"\nBase frame {file_string}")

        # --- realism for original pair ---
        z_orig = encode_joint_latent(model, poseA, poseB, device)
        realism_orig = 0.5 * torch.sum(z_orig ** 2).item()

        print(f"  original realism = {realism_orig:.4f}")

        # --- export original mesh pair ---
        A_gt = poseA.view(1, -1).cpu()
        B_gt = poseB.view(1, -1).cpu()

        bodyA_gt = bm(pose_body=A_gt, root_orient=goA, trans=trA, betas=betasA)
        bodyB_gt = bm(pose_body=B_gt, root_orient=goB, trans=trB, betas=betasB)

        faces = bm.f.detach().cpu().numpy()
        Agt_v = bodyA_gt.v[0].detach().cpu().numpy()
        Bgt_v = bodyB_gt.v[0].detach().cpu().numpy()

        write_obj_combined(
            os.path.join(out_dir, f"{tag_base}_orig_pair.obj"),
            Agt_v, faces,
            Bgt_v, faces,
        )

        # --- pick another random frame to supply a swapped person A ---
        swap_idx = np.random.randint(0, len(ds))
        while swap_idx == idx:
            swap_idx = np.random.randint(0, len(ds))

        poseA_swap, _, goA_swap, _, trA_swap, _, betasA_swap, _, file_string_swap = ds[swap_idx]
        poseA_swap = poseA_swap.unsqueeze(0)         # [1,21,3]
        goA_swap = goA_swap.unsqueeze(0).cpu()       # [1,3]
        trA_swap = trA_swap.unsqueeze(0).cpu()
        betasA_swap = betasA_swap.unsqueeze(0).cpu()

        tag_swap = file_string_swap.replace("/", "_").replace("\\", "_").split(".")[0]
        print(f"  swapped A from frame {file_string_swap}")

        # --- realism for swapped pair (A from swap_idx, B from base) ---
        z_swapped = encode_joint_latent(model, poseA_swap, poseB, device)
        realism_swapped = 0.5 * torch.sum(z_swapped ** 2).item()

        print(f"  swapped realism = {realism_swapped:.4f}")

        # --- export swapped mesh pair (for visualization) ---
        A_sw = poseA_swap.view(1, -1).cpu()
        bodyA_sw = bm(pose_body=A_sw, root_orient=goA_swap, trans=trA_swap, betas=betasA_swap)

        Asw_v = bodyA_sw.v[0].detach().cpu().numpy()
        # reuse B from base frame
        write_obj_combined(
            os.path.join(out_dir, f"{tag_base}_Afrom_{tag_swap}_pair.obj"),
            Asw_v, faces,
            Bgt_v, faces,
        )

    print(f"\nExported original and swapped-A pairs to: {out_dir}")


if __name__ == "__main__":
    main()
