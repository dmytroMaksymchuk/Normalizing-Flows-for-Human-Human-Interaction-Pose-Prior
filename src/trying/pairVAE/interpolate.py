import os
import numpy as np
import torch

from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from src.models.pairVAE import PairVAE
from src.utils.utils import write_obj_combined


def load_pairvae(device):
    vposer_dir = r"../../../vposer/V02_05"
    ckpt_path = r"../train/trained_models/whole_smplx_pairvae.pt"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True
    )
    vp = vp.to(device)

    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=True).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def encode_joint_latent(model, poseA, poseB, device):
    poseA = poseA.unsqueeze(0).to(device)  # [1,21,3]
    poseB = poseB.unsqueeze(0).to(device)
    muZ, logvarZ = model.encode(poseA, poseB)
    return muZ.squeeze(0)  # [latent_dim]


@torch.no_grad()
def decode_from_latents(model, Z, device):
    Z = Z.to(device)
    out = model.decode(Z)
    return out["poseA_hat"], out["poseB_hat"]  # [T,21,3]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_pairvae(device)

    smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    bm = BodyModel(bm_fname=smplx_npz, num_betas=16, num_expressions=None).to("cpu")

    start_file = r"D://Hi4D/pair10//dance10/smplx_npz/000050.npz"
    end_file   = r"D://Hi4D/pair10/highfive10/smplx_npz/000056.npz"

    start = np.load(start_file, allow_pickle=True)
    poseA_s = torch.tensor(start["body_pose"][0], dtype=torch.float32)      # [21,3]
    poseB_s = torch.tensor(start["body_pose"][1], dtype=torch.float32)
    goA_s   = torch.tensor(start["global_orient"][0], dtype=torch.float32)  # [3]
    goB_s   = torch.tensor(start["global_orient"][1], dtype=torch.float32)
    trA_s   = torch.tensor(start["transl"][0], dtype=torch.float32)         # [3]
    trB_s   = torch.tensor(start["transl"][1], dtype=torch.float32)
    betasA_s = torch.tensor(start["betas"][0], dtype=torch.float32)         # [16]
    betasB_s = torch.tensor(start["betas"][1], dtype=torch.float32)

    end = np.load(end_file, allow_pickle=True)
    poseA_e = torch.tensor(end["body_pose"][0], dtype=torch.float32)
    poseB_e = torch.tensor(end["body_pose"][1], dtype=torch.float32)
    goA_e   = torch.tensor(end["global_orient"][0], dtype=torch.float32)
    goB_e   = torch.tensor(end["global_orient"][1], dtype=torch.float32)
    trA_e   = torch.tensor(end["transl"][0], dtype=torch.float32)
    trB_e   = torch.tensor(end["transl"][1], dtype=torch.float32)
    betasA_e = torch.tensor(end["betas"][0], dtype=torch.float32)
    betasB_e = torch.tensor(end["betas"][1], dtype=torch.float32)

    print("Start sample:", start_file)
    print("End sample  :", end_file)

    z_start = encode_joint_latent(model, poseA_s, poseB_s, device)  # [latent_dim]
    z_end   = encode_joint_latent(model, poseA_e, poseB_e, device)  # [latent_dim]
    print("Encoded latent vectors.")

    # interpolate in latent space
    num_interp = 60
    alphas = torch.linspace(0, 1, num_interp)
    z_interp = torch.stack(
        [z_start * (1 - a) + z_end * a for a in alphas],
        dim=0
    )

    poseA_interp, poseB_interp = decode_from_latents(model, z_interp, device)
    print("Decoded interpolated poses.")
    poseA_interp = poseA_interp.cpu()
    poseB_interp = poseB_interp.cpu()
    print("poseA_interp shape:", poseA_interp.shape)
    print("poseB_interp shape:", poseB_interp.shape)

    # export meshes ---
    out_dir = r"../output/debug_exports_interpolation"
    os.makedirs(out_dir, exist_ok=True)

    for i, a in enumerate(alphas):
        poseA = poseA_interp[i]  # [21,3]
        poseB = poseB_interp[i]

        # linear interpolation of root, trans, and betas
        goA     = goA_s   * (1 - a) + goA_e   * a   # [3]
        goB     = goB_s   * (1 - a) + goB_e   * a
        trA     = trA_s   * (1 - a) + trA_e   * a   # [3]
        trB     = trB_s   * (1 - a) + trB_e   * a
        betasA  = betasA_s * (1 - a) + betasA_e * a  # [16]
        betasB  = betasB_s * (1 - a) + betasB_e * a


        bodyA = bm(
            pose_body=poseA.view(1, -1),      # [1,63]
            root_orient=goA.view(1, 3),       # [1,3]
            trans=trA.view(1, 3),             # [1,3]
            betas=betasA.view(1, -1),         # [1,16]
        )
        bodyB = bm(
            pose_body=poseB.view(1, -1),
            root_orient=goB.view(1, 3),
            trans=trB.view(1, 3),
            betas=betasB.view(1, -1),
        )

        faces = bm.f.detach().cpu().numpy()
        A_v = bodyA.v[0].detach().cpu().numpy()
        B_v = bodyB.v[0].detach().cpu().numpy()

        write_obj_combined(
            os.path.join(out_dir, f"interp_{i:03d}.obj"),
            A_v, faces,
            B_v, faces
        )

    print(f"Exported interpolated meshes to: {out_dir}")


if __name__ == '__main__':
    main()
