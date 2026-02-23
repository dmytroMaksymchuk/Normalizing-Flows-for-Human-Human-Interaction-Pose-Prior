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

    # use_means=True for deterministic reconstruction
    model = PairVAE(vposer=vp, joint_latent_dim=32, use_means=True).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def reconstruct_pair(model, poseA, poseB, device):
    """
    poseA, poseB: [1,21,3] tensors
    Returns reconstructed poses with same shape.
    """
    poseA = poseA.to(device)
    poseB = poseB.to(device)
    out = model(poseA, poseB)
    poseA_hat = out["poseA_hat"]      # [1,21,3]
    poseB_hat = out["poseB_hat"]
    return poseA_hat, poseB_hat


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_pairvae(device)

    smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    frame_file = r"D://Hi4D/pair10//dance10/smplx_npz/000050.npz"

    data = np.load(frame_file, allow_pickle=True)

    poseA = torch.tensor(data["body_pose"][0], dtype=torch.float32).unsqueeze(0)  # [1,21,3]
    poseB = torch.tensor(data["body_pose"][1], dtype=torch.float32).unsqueeze(0)

    goA = torch.tensor(data["global_orient"][0], dtype=torch.float32)
    goB = torch.tensor(data["global_orient"][1], dtype=torch.float32)
    if goA.ndim == 2 and goA.shape[0] == 1:
        goA = goA[0]
        goB = goB[0]
    goA = goA.unsqueeze(0)
    goB = goB.unsqueeze(0)

    trA = torch.tensor(data["transl"][0], dtype=torch.float32).unsqueeze(0)   # [1,3]
    trB = torch.tensor(data["transl"][1], dtype=torch.float32).unsqueeze(0)   # [1,3]

    betasA = torch.tensor(data["betas"][0], dtype=torch.float32).unsqueeze(0) # [1,16]
    betasB = torch.tensor(data["betas"][1], dtype=torch.float32).unsqueeze(0) # [1,16]

    print("Reconstructing frame:", frame_file)

    poseA_hat, poseB_hat = reconstruct_pair(model, poseA, poseB, device)
    poseA_hat = poseA_hat.cpu()
    poseB_hat = poseB_hat.cpu()

    A_gt = poseA.view(1, -1).cpu()         # [1,63]
    B_gt = poseB.view(1, -1).cpu()
    A_rec = poseA_hat.view(1, -1).cpu()
    B_rec = poseB_hat.view(1, -1).cpu()

    goA = goA.cpu()
    goB = goB.cpu()
    trA = trA.cpu()
    trB = trB.cpu()
    betasA = betasA.cpu()
    betasB = betasB.cpu()

    bodyA_gt = bm(pose_body=A_gt, root_orient=goA, trans=trA, betas=betasA)
    bodyB_gt = bm(pose_body=B_gt, root_orient=goB, trans=trB, betas=betasB)

    bodyA_rec = bm(pose_body=A_rec, root_orient=goA, trans=trA, betas=betasA)
    bodyB_rec = bm(pose_body=B_rec, root_orient=goB, trans=trB, betas=betasB)

    faces = bm.f.detach().cpu().numpy()
    Agt_v = bodyA_gt.v[0].detach().cpu().numpy()
    Bgt_v = bodyB_gt.v[0].detach().cpu().numpy()
    Arc_v = bodyA_rec.v[0].detach().cpu().numpy()
    Brc_v = bodyB_rec.v[0].detach().cpu().numpy()

    out_dir = r"../output/debug_reconstruction"
    os.makedirs(out_dir, exist_ok=True)

    write_obj_combined(
        os.path.join(out_dir, "frame_gt_pair.obj"),
        Agt_v, faces,
        Bgt_v, faces,
    )
    write_obj_combined(
        os.path.join(out_dir, "frame_rec_pair.obj"),
        Arc_v, faces,
        Brc_v, faces,
    )

    print(f"Exported GT and reconstructed meshes to: {out_dir}")


if __name__ == '__main__':
    main()
