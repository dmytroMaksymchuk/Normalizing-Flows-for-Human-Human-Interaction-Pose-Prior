import os
import torch
from torch.utils.data import DataLoader, random_split

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.cinn_prior import ReactionPrior
from models.INN_dualhuman.cinn_betas_prior import ReactionPrior as ReactionPriorBetas

from src.utils.utils import export_single_pair_obj


def build_test_dataloaders(
    hi4d_root,
    batch_size=32,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=42,
    include_patterns=("*/*/smplx_npz/*.npz",),
    exclude_patterns=("pair10/argue10/smplx_npz/*.npz",
                          "pair13/*/smplx_npz/*.npz",
                          "pair17/*/smplx_npz/*.npz",
                          "pair23/highfive23/smplx_npz/*.npz",
                          "pair23/leg23/smplx_npz/*.npz",)

):
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )

    dataset_size = len(ds)
    train_ratio = 1.0 - test_ratio - val_ratio
    train_size = int(train_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    test_size = dataset_size - train_size - val_size

    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        ds, [train_size, val_size, test_size], generator=g
    )

    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    return ds, test_ds, test_dl


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----- Paths (adjust to your setup) -----
    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    ckpt_path = r"../../train/output/trained_models/cinn_best.pt"
    out_vis_dir = r"../output/cinn_sample"
    os.makedirs(out_vis_dir, exist_ok=True)

    # ----- Load VPoser (frozen) -----
    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)
    vp.eval()

    # ----- Body model for visualization -----
    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    # ----- Data -----
    full_ds, test_ds, test_dl = build_test_dataloaders(
        hi4d_root=hi4d_root,
        batch_size=1,   # easier for visualization
        test_ratio=0.1,
        val_ratio=0.1,
    )

    # ----- Model -----
    reaction_model = ReactionPrior(
        vposer=vp,
        latentD=int(vp.latentD),
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    reaction_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    reaction_model.eval()

    print("Loaded model from:", ckpt_path)

    # ----- Helper: encode poseA once -----
    @torch.no_grad()
    def encode_pose_to_latent(pose):
        # pose: [B, 21, 3]
        qz = vp.encode(pose)
        return qz.mean  # [B, D]

    n_random_samples = 20          # diverse reactions per poseA

    frames_to_use = [
        "pair27/dance27/smplx_npz/000012.npz",
    ]
    for frame_path in frames_to_use:

        # poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = test_ds[indicies[i]]
        smplx_pair = full_ds.load_sample(hi4d_root + "/" + frame_path)

        frame_id = smplx_pair.frame_id.replace("/", "_").replace("\\", "_")

        # Wrap as batch of size 1
        poseA_b = smplx_pair.poseA.unsqueeze(0).to(device)  # [1, 21, 3]
        poseB_b = smplx_pair.poseB.unsqueeze(0).to(device)

        goA_b = smplx_pair.goA.to("cpu")
        goB_b = smplx_pair.goB.to("cpu")
        trA_b = smplx_pair.trA.unsqueeze(0).to("cpu")
        trB_b = smplx_pair.trB.unsqueeze(0).to("cpu")
        betasA_b = smplx_pair.betasA.unsqueeze(0).to("cpu")
        betasB_b = smplx_pair.betasB.unsqueeze(0).to("cpu")

        # ----- 1) Diverse random samples from p(z_B | z_A) -----
        with torch.no_grad():
            # This uses base samples z ~ N(0, I) internally
            poseB_random, log_prob = reaction_model.sample_reaction(
                poseA_b, n_samples=n_random_samples
            )  # [1, n_random_samples, 21, 3]

        # Export ground truth
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(),
            poseB=poseB_b.cpu(),
            goA=goA_b,
            goB=goB_b,
            trA=trA_b,
            trB=trB_b,
            betasA=betasA_b,
            betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/GT_frame",
        )

        # Export encode -> decode of GT (deterministic reconstruction)
        with torch.no_grad():
            z_B_gt = encode_pose_to_latent(poseB_b)
            decoded_B_gt = vp.decode(z_B_gt)
            poseB_decoded = decoded_B_gt["pose_body"]  # [1, 21, 3]


        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(),
            poseB=poseB_decoded.cpu(),
            goA=goA_b,
            goB=goB_b,
            trA=trA_b,
            trB=trB_b,
            betasA=betasA_b,
            betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/VPoser_decoded",
        )


        # Export each random sample
        for s in range(n_random_samples):
            poseB_s = poseB_random[0, s, :, :].unsqueeze(0)  # [1, 21, 3]
            export_single_pair_obj(
                bm=bm,
                poseA=poseA_b.cpu(),
                poseB=poseB_s.cpu(),
                goA=goA_b,
                goB=goB_b,
                trA=trA_b,
                trB=trB_b,
                betasA=betasA_b,
                betasB=betasB_b,
                out_dir=out_vis_dir,
                tag=f"{frame_id}/sample{s}_logp{log_prob[0, s].item():.2f}",
            )

        print(f"Processed frame: {frame_id} with {n_random_samples} random samples + 1 z=0 sample.")

    print("Done. Check outputs in:", out_vis_dir)


if __name__ == "__main__":
    main()
