import torch
from torch.utils.data import random_split, DataLoader

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.dualhuman_prior import ReactionPrior
from src.utils.utils import export_single_pair_obj

def normalize_frame_id(s: str) -> str:
    # Use the *original* form from the dataset, not your sanitized export tag.
    # (But we can normalize slashes for convenience.)
    return s.replace("\\", "/")

def find_in_dataset_by_frame_id(ds, target_frame_id: str):
    """
    Returns: (idx, sample_tuple) where idx is the dataset index (or subset index),
    and sample_tuple is (poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id).
    """
    target = normalize_frame_id(target_frame_id)

    for i in range(len(ds)):
        sample = ds[i]
        frame_id = normalize_frame_id(sample[-1])
        if frame_id == target:
            return i, sample

    raise ValueError(f"Frame id not found: {target_frame_id}")

def find_in_subset_by_frame_id(subset, target_frame_id: str):
    """
    subset is torch.utils.data.Subset returned by random_split.
    We search subset indices, but also report the original full-dataset index.
    """
    target = normalize_frame_id(target_frame_id)

    for sub_i in range(len(subset)):
        sample = subset[sub_i]
        frame_id = normalize_frame_id(sample[-1])
        if frame_id == target:
            full_i = subset.indices[sub_i]  # original index in full dataset
            return sub_i, full_i, sample

    raise ValueError(f"Frame id not found in subset: {target_frame_id}")

def build_test_dataloaders(
    hi4d_root,
    batch_size=32,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=42,
):
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=("*/*/smplx_npz/*.npz",),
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

    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D"
    ckpt_path = r"../../train/output/trained_models/dual_human_best.pt"
    out_vis_dir = r"../output/reaction_prior_reaction_test"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    latentD = int(vp.latentD)

    reaction_model = ReactionPrior(
        vposer=vp,
        latentD=latentD,        # Gaussian version
        hidden_dim=256,
        n_layers=8,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    reaction_model.load_state_dict(state)
    reaction_model.eval()

    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    full_ds, test_ds, test_dl = build_test_dataloaders(
        hi4d_root=hi4d_root,
        batch_size=1,  # easier for visualization
        test_ratio=0.1,
        val_ratio=0.1,
    )

    n_test_examples = 1
    indicies = []
    target_frame_id = "pair15/backhug15/smplx_npz/000063.npz"

    full_i, sample = find_in_dataset_by_frame_id(full_ds, target_frame_id)

    for i in range(n_test_examples):
        poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = full_ds[full_i]

        frame_id = frame_id.replace("/", "_").replace("\\", "_")

        # put tensors in batch form
        poseA = poseA.unsqueeze(0).to(device)  # [1,21,3]
        poseB = poseB.unsqueeze(0).to(device)

        goA = goA.unsqueeze(0).to("cpu")
        goB = goB.unsqueeze(0).to("cpu")
        trA = trA.unsqueeze(0).to("cpu")
        trB = trB.unsqueeze(0).to("cpu")
        betasA = betasA.unsqueeze(0).to("cpu")
        betasB = betasB.unsqueeze(0).to("cpu")

        # ---------- A -> B reconstruction ----------
        with torch.no_grad():
            # encode A to (muA, log_sigmaA)
            uA, muA, log_sigmaA = reaction_model.encode_pose_to_u(poseA)
            # predict B's Gaussian params from A
            uB_pred, _ = reaction_model.flow(uA)
            muB_pred, log_sigmaB_pred = torch.split(uB_pred, latentD, dim=-1)
            # decode predicted muB to pose
            poseB_from_A = vp.decode(muB_pred)["pose_body"]

        # ---------- B -> A reconstruction ----------
        with torch.no_grad():
            uB, muB, log_sigmaB = reaction_model.encode_pose_to_u(poseB)
            uA_pred, _ = reaction_model.flow.inverse(uB)
            muA_pred, log_sigmaA_pred = torch.split(uA_pred, latentD, dim=-1)
            poseA_from_B = vp.decode(muA_pred)["pose_body"]

        # ---------- export for visualization ----------

        # 1) Original GT pair
        export_single_pair_obj(
            bm=bm,
            poseA=poseA,  # or poseA_from_B
            poseB=poseB,
            goA=goA, goB=goB,
            trA=trA, trB=trB,
            betasA=betasA, betasB=betasB,
            out_dir=out_vis_dir,
                tag=f"test{i:03d}/frame{frame_id}_GT",
        )

        # 2) GT A + Predicted B
        export_single_pair_obj(
            bm=bm,
            poseA=poseA, poseB=poseB_from_A.cpu(),
            goA=goA, goB=goB,
            trA=trA, trB=trB,
            betasA=betasA, betasB=betasB,
            out_dir=out_vis_dir,
            tag=f"test{i:03d}/frame{frame_id}_AtoB",
        )

        # 3) GT B + predicted A
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_from_B.cpu(), poseB=poseB,
            goA=goA, goB=goB,
            trA=trA, trB=trB,
            betasA=betasA, betasB=betasB,
            out_dir=out_vis_dir,
            tag=f"test{i:03d}/frame{frame_id}_BtoA",
        )

        print(f"Exported reconstructions for frame index {indicies[i]} (frame_id: {frame_id})")


if __name__ == "__main__":
    main()
