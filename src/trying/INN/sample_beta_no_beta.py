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
    batch_size=1,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=42,
    include_patterns=("*/*/smplx_npz/*.npz",),
    exclude_patterns=("pair10/argue10/smplx_npz/*.npz",
                      "pair13/*/smplx_npz/*.npz",
                      "pair17/*/smplx_npz/*.npz",
                      "pair23/highfive23/smplx_npz/*.npz",
                      "pair23/leg23/smplx_npz/*.npz",),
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
    train_ds, val_ds, test_ds = random_split(ds, [train_size, val_size, test_size], generator=g)

    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    return ds, test_ds, test_dl


def sanitize_frame_id(frame_id: str) -> str:
    return frame_id.replace("/", "_").replace("\\", "_")


@torch.no_grad()
def encode_pose_to_latent(vposer, pose):
    qz = vposer.encode(pose)
    return qz.mean


@torch.no_grad()
def sample_B_from_reactionprior_no_betas(model_no_betas, vposer, poseA_b, z_base_samples):
    """
    model_no_betas: ReactionPrior (conditions only on z_A)
    z_base_samples: [K, D]
    Returns poses: [K, 21, 3]
    """
    z_A = encode_pose_to_latent(vposer, poseA_b)  # [1, D]
    K, D = z_base_samples.shape
    c = z_A.expand(K, D)                          # [K, D]
    zB, _ = model_no_betas.flow.inverse(z_base_samples, c=c)  # [K, D]
    poseB = vposer.decode(zB)["pose_body"]        # [K, 21, 3]
    return poseB


@torch.no_grad()
def sample_B_from_reactionprior_with_betas(model_betas, vposer, poseA_b, betasA_b, betasB_b, z_base_samples):
    """
    model_betas: ReactionPriorBetas (conditions on [z_A, beta_A, beta_B])
    z_base_samples: [K, D]
    Returns poses: [K, 21, 3]
    """
    z_A = encode_pose_to_latent(vposer, poseA_b)  # [1, D]
    K, D = z_base_samples.shape

    # Build condition vector c = [z_A, beta_A, beta_B]
    # betas tensors are [1, beta_dim]; expand to [K, beta_dim]
    zA_K = z_A.expand(K, D)
    betaA_K = betasA_b.to(zA_K.device).expand(K, betasA_b.shape[-1])
    betaB_K = betasB_b.to(zA_K.device).expand(K, betasB_b.shape[-1])

    c = torch.cat([zA_K, betaA_K, betaB_K], dim=-1)  # [K, D+2*beta_dim]
    zB, _ = model_betas.flow.inverse(z_base_samples, c=c)
    poseB = vposer.decode(zB)["pose_body"]           # [K, 21, 3]
    return poseB


def make_beta_variants(betasA, betasB):
    """
    betasA/betasB: [1, beta_dim] (CPU ok)
    Returns dict name -> betasA_variant (same shape)
    """
    variants = {}
    variants["betaA_gt"] = betasA.clone()
    variants["betaA_zero"] = torch.zeros_like(betasA)
    variants["betaA_scaled_1p5"] = 1.5 * betasA
    variants["betaA_scaled_0p5"] = 0.5 * betasA
    variants["betaA_swap_with_B"] = betasB.clone()

    # Single-dimension perturbation (pick dim 0 as example)
    v = betasA.clone()
    v[..., 0] = v[..., 0] + 2.0
    variants["betaA_dim0_plus2"] = v

    return variants


def export_samples(
    out_dir,
    bm,
    poseA_b_cpu,
    poseB_b_cpu,
    goA_b,
    goB_b,
    trA_b,
    trB_b,
    betasA_b_cpu,
    betasB_b_cpu,
    frame_tag,
    poseB_samples_K,   # [K,21,3] on CPU
    prefix,
):
    # Export GT pair
    export_single_pair_obj(
        bm=bm,
        poseA=poseA_b_cpu,
        poseB=poseB_b_cpu,
        goA=goA_b, goB=goB_b,
        trA=trA_b, trB=trB_b,
        betasA=betasA_b_cpu, betasB=betasB_b_cpu,
        out_dir=out_dir,
        tag=f"{frame_tag}/{prefix}_GT",
    )

    # Export each sample
    K = poseB_samples_K.shape[0]
    for k in range(K):
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b_cpu,
            poseB=poseB_samples_K[k:k + 1],
            goA=goA_b, goB=goB_b,
            trA=trA_b, trB=trB_b,
            betasA=betasA_b_cpu, betasB=betasB_b_cpu,
            out_dir=out_dir,
            tag=f"{frame_tag}/{prefix}_sample{k:02d}",
        )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----- Paths -----
    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    ckpt_no_betas = r"../../train/output/trained_models/cinn_best.pt"
    ckpt_with_betas = r"../../train/output/trained_models/cinn_betas_best.pt"
    out_vis_dir = r"../output/cinn_beta_sensitivity_test"
    os.makedirs(out_vis_dir, exist_ok=True)

    # Reproducibility for the z_base sampling
    torch.manual_seed(123)

    # ----- Load VPoser -----
    vp, _ = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device).eval()

    # ----- Body model -----
    bm = BodyModel(bm_fname=smplx_npz, num_betas=16, num_expressions=None).to("cpu")

    # ----- Data -----
    full_ds, test_ds, _ = build_test_dataloaders(hi4d_root=hi4d_root, batch_size=1)

    # 102
    idx = 102
    # NOTE: verify your dataset ordering; you had poseB,poseA swapped in your snippet
    poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = test_ds[idx]
    frame_tag = sanitize_frame_id(frame_id)

    # Batchify
    poseA_b = poseA.unsqueeze(0).to(device)  # [1,21,3]
    poseB_b = poseB.unsqueeze(0).to(device)

    goA_b = goA.unsqueeze(0).to("cpu")
    goB_b = goB.unsqueeze(0).to("cpu")
    trA_b = trA.unsqueeze(0).to("cpu")
    trB_b = trB.unsqueeze(0).to("cpu")
    betasA_b = betasA.unsqueeze(0).to("cpu")  # keep on CPU for export; move to device when conditioning
    betasB_b = betasB.unsqueeze(0).to("cpu")

    # ----- Models -----
    model_no_betas = ReactionPrior(vposer=vp, latentD=int(vp.latentD), n_layers=8, hidden_dim=256).to(device)
    model_no_betas.load_state_dict(torch.load(ckpt_no_betas, map_location=device))
    model_no_betas.eval()

    # beta_dim must match your implementation; assume 16
    model_betas = ReactionPriorBetas(vposer=vp, latentD=int(vp.latentD), n_layers=8, hidden_dim=256).to(device)
    model_betas.load_state_dict(torch.load(ckpt_with_betas, map_location=device))
    model_betas.eval()

    # ----- Fixed base latents (K samples) -----
    D = int(vp.latentD)
    K = 6
    z_base_samples = torch.randn(K, D, device=device)   # fixed across all variants/models
    z_base_zero = torch.zeros(1, D, device=device)

    # ----- Beta variants (we change betaA only) -----
    beta_variants = make_beta_variants(betasA_b, betasB_b)

    # Export a reference GT once
    export_single_pair_obj(
        bm=bm,
        poseA=poseA_b.cpu(),
        poseB=poseB_b.cpu(),
        goA=goA_b, goB=goB_b,
        trA=trA_b, trB=trB_b,
        betasA=betasA_b, betasB=betasB_b,
        out_dir=out_vis_dir,
        tag=f"{frame_tag}/REF_GT",
    )

    for name, betasA_variant_cpu in beta_variants.items():
        # Put betas on device for conditioning in the beta-model
        betasA_variant = betasA_variant_cpu.to(device)
        betasB_device = betasB_b.to(device)

        # 1) Model without betas (should NOT change as betasA changes)
        poseB_samples_no = sample_B_from_reactionprior_no_betas(
            model_no_betas, vp, poseA_b, z_base_samples
        ).cpu()

        poseB_z0_no = sample_B_from_reactionprior_no_betas(
            model_no_betas, vp, poseA_b, z_base_zero
        ).cpu()

        # 2) Model with betas (should change if it uses betas)
        poseB_samples_beta = sample_B_from_reactionprior_with_betas(
            model_betas, vp, poseA_b, betasA_variant, betasB_device, z_base_samples
        ).cpu()

        poseB_z0_beta = sample_B_from_reactionprior_with_betas(
            model_betas, vp, poseA_b, betasA_variant, betasB_device, z_base_zero
        ).cpu()

        # Export:
        # Important: we export A with the *modified* betasA so meshes reflect the change
        # (even though poseA is unchanged).
        export_samples(
            out_dir=out_vis_dir,
            bm=bm,
            poseA_b_cpu=poseA_b.cpu(),
            poseB_b_cpu=poseB_b.cpu(),
            goA_b=goA_b, goB_b=goB_b,
            trA_b=trA_b, trB_b=trB_b,
            betasA_b_cpu=betasA_variant_cpu, betasB_b_cpu=betasB_b,
            frame_tag=f"{frame_tag}/{name}",
            poseB_samples_K=poseB_samples_no,
            prefix="NO_BETAS",
        )
        export_samples(
            out_dir=out_vis_dir,
            bm=bm,
            poseA_b_cpu=poseA_b.cpu(),
            poseB_b_cpu=poseB_b.cpu(),
            goA_b=goA_b, goB_b=goB_b,
            trA_b=trA_b, trB_b=trB_b,
            betasA_b_cpu=betasA_variant_cpu, betasB_b_cpu=betasB_b,
            frame_tag=f"{frame_tag}/{name}",
            poseB_samples_K=poseB_samples_beta,
            prefix="WITH_BETAS",
        )

        # Also export the z_base=0 samples (one each)
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(),
            poseB=poseB_z0_no,
            goA=goA_b, goB=goB_b,
            trA=trA_b, trB=trB_b,
            betasA=betasA_variant_cpu, betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_tag}/{name}/NO_BETAS_z0",
        )
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(),
            poseB=poseB_z0_beta,
            goA=goA_b, goB=goB_b,
            trA=trA_b, trB=trB_b,
            betasA=betasA_variant_cpu, betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_tag}/{name}/WITH_BETAS_z0",
        )

        print(f"Exported variant: {name}")

    print("Done. Check:", out_vis_dir)


if __name__ == "__main__":
    main()
