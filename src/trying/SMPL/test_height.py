import torch
import numpy as np
import os
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.body_model.body_model import BodyModel
from src.utils.utils import export_single_pair_obj


def vary_betas_and_export(frame_index=60, dataset_pattern=("pair00/hug00/smplx_npz/*.npz",),
                          out_dir="../output/beta_variation", vary_person="B"):
    """
    Load a frame and vary betas for one person, saving OBJ files.

    Args:
        frame_index: frame to load
        dataset_pattern: dataset pattern
        out_dir: where to save OBJ files
        vary_person: "A" or "B" - which person's betas to vary
    """
    device = "cpu"

    # Paths
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D"

    # Create output directory
    os.makedirs(out_dir, exist_ok=True)

    # Load body model
    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to(device)

    # Load dataset
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=dataset_pattern,
    )

    print(f"Dataset size: {len(ds)} frames")
    print(f"Loading frame {frame_index}: {ds[frame_index][-1]}")

    # Load specific frame
    poseA_body, poseB_body, goA, goB, trA, trB, betasA, betasB, frame_id = ds[frame_index]

    # Add batch dimension
    poseA_body = poseA_body.unsqueeze(0).to(device)
    poseB_body = poseB_body.unsqueeze(0).to(device)
    goA = goA.unsqueeze(0).to(device)
    goB = goB.unsqueeze(0).to(device)
    trA = trA.unsqueeze(0).to(device)
    trB = trB.unsqueeze(0).to(device)
    betasA = betasA.unsqueeze(0).to(device)
    betasB = betasB.unsqueeze(0).to(device)

    print(f"Original betasA mean: {betasA.mean():.3f}")
    print(f"Original betasB mean: {betasB.mean():.3f}")

    # Baseline: original betas
    print(f"\nSaving baseline...")
    export_single_pair_obj(
        bm=bm,
        poseA=poseA_body.cpu(),
        poseB=poseB_body.cpu(),
        goA=goA, goB=goB,
        trA=trA, trB=trB,
        betasA=betasA, betasB=betasB,
        out_dir=out_dir,
        tag=f"frame{frame_id}_baseline",
    )

    # Beta variations for the specified person
    beta_scales = np.linspace(-2.0, 2.0, 9)  # 9 variations from -2 to +2 std
    print(f"\nVarying {vary_person} betas across {len(beta_scales)} scales: {beta_scales}")

    if vary_person == "A":
        betas_vary = betasA.clone()
        betas_fixed = betasB
        pose_vary = poseA_body
        pose_fixed = poseB_body
        go_vary, go_fixed = goA, goB
        tr_vary, tr_fixed = trA, trB
    else:  # "B"
        betas_vary = betasB.clone()
        betas_fixed = betasA
        pose_vary = poseB_body
        pose_fixed = poseA_body
        go_vary, go_fixed = goB, goA
        tr_vary, tr_fixed = trB, trA

    for scale in beta_scales:
        print(
            f"  Scale {scale:.1f}: betas mean {betas_vary.mean().item():.3f} -> {(scale * betas_vary.std() + betas_vary.mean()).item():.3f}")

        # Scale betas
        betas_scaled = betas_vary * scale

        # Export
        if vary_person == "A":
            export_single_pair_obj(
                bm=bm,
                poseA=poseA_body.cpu(),
                poseB=poseB_body.cpu(),
                goA=goA, goB=goB,
                trA=trA, trB=trB,
                betasA=betas_scaled, betasB=betasB,
                out_dir=out_dir,
                tag=f"frame{frame_id}_{vary_person}_beta_scale_{scale:+.2f}",
            )
        else:
            export_single_pair_obj(
                bm=bm,
                poseA=poseA_body.cpu(),
                poseB=poseB_body.cpu(),
                goA=goA, goB=goB,
                trA=trA, trB=trB,
                betasA=betasA, betasB=betas_scaled,
                out_dir=out_dir,
                tag=f"frame{frame_id}_{vary_person}_beta_scale_{scale:+.2f}",
            )

    print(f"\n✅ Saved {len(beta_scales) + 1} OBJ files to: {out_dir}")
    print(f"Files: baseline + {len(beta_scales)} beta variations for {vary_person}")

    # Summary table
    print(f"\nBeta variation summary:")
    print(f"  Original {vary_person} betas mean: {betas_vary.mean().item():.3f}")
    print(f"  Scale range: {-2.0} to {2.0}")
    print(f"  Output files named: frameXXXX_{vary_person}_beta_scale_XX.XX")

    return {
        'frame_id': frame_id,
        'betas_original': betas_vary.cpu().numpy(),
        'beta_scales': beta_scales,
        'out_dir': out_dir
    }


def vary_all_betas(frame_index=60, dataset_pattern=("pair00/hug00/smplx_npz/*.npz",),
                   out_dir="../output/beta_variation_both"):
    """
    Vary BOTH persons' betas independently (9x9 = 81 combinations).
    """
    os.makedirs(out_dir, exist_ok=True)

    device = "cpu"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D"

    bm = BodyModel(bm_fname=smplx_npz, num_betas=16).to(device)

    ds = Hi4DMultiSequence(hi4d_root=hi4d_root, include_patterns=dataset_pattern)
    poseA_body, poseB_body, goA, goB, trA, trB, betasA, betasB, frame_id = ds[frame_index]

    # Batch dimensions
    poseA_body = poseA_body.unsqueeze(0).to(device)
    poseB_body = poseB_body.unsqueeze(0).to(device)
    goA = goA.unsqueeze(0).to(device)
    goB = goB.unsqueeze(0).to(device)
    trA = trA.unsqueeze(0).to(device)
    trB = trB.unsqueeze(0).to(device)
    betasA_orig = betasA.unsqueeze(0).to(device)
    betasB_orig = betasB.unsqueeze(0).to(device)

    beta_scales = np.linspace(-1.5, 1.5, 5)  # 5x5=25 combinations for speed

    print(f"Varying BOTH betas (scale {-1.5:+.1f} to {1.5:+.1f}, {len(beta_scales)}^2 = {len(beta_scales) ** 2} files)")

    for i, scaleA in enumerate(beta_scales):
        for j, scaleB in enumerate(beta_scales):
            betasA_scaled = betasA_orig * scaleA
            betasB_scaled = betasB_orig * scaleB

            tag = f"frame{frame_id}_A{scaleA:+.2f}_B{scaleB:+.2f}"

            export_single_pair_obj(
                bm=bm,
                poseA=poseA_body.cpu(),
                poseB=poseB_body.cpu(),
                goA=goA, goB=goB,
                trA=trA, trB=trB,
                betasA=betasA_scaled, betasB=betasB_scaled,
                out_dir=out_dir,
                tag=tag,
            )

            if (i * len(beta_scales) + j) % 10 == 0:
                print(f"  Saved {i * len(beta_scales) + j + 1}/{len(beta_scales) ** 2}: {tag}")

    print(f"\n✅ Saved {len(beta_scales) ** 2} OBJ files to: {out_dir}")


if __name__ == "__main__":
    # Vary Person B betas (9 variations)
    print("=== VARYING PERSON B BETAS ===")
    results_B = vary_betas_and_export(
        frame_index=60,
        dataset_pattern=("pair00/hug00/smplx_npz/*.npz",),
        out_dir="../output/beta_var_B",
        vary_person="B"
    )

    # Uncomment to vary Person A instead:
    # results_A = vary_betas_and_export(
    #     frame_index=60,
    #     dataset_pattern=("pair00/hug00/smplx_npz/*.npz",),
    #     out_dir="../output/beta_var_A",
    #     vary_person="A"
    # )

    # Uncomment for both persons (25 files):
    # vary_all_betas(frame_index=60, out_dir="../output/beta_var_both")
