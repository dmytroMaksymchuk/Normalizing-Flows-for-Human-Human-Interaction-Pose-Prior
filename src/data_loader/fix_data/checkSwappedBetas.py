import numpy as np
from pathlib import Path
import torch
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from external.human_body_prior.body_model.body_model import BodyModel


def detect_swapped_betas(hi4d_root, smplx_npz_path, height_threshold=0.001, height_axis=2):
    """
    Detect swapped betas by testing BOTH configurations:
    1. Original: (betasA, betasB) → compute |H_A - H_B|
    2. Swapped: (betasB, betasA) → compute |H_A - H_B|

    Flags sequence if swapped config has significantly smaller height diff.
    """
    # Load body model once
    bm = BodyModel(bm_fname=smplx_npz_path, num_betas=16, num_expressions=None)

    # Load dataset
    ds = Hi4DMultiSequence(hi4d_root=hi4d_root, include_patterns=("*/*/smplx_npz/*.npz",))

    # Group files by sequence to find first frame
    sequence_first_frames = {}
    for idx in range(len(ds)):
        _, _, _, _, _, _, _, _, fid = ds[idx]
        seq_id = "/".join(fid.split("/")[:2])
        if seq_id not in sequence_first_frames:
            sequence_first_frames[seq_id] = idx

    print(f"Found {len(sequence_first_frames)} sequences. Testing both beta configs...")
    print(f"Using height axis: {height_axis} (change to 0 if Z is index 0)")

    swapped_candidates = []
    total_tested = 0

    for seq_id, first_idx in sequence_first_frames.items():
        poseA, poseB, goA, goB, trA, trB, betasA, betasB, fid = ds[first_idx]

        # Test CONFIG 1: Original betas
        with torch.no_grad():
            outA_orig = bm(betas=betasA.unsqueeze(0), body_pose=poseA.unsqueeze(0),
                           root_orient=goA.unsqueeze(0), trans=trA.unsqueeze(0))
            outB_orig = bm(betas=betasB.unsqueeze(0), body_pose=poseB.unsqueeze(0),
                           root_orient=goB.unsqueeze(0), trans=trB.unsqueeze(0))

            hA_orig = torch.min(outA_orig.v[0, :, height_axis]).item()
            hB_orig = torch.min(outB_orig.v[0, :, height_axis]).item()
            diff_orig = abs(hA_orig - hB_orig)

        # Test CONFIG 2: SWAPPED betas
        with torch.no_grad():
            outA_swap = bm(betas=betasB.unsqueeze(0), body_pose=poseA.unsqueeze(0),  # betasB on A pose
                           root_orient=goA.unsqueeze(0), trans=trA.unsqueeze(0))
            outB_swap = bm(betas=betasA.unsqueeze(0), body_pose=poseB.unsqueeze(0),  # betasA on B pose
                           root_orient=goB.unsqueeze(0), trans=trB.unsqueeze(0))

            hA_swap = torch.min(outA_swap.v[0, :, height_axis]).item()
            hB_swap = torch.min(outB_swap.v[0, :, height_axis]).item()
            diff_swap = abs(hA_swap - hB_swap)

        total_tested += 1
        improvement = diff_orig - diff_swap


        swapped_candidates.append({
            'sequence': seq_id,
            'frame_id': fid,
            'orig_diff': diff_orig,
            'swap_diff': diff_swap,
            'improvement': improvement,
            'hA_orig': hA_orig, 'hB_orig': hB_orig,
            'hA_swap': hA_swap, 'hB_swap': hB_swap,
            'recommended': 'SWAP BETAS'
        })
        print(f"🔄 {seq_id:<25} | orig: {diff_orig:.3f}m → swap: {diff_swap:.3f}m (↓{improvement:.3f}m)")


    # Results table
    print("\n" + "=" * 100)
    print("SWAPPED BETA CANDIDATES (sorted by improvement)")
    print("=" * 100)
    print(f"{'Rank':<4} {'Seq':<25} {'Orig ΔH':<8} {'Swap ΔH':<8} {'Gain':<6} {'Recommended'}")
    print("-" * 100)

    swapped_candidates.sort(key=lambda x: x['improvement'], reverse=True)

    for i, cand in enumerate(swapped_candidates, 1):
        print(f"{i:<4} {cand['sequence']:<25} {cand['orig_diff']:<8.3f} {cand['swap_diff']:<8.3f} "
              f"{cand['improvement']:<6.3f} {cand['recommended']}")

    print(f"\nSUMMARY: {len(swapped_candidates)}/{total_tested} sequences need beta swap")
    print(f"Height axis used: {height_axis}")

    return swapped_candidates


if __name__ == "__main__":
    hi4d_root = r"D:/Hi4D"
    smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    print("\n=== Testing height_axis=1 (just for sanity check) ===")
    candidates_z1 = detect_swapped_betas(hi4d_root, smplx_npz, height_threshold=0.01, height_axis=1)

    print("Use the axis with MORE candidates + bigger improvements!")
