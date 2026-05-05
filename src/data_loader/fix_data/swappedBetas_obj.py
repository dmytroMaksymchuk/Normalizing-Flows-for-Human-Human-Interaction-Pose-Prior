import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from external.human_body_prior.body_model.body_model import BodyModel

# ---- your helpers (assumed imported) ----
# export_single_pair_obj(...)
from src.utils.utils import export_single_pair_obj

def _safe_tag(s: str) -> str:
    # OBJ filenames: keep it simple
    return re.sub(r"[^a-zA-Z0-9_\-\/]+", "_", s).replace("/", "__")

def export_first_frame_original_and_swapped(
    hi4d_root: str,
    smplx_npz: str,
    out_dir: str,
    include_patterns=("*/*/smplx_npz/*.npz",),
    num_betas: int = 16,
    limit_sequences: int | None = None,
):
    """
    For each sequence (pairXX/activityYY), take the FIRST encountered frame and export:
      - <seq>__<frame>__orig_pair.obj   (original betas)
      - <seq>__<frame>__swap_pair.obj   (betas swapped between A and B)

    Uses your export_single_pair_obj which calls BodyModel with (pose_body, root_orient, trans, betas). [web:11]
    """
    out_dir = Path(out_dir)
    (out_dir / "orig").mkdir(parents=True, exist_ok=True)
    (out_dir / "swap").mkdir(parents=True, exist_ok=True)

    bm = BodyModel(bm_fname=smplx_npz, num_betas=num_betas, num_expressions=None).to("cpu")

    ds = Hi4DMultiSequence(hi4d_root=hi4d_root, include_patterns=include_patterns)

    # Pick first frame index per sequence
    first_idx_for_seq = {}
    for idx in range(len(ds)):
        *_, fid = ds[idx]
        seq_id = "/".join(fid.split("/")[:2])  # pairXX/activityYY
        if seq_id not in first_idx_for_seq:
            first_idx_for_seq[seq_id] = idx
            if limit_sequences is not None and len(first_idx_for_seq) >= limit_sequences:
                break

    print(f"Found {len(first_idx_for_seq)} sequences. Exporting 2 OBJs per sequence...")

    for k, (seq_id, idx) in enumerate(sorted(first_idx_for_seq.items()), 1):
        poseA, poseB, goA, goB, trA, trB, betasA, betasB, fid = ds[idx]

        # Ensure batch dimension
        poseA = poseA.unsqueeze(0)  # [1,21,3]
        poseB = poseB.unsqueeze(0)
        goA   = goA.unsqueeze(0)    # [1,3]
        goB   = goB.unsqueeze(0)
        trA   = trA.unsqueeze(0)    # [1,3]
        trB   = trB.unsqueeze(0)
        betasA = betasA.unsqueeze(0)  # [1,num_betas?]
        betasB = betasB.unsqueeze(0)

        # If dataset stores more betas than the BodyModel was created with, slice
        if betasA.shape[1] != num_betas:
            betasA = betasA[:, :num_betas]
        if betasB.shape[1] != num_betas:
            betasB = betasB[:, :num_betas]

        base = _safe_tag(f"{seq_id}/{Path(fid).name}")  # includes frame name
        print(f"[{k:03d}/{len(first_idx_for_seq):03d}] {seq_id} @ {fid} -> {base}")

        # 1) Original betas
        export_single_pair_obj(
            bm=bm,
            poseA=poseA, poseB=poseB,
            goA=goA, goB=goB,
            trA=trA, trB=trB,
            betasA=betasA, betasB=betasB,
            out_dir=out_dir / "orig",
            tag=f"{base}__orig",
        )

        # 2) Swapped betas
        export_single_pair_obj(
            bm=bm,
            poseA=poseA, poseB=poseB,
            goA=goA, goB=goB,
            trA=trA, trB=trB,
            betasA=betasB, betasB=betasA,  # swap here
            out_dir=out_dir / "swap",
            tag=f"{base}__swap",
        )

    print(f"Done. Wrote OBJs under:\n  {out_dir/'orig'}\n  {out_dir/'swap'}")

if __name__ == "__main__":
    export_first_frame_original_and_swapped(
        hi4d_root=r"D:/Hi4D",
        smplx_npz=r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz",
        out_dir=r"../output/beta_swap_debug_first_frames",
        include_patterns=("*/*/smplx_npz/*.npz",),
        num_betas=16,
        limit_sequences=None,  # or e.g. 20 for quick test
    )
