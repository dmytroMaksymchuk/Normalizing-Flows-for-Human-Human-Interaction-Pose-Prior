import shutil
from pathlib import Path

import numpy as np


def swap_betas_in_npz(src_npz: Path, dst_npz: Path):
    """
    Load one .npz, swap betas[0] <-> betas[1], and save to dst_npz.
    Keeps all other arrays/keys identical. [web:65][web:71]
    """
    dst_npz.parent.mkdir(parents=True, exist_ok=True)

    with np.load(src_npz, allow_pickle=True) as d:
        data = {k: d[k] for k in d.files}

    if "betas" not in data:
        raise KeyError(f"{src_npz}: missing key 'betas'")

    betas = np.array(data["betas"])
    if betas.ndim != 2 or betas.shape[0] != 2:
        raise ValueError(f"{src_npz}: expected betas shape (2, K), got {betas.shape}")

    betas_swapped = betas.copy()
    betas_swapped[0], betas_swapped[1] = betas[1].copy(), betas[0].copy()
    data["betas"] = betas_swapped

    # Save all arrays back under the same keys. [web:65][web:71]
    np.savez_compressed(dst_npz, **data)


def make_beta_swapped_copy(
    hi4d_root: str,
    out_root: str,
    include_patterns=("*/*/smplx_npz/*.npz",),
    swap_pairs=("01", "09", "12", "16", "21", "22", "23"),
    dry_run: bool = False,
):
    """
    Create a new dataset root mirroring hi4d_root.
    For selected pairXX, swap betas in any matched smplx_npz .npz; for all others, copy unchanged. [web:68]
    """
    hi4d_root = Path(hi4d_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    swap_set = {f"pair{p.zfill(2)}" for p in swap_pairs}

    # Collect files
    files = []
    for pat in include_patterns:
        files.extend(hi4d_root.glob(pat))
    if len(files) == 0:
        files = list(hi4d_root.rglob("smplx_npz/*.npz"))

    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No smplx_npz .npz found under {hi4d_root}")

    n_swap, n_copy = 0, 0
    for i, src in enumerate(files, 1):
        rel = src.relative_to(hi4d_root)
        dst = out_root / rel

        pair_dir = rel.parts[0]  # expected: pairXX
        do_swap = pair_dir in swap_set

        if do_swap:
            n_swap += 1
            if dry_run:
                print(f"[SWAP] {rel}")
            else:
                swap_betas_in_npz(src, dst)
        else:
            n_copy += 1
            if dry_run:
                print(f"[COPY] {rel}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)  # preserves timestamps/metadata on many platforms [web:68]

        if i % 2000 == 0:
            print(f"Processed {i}/{len(files)} ... (swap={n_swap}, copy={n_copy})")

    print(f"Done. Total: {len(files)} files, swapped: {n_swap}, copied: {n_copy}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    hi4d_root = r"D:/Hi4D"
    out_root = r"D:/Hi4D_smplx_npz_beta_swapped"  # e.g. "smplx_npz_beta_swapped" dataset copy

    make_beta_swapped_copy(
        hi4d_root=hi4d_root,
        out_root=out_root,
        include_patterns=("*/*/smplx_npz/*.npz",),
        swap_pairs=("01", "09", "12", "16", "21", "22", "23"),
        dry_run=False,  # set True to preview without writing
    )
