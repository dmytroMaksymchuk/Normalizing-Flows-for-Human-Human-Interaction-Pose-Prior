import os
import glob
import pickle
from pathlib import Path

import numpy as np
import torch

# ---- CONFIG ----
HI4D_ROOT = r"D:\Hi4D"
SMPLX_SUBDIR = "smplx"        # original batched PKLs
NEW_SUBDIR = "smplx_pkl"      # new per-sample PKLs (1 per original PKL)
# ---------------

def debatch_var_dict(var_dict, sample_idx, batch_len):
    """
    Extract the sample_idx-th entry from a batched var_dict.

    - If a tensor/array has first dim == batch_len, slice along dim 0.
    - Otherwise (faces, constants, etc.) keep as is.
    """
    single = {}
    for k, v in var_dict.items():
        if isinstance(v, torch.Tensor):
            if v.ndim >= 1 and v.shape[0] == batch_len:
                single[k] = v[sample_idx].detach().cpu()
            else:
                single[k] = v.detach().cpu()
        elif isinstance(v, np.ndarray):
            if v.ndim >= 1 and v.shape[0] == batch_len:
                single[k] = v[sample_idx].copy()
            else:
                single[k] = v.copy()
        else:
            single[k] = v
    return single

def infer_batch_len(var_dict):
    """
    Infer batch length from any batched tensor/array in var_dict.
    Returns int or None if nothing suitable is found.
    """
    for k, v in var_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            return int(v.shape[0])
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            return int(v.shape[0])
    return None

def process_smplx_folder(smplx_dir):
    """
    smplx_dir: path to .../pairXX/danceYY/smplx
    Creates sibling .../pairXX/danceYY/smplx_pkl with 1 debatched PKL
    per original PKL, reusing filenames, no increase in file count.
    """
    smplx_dir = Path(smplx_dir)
    out_dir = smplx_dir.parent / NEW_SUBDIR
    out_dir.mkdir(exist_ok=True)

    pkl_files = sorted(smplx_dir.glob("*.pkl"))
    if not pkl_files:
        print(f"[{smplx_dir}] no pkl files")
        return

    print(f"[{smplx_dir}] found {len(pkl_files)} pkl files")

    i = 0
    n = len(pkl_files)
    while i < n:
        # First file of the current batch group
        first_path = pkl_files[i]
        with open(first_path, "rb") as f:
            var_dict = pickle.load(f)

        batch_len = infer_batch_len(var_dict)
        if batch_len is None:
            print(f"  [WARN] {first_path.name}: could not infer batch length, copying as-is")
            # Just copy this PKL to output, then move on by 1
            out_path = (out_dir / first_path.name)
            with open(out_path, "wb") as f_out:
                pickle.dump(var_dict, f_out)
            i += 1
            continue

        # Determine how many PKL filenames we have available in this group
        remaining = n - i
        group_size = min(batch_len, remaining)
        group_paths = pkl_files[i : i + group_size]

        print(f"  Group starting at {first_path.name}: batch_len={batch_len}, using {group_size} files")

        # For each available filename in this group, assign one sample from var_dict
        for local_idx, target_path in enumerate(group_paths):
            sample_idx = local_idx
            if sample_idx >= batch_len:
                # Should not happen due to group_size=min(batch_len, remaining)
                break

            single_dict = debatch_var_dict(var_dict, sample_idx, batch_len)
            out_path = (out_dir / target_path.name)

            with open(out_path, "wb") as f_out:
                pickle.dump(single_dict, f_out)

        # Skip over the whole group in the input list
        i += group_size

    print(f"[{smplx_dir}] done, wrote debatched PKLs to {out_dir}")

def main():
    pattern = os.path.join(HI4D_ROOT, "pair*", "*", SMPLX_SUBDIR)
    smplx_dirs = sorted(glob.glob(pattern))
    print(f"Found {len(smplx_dirs)} smplx dirs")

    for smplx_dir in smplx_dirs:
        process_smplx_folder(smplx_dir)

if __name__ == "__main__":
    main()
