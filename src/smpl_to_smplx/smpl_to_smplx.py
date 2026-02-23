import os
import pickle
import hashlib
import numpy as np

PKL_DIR = r"D:\Hi4D\pair00\dance00\smplx"  # folder with your .pkl files
BATCH_SIZE = 32                             # your fitting batch size

def file_hash(path, block_size=65536):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(block_size)
            if not data:
                break
            h.update(data)
    return h.hexdigest()

def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def main():
    pkl_files = sorted(
        [os.path.join(PKL_DIR, f) for f in os.listdir(PKL_DIR)
         if f.endswith(".pkl")]
    )
    print(f"Found {len(pkl_files)} PKL files")

    if not pkl_files:
        return

    num_batches = (len(pkl_files) + BATCH_SIZE - 1) // BATCH_SIZE

    for b in range(num_batches):
        start = b * BATCH_SIZE
        end = min((b + 1) * BATCH_SIZE, len(pkl_files))
        group = pkl_files[start:end]
        if len(group) <= 1:
            continue

        print(f"\nBatch {b}: files {start}..{end-1}")

        # compute hashes
        hashes = {p: file_hash(p) for p in group}

        # group by hash
        hash_to_files = {}
        for p, h in hashes.items():
            hash_to_files.setdefault(h, []).append(p)

        all_same_bytes = len(hash_to_files) == 1
        print("  Raw file hashes identical:", all_same_bytes)

        # print groups of identical files
        print("  Identical file groups:")
        for h, files in hash_to_files.items():
            if len(files) > 1:
                print("    Group (identical):")
                for f in files:
                    print(f"      {os.path.basename(f)}")
            else:
                print("    Unique file:")
                print(f"      {os.path.basename(files[0])}")

        # compare a few keys inside the PKLs across the group
        first_path = group[0]
        first = load_pkl(first_path)
        keys_to_check = ["body_pose", "global_orient", "transl", "betas"]

        print("  Key-wise equality vs first file:")
        for key in keys_to_check:
            if key not in first:
                continue
            ref = first[key]
            ref_np = ref.detach().cpu().numpy() if hasattr(ref, "detach") else np.asarray(ref)
            all_equal = True
            for path in group[1:]:
                d = load_pkl(path)
                if key not in d:
                    all_equal = False
                    break
                v = d[key]
                v_np = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
                if not np.array_equal(ref_np, v_np):
                    all_equal = False
                    break
            print(f"    '{key}': identical across entire group:", all_equal)

        # shapes from first file for sanity
        print("  Shapes in first file:", os.path.basename(first_path))
        for k, v in first.items():
            if hasattr(v, "shape"):
                print(f"    {k}: shape={tuple(v.shape)}")

if __name__ == "__main__":
    main()
