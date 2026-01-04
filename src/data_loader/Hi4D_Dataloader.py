from pathlib import Path
import numpy as np

import torch
from torch.utils.data import Dataset



class Hi4DMultiSequence(Dataset):
    """
    Scans a Hi4D root and collects all frames as independent samples.
      ...

    Each .npz is one training sample (a paired frame).

    tensors:
        - poseA: [21,3] body pose of person A
        - poseB: [21,3] body pose of person B
        - goA:   [3]    global orientation of person A
        - goB:   [3]    global orientation of person B
        - trA:   [3]    translation of person A
        - trB:   [3]    translation of person B
        - fid:        stable frame id string (e.g. pair00/dance01/000010)
    """
    def __init__(self, hi4d_root, include_patterns=("*/*/smpl/*.npz", "*/smpl/*.npz")):
        hi4d_root = Path(hi4d_root)

        files = []
        for pat in include_patterns:
            files.extend(hi4d_root.glob(pat))

        if len(files) == 0:
            files = list(hi4d_root.rglob("smpl/*.npz"))

        self.files = sorted([str(p) for p in files])
        if len(self.files) == 0:
            raise FileNotFoundError(f"No npz found under: {hi4d_root}")

        print(f"[dataset] found {len(self.files)} frames under {hi4d_root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fpath = self.files[idx]
        d = np.load(fpath, allow_pickle=True)

        body_pose = d["body_pose"].astype(np.float32)          # (2, 69)
        global_orient = d["global_orient"].astype(np.float32)  # (2, 3)
        transl = d["transl"].astype(np.float32)                # (2, 3)

        # Throw away the hand poses (last 6 dims) because VPoser doesn't use them
        poseA = body_pose[0, :63].reshape(21, 3)
        poseB = body_pose[1, :63].reshape(21, 3)

        goA, goB = global_orient[0], global_orient[1]
        trA, trB = transl[0], transl[1]

        # Use a stable id that includes sequence + frame name
        fid = Path(fpath).parts[-4] + "/" + Path(fpath).parts[-3] + "/" + Path(fpath).stem  # pairXX/danceYY/000010

        return (
            torch.from_numpy(poseA), torch.from_numpy(poseB),
            torch.from_numpy(goA), torch.from_numpy(goB),
            torch.from_numpy(trA), torch.from_numpy(trB),
            fid
        )
