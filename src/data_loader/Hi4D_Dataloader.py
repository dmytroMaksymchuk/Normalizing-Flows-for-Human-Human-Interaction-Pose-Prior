from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from evaluation.image_to_mesh.lib.body_model import wrap_axis_angle


@dataclass
class SMPLX_Interaction:
    poseA: torch.Tensor  # (21, 3)
    poseB: torch.Tensor
    goA: torch.Tensor  # (3,)
    goB: torch.Tensor
    trA: torch.Tensor  # (3,)
    trB: torch.Tensor
    betasA: torch.Tensor
    betasB: torch.Tensor
    frame_id: str


class Hi4DMultiSequence(Dataset):
    def __init__(
            self,
            hi4d_root: str,
            include_patterns: tuple = ("*/*/smplx_npz/*.npz", "*/smplx_npz/*.npz"),
            exclude_patterns: tuple = (),
            verbose: bool = True,
    ):
        self.hi4d_root = Path(hi4d_root)
        self.files = self._find_files(include_patterns, exclude_patterns)
        if verbose:
            print(f"[dataset] Found {len(self.files)} frames under {hi4d_root}")
            if exclude_patterns:
                print(f"[dataset] Excluding: {exclude_patterns}")

    def _find_files(self, include_patterns: tuple, exclude_patterns: tuple) -> list[str]:
        files = []
        for pat in include_patterns:
            files.extend(self.hi4d_root.glob(pat))
        
        # print first 5 found files for debugging
        if len(files) > 0:
            print(f"[dataset] Length: {len(files)}")
            print(f"[dataset] First 5 found files:")
            for f in files[:5]:
                print(f"  {f}")

        if exclude_patterns:
            excl = tuple(exclude_patterns)

            def is_excluded(p: Path) -> bool:
                p_posix = p.as_posix()
                rel_posix = p.relative_to(self.hi4d_root).as_posix()
                return any(Path(p_posix).match(ep) or Path(rel_posix).match(ep) for ep in excl)

            files = [p for p in files if not is_excluded(p)]

        if not files:
            raise FileNotFoundError(f"No .npz files found under {self.hi4d_root}")
        return sorted(str(p) for p in files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> SMPLX_Interaction:
        fpath = self.files[idx]
        return self.load_sample(fpath)

    @staticmethod
    def load_sample(fpath: str) -> SMPLX_Interaction:
        d = np.load(fpath, allow_pickle=True)

        # Load arrays
        body_pose = d["body_pose"].astype(np.float32)  # (2, 69)
        global_orient = d["global_orient"].astype(np.float32)  # (2, 3)
        transl = d["transl"].astype(np.float32)  # (2, 3)
        betas = d["betas"].astype(np.float32)  # (2, 10/16)

        # Process frame A (index 0)
        poseA = torch.from_numpy(body_pose[0, :63].reshape(21, 3))
        goA = torch.from_numpy(global_orient[0].reshape(1, 3))
        trA = torch.from_numpy(transl[0])
        betasA = torch.from_numpy(betas[0])

        # Process frame B (index 1)
        poseB = torch.from_numpy(body_pose[1, :63].reshape(21, 3))
        goB = torch.from_numpy(global_orient[1].reshape(1, 3))
        trB = torch.from_numpy(transl[1])
        betasB = torch.from_numpy(betas[1])

        # Canonicalize axis-angle to avoid wrap-induced bias between datasets.
        poseA = wrap_axis_angle(poseA)
        poseB = wrap_axis_angle(poseB)
        goA = wrap_axis_angle(goA)
        goB = wrap_axis_angle(goB)

        # Frame ID from path (consistent with original)
        fid = Path(fpath).parts[-4] + "/" + Path(fpath).parts[-3] + "/" + Path(fpath).stem

        return SMPLX_Interaction(poseA, poseB, goA, goB, trA, trB, betasA, betasB, fid)
