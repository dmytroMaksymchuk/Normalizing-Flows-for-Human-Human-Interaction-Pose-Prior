from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable
from bisect import bisect_right

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from data_loader.Hi4D_Dataloader import SMPLX_Interaction
from evaluation.image_to_mesh.lib.body_model import wrap_axis_angle


def _normalize_sequence_root(interx_root: str | Path) -> Path:
    root = Path(interx_root)
    motions_root = root / "motions"
    return motions_root if motions_root.exists() else root


def _load_npz_dict(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


@lru_cache(maxsize=32)
def _cached_npz_dict(path: str) -> dict[str, np.ndarray]:
    return _load_npz_dict(path)


def _reshape_pose_body(pose_body: np.ndarray) -> np.ndarray:
    pose_body = np.asarray(pose_body, dtype=np.float32)
    if pose_body.ndim == 3 and pose_body.shape[-1] == 3:
        if pose_body.shape[1] < 21:
            raise ValueError(f"Unexpected pose_body shape: {pose_body.shape}")
        return pose_body[:, :21, :]
    if pose_body.ndim == 2 and pose_body.shape[1] >= 63:
        return pose_body[:, :63].reshape(pose_body.shape[0], 21, 3)
    raise ValueError(f"Unexpected pose_body shape: {pose_body.shape}")


def _reshape_global_orient(root_orient: np.ndarray) -> np.ndarray:
    root_orient = np.asarray(root_orient, dtype=np.float32)
    if root_orient.ndim == 3 and root_orient.shape[1:] == (1, 3):
        return root_orient[:, 0, :]
    if root_orient.ndim == 2 and root_orient.shape[1] == 3:
        return root_orient
    raise ValueError(f"Unexpected root_orient shape: {root_orient.shape}")


def _reshape_translation(trans: np.ndarray) -> np.ndarray:
    trans = np.asarray(trans, dtype=np.float32)
    if trans.ndim == 2 and trans.shape[1] == 3:
        return trans
    if trans.ndim == 3 and trans.shape[1:] == (1, 3):
        return trans[:, 0, :]
    raise ValueError(f"Unexpected trans shape: {trans.shape}")


def _reshape_betas(betas: np.ndarray) -> np.ndarray:
    betas = np.asarray(betas, dtype=np.float32)
    if betas.ndim == 1:
        return betas.reshape(1, -1)
    if betas.ndim == 2:
        return betas
    raise ValueError(f"Unexpected betas shape: {betas.shape}")


def _split_processed_joint_data(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != 56 or data.shape[1] != 6:
        raise ValueError(f"Unexpected processed data shape: {data.shape}")
    p1 = data[:, :3]
    p2 = data[:, 3:]
    return p1, p2


def discover_sequence_dirs(
    interx_root: str | Path,
    split_ids: Iterable[str] | None = None,
) -> list[Path]:
    motions_root = _normalize_sequence_root(interx_root)
    allowed_ids = set(split_ids) if split_ids is not None else None

    seq_dirs: list[Path] = []
    for p1_path in sorted(motions_root.rglob("P1.npz")):
        seq_dir = p1_path.parent
        p2_path = seq_dir / "P2.npz"
        if not p2_path.exists():
            continue
        if allowed_ids is not None and seq_dir.name not in allowed_ids:
            continue
        seq_dirs.append(seq_dir)

    if not seq_dirs:
        raise FileNotFoundError(
            f"No Inter-X sequence directories found under {motions_root}"
        )
    return seq_dirs


@dataclass(frozen=True)
class InterXSamplePaths:
    seq_dir: Path
    p1_path: Path
    p2_path: Path


class InterXSequence(Dataset):
    def __init__(self, sequence_dir: str | Path, verbose: bool = False, fps_downsample: int = 4):
        """
        Args:
            sequence_dir: Path to the sequence directory containing P1.npz and P2.npz
            verbose: Whether to print debug info
            fps_downsample: Factor to downsample from 120fps (e.g., 4 gives 30fps)
        """
        self.sequence_dir = Path(sequence_dir)
        self.p1_path = self.sequence_dir / "P1.npz"
        self.p2_path = self.sequence_dir / "P2.npz"
        self.fps_downsample = fps_downsample

        if not self.p1_path.exists() or not self.p2_path.exists():
            raise FileNotFoundError(
                f"Expected P1.npz and P2.npz under {self.sequence_dir}"
            )

        p1 = _cached_npz_dict(str(self.p1_path))
        p2 = _cached_npz_dict(str(self.p2_path))
        
        self.pose_body_a = _reshape_pose_body(p1["pose_body"])
        self.pose_body_b = _reshape_pose_body(p2["pose_body"])
        self.global_orient_a = _reshape_global_orient(p1["root_orient"])
        self.global_orient_b = _reshape_global_orient(p2["root_orient"])
        self.transl_a = _reshape_translation(p1["trans"])
        self.transl_b = _reshape_translation(p2["trans"])
        self.betas_a = _reshape_betas(p1["betas"])
        self.betas_b = _reshape_betas(p2["betas"])
        
        self._length_original = min(
            self.pose_body_a.shape[0],
            self.pose_body_b.shape[0],
            self.global_orient_a.shape[0],
            self.global_orient_b.shape[0],
            self.transl_a.shape[0],
            self.transl_b.shape[0],
        )
        
        # Downsample: 120fps -> 30fps, keep every 4th frame
        self._length = self._length_original // fps_downsample
        self.frame_ids = [f"{self.sequence_dir.name}/{idx:06d}" for idx in range(self._length)]

        if verbose:
            print(f"[InterXSequence] {self.sequence_dir.name}: {self._length_original} frames (120fps) -> {self._length} frames ({120//fps_downsample}fps)")

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> SMPLX_Interaction:
        # Map downsampled index back to original 120fps frame index
        original_frame_idx = idx * self.fps_downsample
        frame_id = self.frame_ids[idx]  # Get frame ID for this sample
        return self.load_sample_cached(
            original_frame_idx,
            self.pose_body_a, self.pose_body_b,
            self.global_orient_a, self.global_orient_b,
            self.transl_a, self.transl_b,
            self.betas_a, self.betas_b,
            frame_id=frame_id,  # Pass frame ID
        )

    @staticmethod
    def load_sample_cached(frame_idx: int, pose_body_a, pose_body_b,
                          global_orient_a, global_orient_b, transl_a, transl_b,
                          betas_a, betas_b, frame_id: str = "") -> SMPLX_Interaction:
        """Load sample from pre-cached and pre-reshaped arrays (fast path)."""
        frame_idx = int(frame_idx)
        frame_idx = max(0, min(frame_idx, pose_body_a.shape[0] - 1))

        poseA = torch.from_numpy(pose_body_a[frame_idx])
        poseB = torch.from_numpy(pose_body_b[frame_idx])
        goA = torch.from_numpy(global_orient_a[frame_idx].reshape(1, 3))
        goB = torch.from_numpy(global_orient_b[frame_idx].reshape(1, 3))
        trA = torch.from_numpy(transl_a[frame_idx])
        trB = torch.from_numpy(transl_b[frame_idx])
        betasA = torch.from_numpy(betas_a[0])
        betasB = torch.from_numpy(betas_b[0])

        # Canonicalize axis-angle to avoid wrap-induced bias between datasets.
        poseA = wrap_axis_angle(poseA)
        poseB = wrap_axis_angle(poseB)
        goA = wrap_axis_angle(goA)
        goB = wrap_axis_angle(goB)

        return SMPLX_Interaction(poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id)


class InterXProcessedH5Dataset(Dataset):
    def __init__(
        self,
        h5_path: str | Path,
        fps_downsample: int = 1,
        betas_dim: int = 10,
        verbose: bool = False,
    ):
        self.h5_path = Path(h5_path)
        self.fps_downsample = int(max(1, fps_downsample))
        self.betas_dim = int(betas_dim)
        self._h5 = None

        if not self.h5_path.exists():
            raise FileNotFoundError(f"Processed Inter-X H5 not found: {self.h5_path}")

        with h5py.File(self.h5_path, "r") as f:
            keys = sorted(f.keys())
            if not keys:
                raise ValueError(f"No sequences found in {self.h5_path}")
            self.seq_keys = []
            self.seq_lengths = []
            self.seq_lengths_ds = []
            for key in keys:
                length = int(f[key].shape[0])
                length_ds = length // self.fps_downsample
                if length_ds <= 0:
                    continue
                self.seq_keys.append(key)
                self.seq_lengths.append(length)
                self.seq_lengths_ds.append(length_ds)

        if not self.seq_keys:
            raise ValueError(
                f"All sequences in {self.h5_path} are shorter than fps_downsample={self.fps_downsample}"
            )

        self.cum_lengths = np.cumsum(self.seq_lengths_ds).tolist()
        self._length = int(self.cum_lengths[-1])

        if verbose:
            total_frames = sum(self.seq_lengths)
            print(
                f"[InterXProcessedH5Dataset] {self.h5_path.name}: "
                f"{total_frames} frames -> {self._length} frames (fps_downsample={self.fps_downsample})"
            )

    def __len__(self) -> int:
        return self._length

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def _get_h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getitem__(self, idx: int) -> SMPLX_Interaction:
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index out of range: {idx}")

        seq_idx = bisect_right(self.cum_lengths, idx)
        prev = self.cum_lengths[seq_idx - 1] if seq_idx > 0 else 0
        local_idx = idx - prev
        frame_idx = local_idx * self.fps_downsample

        seq_key = self.seq_keys[seq_idx]
        data = self._get_h5()[seq_key][frame_idx]
        p1, p2 = _split_processed_joint_data(data)

        poseA = torch.from_numpy(p1[1:22])
        poseB = torch.from_numpy(p2[1:22])
        goA = torch.from_numpy(p1[0].reshape(1, 3))
        goB = torch.from_numpy(p2[0].reshape(1, 3))
        trA = torch.from_numpy(p1[-1])
        trB = torch.from_numpy(p2[-1])
        betasA = torch.zeros(self.betas_dim, dtype=torch.float32)
        betasB = torch.zeros(self.betas_dim, dtype=torch.float32)

        # Canonicalize axis-angle to avoid wrap-induced bias between datasets.
        poseA = wrap_axis_angle(poseA)
        poseB = wrap_axis_angle(poseB)
        goA = wrap_axis_angle(goA)
        goB = wrap_axis_angle(goB)

        frame_id = f"{seq_key}/{local_idx:06d}"
        return SMPLX_Interaction(poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id)


def build_interx_splits(
    interx_root: str | Path,
    fps_downsample: int = 4,
    split: str | None = None,
    return_full_ds: bool = True,
) -> tuple:
    """
    Build Inter-X datasets using official split files (train.txt, val.txt, test.txt).
    
    This centralized function ensures consistent split behavior across training and evaluation code.
    Splits are defined by official split files in <interx_root>/splits/, matching the training
    pipeline's sequence-based split.
    
    Args:
        interx_root (str or Path): Root directory of Inter-X dataset
        fps_downsample (int): FPS downsampling factor (120fps -> 30fps uses 4)
        split (str or None):
            - None: Return all splits (train, val, test)
            - "train"/"val"/"test": Return only the requested split
        return_full_ds (bool): If True, include full dataset (all sequences) in return value.
            Set to False for faster loading when you only need a specific split (e.g., for sampling).
    
    Returns:
        If split is None and return_full_ds=True:
            Tuple of (full_ds, train_ds, val_ds, test_ds)
        If split is None and return_full_ds=False:
            Tuple of (None, train_ds, val_ds, test_ds)
        If split is a string and return_full_ds=True:
            Tuple of (full_ds, split_ds)
        If split is a string and return_full_ds=False:
            Tuple of (None, split_ds)
        
        Example:
             # Fast: load only test split for sampling (skip full dataset)
             _, test_ds = build_interx_splits(
                 interx_root="/path/to/Inter-X-dataset",
                 split="test",
                 return_full_ds=False  # Skips loading all sequences
             )
             
             # For training: load all splits and need full dataset for validation
             full_ds, train_ds, val_ds, test_ds = build_interx_splits(
                 interx_root="/path/to/Inter-X-dataset",
                 return_full_ds=True
             )
    """
    interx_root = Path(interx_root)
    splits_dir = interx_root / 'splits'
    
    if not splits_dir.exists():
        raise FileNotFoundError(
            f"Inter-X splits directory not found: {splits_dir}\n"
            f"Expected structure: {interx_root}/splits/{{train,val,test}}.txt"
        )
    
    def _build_split_dataset(split_name: str) -> ConcatDataset:
        split_file = splits_dir / f'{split_name}.txt'
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        with open(split_file, 'r') as f:
            split_ids = [line.strip() for line in f if line.strip()]

        if not split_ids:
            raise ValueError(f"Split file is empty: {split_file}")

        seq_dirs = discover_sequence_dirs(interx_root, split_ids=split_ids)
        if not seq_dirs:
            raise ValueError(
                f"No sequences found for split '{split_name}'. "
                f"Check that split IDs in {split_file} match directory names in {interx_root}/motions/"
            )

        datasets = [InterXSequence(seq_dir, fps_downsample=fps_downsample) for seq_dir in seq_dirs]
        return ConcatDataset(datasets)

    # When a specific split is requested, only build that split.
    if split in ['train', 'val', 'test']:
        split_dataset = _build_split_dataset(split)
        if return_full_ds:
            full_seq_dirs = discover_sequence_dirs(interx_root)
            full_datasets = [InterXSequence(seq_dir, fps_downsample=fps_downsample) for seq_dir in full_seq_dirs]
            full_ds = ConcatDataset(full_datasets)
        else:
            full_ds = None

        return full_ds, split_dataset

    # Otherwise build the standard train/val/test tuple.
    split_datasets = {name: _build_split_dataset(name) for name in ['train', 'val', 'test']}

    # Load full dataset only if requested (expensive for large datasets)
    if return_full_ds:
        full_seq_dirs = discover_sequence_dirs(interx_root)
        full_datasets = [InterXSequence(seq_dir, fps_downsample=fps_downsample) for seq_dir in full_seq_dirs]
        full_ds = ConcatDataset(full_datasets)
    else:
        full_ds = None
    
    if split is None:
        return full_ds, split_datasets['train'], split_datasets['val'], split_datasets['test']
    else:
        raise ValueError(f"Unknown split: {split}. Must be None, 'train', 'val', or 'test'.")


def build_interx_processed_splits(
    interx_root: str | Path,
    fps_downsample: int = 1,
    split: str | None = None,
    return_full_ds: bool = True,
) -> tuple:
    """Build Inter-X datasets from processed H5 files (train/val/test)."""
    interx_root = Path(interx_root)
    processed_dir = interx_root / "processed" / "motions"

    if not processed_dir.exists():
        raise FileNotFoundError(
            f"Inter-X processed motions directory not found: {processed_dir}\n"
            f"Expected structure: {interx_root}/processed/motions/{{train,val,test}}.h5"
        )

    def _build_split_dataset(split_name: str) -> InterXProcessedH5Dataset:
        h5_path = processed_dir / f"{split_name}.h5"
        return InterXProcessedH5Dataset(h5_path, fps_downsample=fps_downsample)

    if split in ["train", "val", "test"]:
        split_dataset = _build_split_dataset(split)
        if return_full_ds:
            full_ds = ConcatDataset([
                _build_split_dataset("train"),
                _build_split_dataset("val"),
                _build_split_dataset("test"),
            ])
        else:
            full_ds = None
        return full_ds, split_dataset

    split_datasets = {name: _build_split_dataset(name) for name in ["train", "val", "test"]}

    if return_full_ds:
        full_ds = ConcatDataset([
            split_datasets["train"],
            split_datasets["val"],
            split_datasets["test"],
        ])
    else:
        full_ds = None

    if split is None:
        return full_ds, split_datasets["train"], split_datasets["val"], split_datasets["test"]
    raise ValueError(f"Unknown split: {split}. Must be None, 'train', 'val', or 'test'.")