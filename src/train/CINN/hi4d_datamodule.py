import os
import glob
import random
from pathlib import Path
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, ConcatDataset, Subset, Dataset
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction


def smplx_interaction_collate_batch(batch: list):
    """Collate a list of SMPLXInteraction into batched tensors."""
    return SMPLX_Interaction(
        poseA=torch.stack([b.poseA for b in batch]),
        poseB=torch.stack([b.poseB for b in batch]),
        goA=torch.stack([b.goA for b in batch]).squeeze(1),
        goB=torch.stack([b.goB for b in batch]).squeeze(1),
        trA=torch.stack([b.trA for b in batch]),
        trB=torch.stack([b.trB for b in batch]),
        betasA=torch.stack([b.betasA for b in batch]),
        betasB=torch.stack([b.betasB for b in batch]),
        frame_id=[b.frame_id for b in batch],
    )

class Hi4DDataModule(pl.LightningDataModule):
    """
    Window-based data module for Hi4D.

    Pipeline:
      1. Discover all sequence directories under hi4d_root.
      2. For each sequence, slice its frames into non-overlapping windows
         of `window_size` frames (partial tail windows are dropped).
      3. Collect all windows from all sequences into one list.
      4. Shuffle the window list with a fixed seed.
      5. Split the WINDOW list into train / val / test by ratio.

    This reduces random-frame leakage while still giving a large enough
    pool of test windows even when the total sequence count is small (~100).

    Hi4D directory structure:
        <hi4d_root>/
            pair01/
                hug01/   
                talk01/  
            pair02/
                ...
    """

    def __init__(
        self,
        hi4d_root: str,
        batch_size: int = 64,
        num_workers: int = 4,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        window_size: int = 30,          # frames per window (30 = 1 s at 30 fps)
        include_patterns: tuple = (
            "smplx_npz/*.npz",
            "augA/*.npz",
            "augB/*.npz",
        ),
        include_augmented_after_split: bool = False,
        exclude_patterns: tuple = (),
    ):
        super().__init__()
        self.save_hyperparameters()


    def _discover_sequences(self) -> list:
        """Return sorted list of sequence directories (pair<N>/<action>/)."""
        candidates = sorted(glob.glob(
            os.path.join(self.hparams.hi4d_root, "*", "*")
        ))
        seqs = [d for d in candidates if os.path.isdir(d)]
        if not seqs:
            raise FileNotFoundError(
                f"No sequence directories found under {self.hparams.hi4d_root}. "
                "Expected structure: <root>/pair<N>/<action>/."
            )
        return seqs

    def _make_windows(self, seq_ds: torch.utils.data.Dataset) -> list:
        """
        Slice a single-sequence dataset into non-overlapping Subset windows.
        Returns a list of Subset objects, each covering `window_size` frames.
        The last partial window (if any) is dropped.
        """
        W = self.hparams.window_size
        n = len(seq_ds)
        windows = []
        for start in range(0, n - W + 1, W):
            windows.append(Subset(seq_ds, list(range(start, start + W))))
        return windows

    def setup(self, stage=None):
        # 1. Load one Hi4DMultiSequence per sequence directory
        seq_dirs = self._discover_sequences()
        all_windows = []

        for seq_dir in seq_dirs:
            # Build windows from ORIGINAL frames only (smplx_npz/*.npz)
            ds = Hi4DMultiSequence(
                hi4d_root=seq_dir,
                include_patterns=("smplx_npz/*.npz",),
                exclude_patterns=self.hparams.exclude_patterns,
            )
            if len(ds) < self.hparams.window_size:
                # sequence too short for even one window — skip
                continue
            all_windows.extend(self._make_windows(ds))

        # 2. Shuffle the full window list with a fixed seed
        rng = random.Random(self.hparams.seed)
        rng.shuffle(all_windows)

        # 3. Split the window list by ratio
        n = len(all_windows)
        n_test  = max(1, round(self.hparams.test_ratio  * n))
        n_val   = max(1, round(self.hparams.val_ratio   * n))
        n_train = n - n_test - n_val

        assert n_train > 0, (
            f"Too few windows ({n}) for the requested split ratios."
        )

        train_windows = all_windows[:n_train]
        val_windows   = all_windows[n_train : n_train + n_val]
        test_windows  = all_windows[n_train + n_val :]

        print(
            f"[Hi4DDataModule] Window split | window_size={self.hparams.window_size} | "
            f"total_windows={n} | train={n_train}, val={n_val}, test={n_test}"
        )
        print(
            f"  approx frames: train={n_train * self.hparams.window_size}, "
            f"val={n_val * self.hparams.window_size}, "
            f"test={n_test * self.hparams.window_size}"
        )

        # 4. Each split is a ConcatDataset over its window Subsets
        self.train_ds = ConcatDataset(train_windows)
        self.val_ds   = ConcatDataset(val_windows)
        self.test_ds  = ConcatDataset(test_windows)

        # Optionally attach augmented frames to the training set while preserving windows
        if getattr(self.hparams, "include_augmented_after_split", False):
            # Collect augmented file paths corresponding to original train frames
            aug_paths: list[str] = []
            for w in train_windows:
                # w is a Subset(seq_ds, indices)
                seq_ds = w.dataset
                indices = getattr(w, "indices", None)
                if indices is None:
                    # PyTorch Subset stores indices as .indices
                    indices = w.indices
                for idx in indices:
                    try:
                        orig_path = seq_ds.files[idx]
                    except Exception:
                        continue
                    seq_dir = Path(orig_path).parent.parent
                    stem = Path(orig_path).stem
                    for aug_folder in ("augA", "augB"):
                        aug_dir = seq_dir / aug_folder
                        if not aug_dir.exists():
                            continue
                        for p in glob.glob(str(aug_dir / f"{stem}_aug*.npz")):
                            aug_paths.append(p)

            if aug_paths:
                class NPZFileDataset(Dataset):
                    def __init__(self, paths: list[str]):
                        self.paths = paths

                    def __len__(self):
                        return len(self.paths)

                    def __getitem__(self, idx):
                        return Hi4DMultiSequence.load_sample(self.paths[idx])

                aug_ds = NPZFileDataset(aug_paths)
                # Append augmented samples to the training ConcatDataset
                self.train_ds = ConcatDataset([self.train_ds, aug_ds])

    # Translation + rotation stats (train split only)
    def compute_proxemics_stats(self, device="cpu"):
        """
        Compute per-axis mean/std for:
          - d_rel (relative root translation in A's local frame) [3]
          - r_rel_6d (relative root rotation in 6D representation) [6]
        over the TRAINING set only.
        Call after setup() and before fit().
        Returns: trans_mean (3,), trans_std (3,), rot6d_mean (6,), rot6d_std (6,)
        on the requested device.
        """
        from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix, rotation_matrix_to_6d

        all_drel = []
        all_rrel6d = []
        loader = DataLoader(
            self.train_ds,
            batch_size=256,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            collate_fn=smplx_interaction_collate_batch,
        )
        with torch.no_grad():
            for batch in loader:
                trA  = batch.trA.reshape(-1, 3)
                trB  = batch.trB.reshape(-1, 3)
                goA  = batch.goA.reshape(-1, 3)
                goB  = batch.goB.reshape(-1, 3)
                rotA = axis_angle_to_matrix(goA)                # (B, 3, 3)
                rotB = axis_angle_to_matrix(goB)                # (B, 3, 3)
                d_rel = torch.bmm(
                    rotA.transpose(1, 2), (trB - trA).unsqueeze(-1)
                ).squeeze(-1)                                    # (B, 3)
                R_rel = torch.bmm(rotA.transpose(1, 2), rotB)   # (B, 3, 3)
                r_rel_6d = rotation_matrix_to_6d(R_rel)         # (B, 6)
                all_drel.append(d_rel)
                all_rrel6d.append(r_rel_6d)

        all_drel = torch.cat(all_drel, dim=0)                   # (N_train, 3)
        all_rrel6d = torch.cat(all_rrel6d, dim=0)               # (N_train, 6)

        trans_mean = all_drel.mean(dim=0).to(device)
        trans_std  = all_drel.std(dim=0).to(device)
        rot6d_mean = all_rrel6d.mean(dim=0).to(device)
        rot6d_std  = all_rrel6d.std(dim=0).to(device)

        print(
            f"[Hi4DDataModule] Proxemics stats | "
            f"trans_mean={trans_mean} | trans_std={trans_std} | "
            f"rot6d_mean={rot6d_mean} | rot6d_std={rot6d_std}"
        )
        return trans_mean, trans_std, rot6d_mean, rot6d_std

    def compute_translation_stats(self, device="cpu"):
        """Backward-compatible wrapper returning only translation stats."""
        trans_mean, trans_std, _, _ = self.compute_proxemics_stats(device=device)
        return trans_mean, trans_std

    # DataLoaders
    def _loader(self, ds, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            drop_last=shuffle,
            collate_fn=smplx_interaction_collate_batch,
            persistent_workers=self.hparams.num_workers > 0,
            pin_memory=True,
        )

    def train_dataloader(self): return self._loader(self.train_ds, shuffle=True)
    def val_dataloader(self):   return self._loader(self.val_ds,   shuffle=False)
    def test_dataloader(self):  return self._loader(self.test_ds,  shuffle=False)