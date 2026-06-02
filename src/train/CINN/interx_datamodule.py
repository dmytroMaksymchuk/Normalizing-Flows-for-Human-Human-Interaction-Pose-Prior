from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Subset

from data_loader.InterX_Dataloader import build_interx_splits, build_interx_processed_splits
from train.CINN.hi4d_datamodule import smplx_interaction_collate_batch


class InterXDataModule(pl.LightningDataModule):
    def __init__(
        self,
        interx_root: str,
        batch_size: int = 64,
        num_workers: int = 4,
        splits_dir: str | None = None,
        fps_downsample: int = 4,
        data_source: str = "raw",
        subset_ratio: float = 1.0,
        subset_seed: int = 13,
    ):
        super().__init__()
        self.save_hyperparameters()

    @staticmethod
    def _subset_dataset(ds, ratio: float, seed: int):
        if ratio >= 1.0:
            return ds
        n = len(ds)
        if n <= 1:
            return ds
        keep = max(1, int(n * ratio))
        g = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n, generator=g)[:keep].tolist()
        return Subset(ds, indices)

    def setup(self, stage=None):
        # Use centralized split builder to ensure consistency with evaluation code
        data_source = str(self.hparams.data_source).lower()
        if data_source == "processed":
            if int(self.hparams.fps_downsample) > 1:
                print(
                    "[InterXDataModule] NOTE: processed Inter-X is already downsampled to 30fps. "
                    "Consider fps_downsample=1 to avoid double downsampling."
                )
            _, self.train_ds, self.val_ds, self.test_ds = build_interx_processed_splits(
                interx_root=self.hparams.interx_root,
                fps_downsample=self.hparams.fps_downsample,
                split=None,  # Load all splits
            )
        else:
            _, self.train_ds, self.val_ds, self.test_ds = build_interx_splits(
                interx_root=self.hparams.interx_root,
                fps_downsample=self.hparams.fps_downsample,
                split=None,  # Load all splits
            )

        ratio = float(self.hparams.subset_ratio)
        if ratio < 1.0:
            self.train_ds = self._subset_dataset(self.train_ds, ratio, self.hparams.subset_seed)
            self.val_ds = self._subset_dataset(self.val_ds, ratio, self.hparams.subset_seed + 1)
            self.test_ds = self._subset_dataset(self.test_ds, ratio, self.hparams.subset_seed + 2)

        print(
            f"[InterXDataModule] "
            f"train={len(self.train_ds)}, val={len(self.val_ds)}, test={len(self.test_ds)} frames"
        )

    def compute_proxemics_stats(self, device: str = "cpu"):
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
                trA = batch.trA.reshape(-1, 3)
                trB = batch.trB.reshape(-1, 3)
                goA = batch.goA.reshape(-1, 3)
                goB = batch.goB.reshape(-1, 3)
                rotA = axis_angle_to_matrix(goA)
                rotB = axis_angle_to_matrix(goB)
                d_rel = torch.bmm(rotA.transpose(1, 2), (trB - trA).unsqueeze(-1)).squeeze(-1)
                R_rel = torch.bmm(rotA.transpose(1, 2), rotB)
                r_rel_6d = rotation_matrix_to_6d(R_rel)
                all_drel.append(d_rel)
                all_rrel6d.append(r_rel_6d)

        all_drel = torch.cat(all_drel, dim=0)
        all_rrel6d = torch.cat(all_rrel6d, dim=0)
        trans_mean = all_drel.mean(dim=0).to(device)
        trans_std = all_drel.std(dim=0).to(device)
        rot6d_mean = all_rrel6d.mean(dim=0).to(device)
        rot6d_std = all_rrel6d.std(dim=0).to(device)
        print(
            f"[InterXDataModule] Proxemics stats | "
            f"trans_mean={trans_mean} | trans_std={trans_std} | "
            f"rot6d_mean={rot6d_mean} | rot6d_std={rot6d_std}"
        )
        return trans_mean, trans_std, rot6d_mean, rot6d_std

    def compute_translation_stats(self, device: str = "cpu"):
        """Backward-compatible wrapper returning only translation stats."""
        trans_mean, trans_std, _, _ = self.compute_proxemics_stats(device=device)
        return trans_mean, trans_std

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        num_workers = self.hparams.num_workers
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=shuffle,
            collate_fn=smplx_interaction_collate_batch,
            persistent_workers=num_workers > 0,
            pin_memory=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

    def train_dataloader(self):
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_ds, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test_ds, shuffle=False)