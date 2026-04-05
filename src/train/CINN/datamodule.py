import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction


def smplx_interaction_collate(batch: list[SMPLX_Interaction]):
    """Collate a list of SMPLX_Interaction into batched tensors."""
    return SMPLX_Interaction(
        poseA    = torch.stack([b.poseA    for b in batch]),
        poseB    = torch.stack([b.poseB    for b in batch]),
        goA      = torch.stack([b.goA      for b in batch]).squeeze(1),
        goB      = torch.stack([b.goB      for b in batch]).squeeze(1),
        trA      = torch.stack([b.trA      for b in batch]),
        trB      = torch.stack([b.trB      for b in batch]),
        betasA   = torch.stack([b.betasA   for b in batch]),
        betasB   = torch.stack([b.betasB   for b in batch]),
        frame_id = [b.frame_id for b in batch],
    )

class Hi4DDataModule(pl.LightningDataModule):
    def __init__(
        self,
        hi4d_root: str,
        batch_size: int = 64,
        num_workers: int = 4,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        include_patterns=("*/*/smplx_npz/*.npz",),
        exclude_patterns=(),
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage=None):
        ds = Hi4DMultiSequence(
            hi4d_root=self.hparams.hi4d_root,
            include_patterns=self.hparams.include_patterns,
            exclude_patterns=self.hparams.exclude_patterns,
        )
        n = len(ds)
        test_n = int(self.hparams.test_ratio * n)
        val_n  = int(self.hparams.val_ratio * n)
        train_n = n - test_n - val_n
        g = torch.Generator().manual_seed(self.hparams.seed)
        self.train_ds, self.val_ds, self.test_ds = random_split(
            ds, [train_n, val_n, test_n], generator=g
        )

    def compute_translation_stats(self, device="cpu"):
        """
        Compute per-axis mean and std of d_rel (relative root translation)
        over the TRAINING set only. Call this after setup() and before fit().
        Returns mean [3], std [3] on the requested device.
        """
        from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix

        all_d_rel = []
        loader = DataLoader(
            self.train_ds,
            batch_size=256,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            collate_fn=smplx_interaction_collate,
        )
        with torch.no_grad():
            for batch in loader:
                trA = batch.trA.reshape(-1, 3)
                trB = batch.trB.reshape(-1, 3)
                goA = batch.goA.reshape(-1, 3)

                rot_A = axis_angle_to_matrix(goA)  # [B, 3, 3]
                d_rel = torch.bmm(
                    rot_A.transpose(1, 2),
                    (trB - trA).unsqueeze(-1)
                ).squeeze(-1)  # [B, 3]
                all_d_rel.append(d_rel)

        all_d_rel = torch.cat(all_d_rel, dim=0)  # [N_train, 3]
        mean = all_d_rel.mean(dim=0).to(device)
        std = all_d_rel.std(dim=0).to(device)
        print(f"[DataModule] Translation stats — mean: {mean}, std: {std}")
        return mean, std
    def _loader(self, ds, shuffle):
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            drop_last=shuffle,  # drop_last only for training
            collate_fn=smplx_interaction_collate,
            persistent_workers=self.hparams.num_workers > 0,
            pin_memory=True,
        )

    def train_dataloader(self): return self._loader(self.train_ds, shuffle=True)
    def val_dataloader(self):   return self._loader(self.val_ds,   shuffle=False)
    def test_dataloader(self):  return self._loader(self.test_ds,  shuffle=False)
