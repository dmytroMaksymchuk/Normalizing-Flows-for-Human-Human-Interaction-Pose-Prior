import torch
import pytorch_lightning as pl
from src.utils.utils import export_pair_obj


class VisualizationCallback(pl.Callback):
    """
    Decoupled visualization, works with any module that implements .sample().
    Pass vis_indices and the full dataset for occasional OBJ export.
    """

    def __init__(self, dataset, bm, out_dir, vis_indices=(20, 50, 70),
                 n_samples=5, every_n_epochs=10):
        self.dataset = dataset
        self.bm = bm
        self.out_dir = out_dir
        self.vis_indices = vis_indices
        self.n_samples = n_samples
        self.every_n_epochs = every_n_epochs

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch % self.every_n_epochs != 0:
            return

        pl_module.eval()
        device = pl_module.device

        for ind in self.vis_indices:
            item = self.dataset[ind]  # SMPLX_Interaction object

            # Access fields by name instead of tuple unpacking
            poseA = item.poseA
            poseB = item.poseB
            goA = item.goA
            goB = item.goB
            trA = item.trA
            trB = item.trB
            betasA = item.betasA
            betasB = item.betasB
            frame_id = item.frame_id

            poseA_b  = poseA.unsqueeze(0).to(device)
            poseB_gt = poseB.unsqueeze(0).to(device)
            goA_b    = goA.unsqueeze(0).to(device)
            trA_b    = trA.unsqueeze(0).to(device)

            # GT export
            export_pair_obj(
                bm=self.bm,
                poseA=poseA_b.cpu(), poseB=poseB_gt.cpu(),
                goA=goA.unsqueeze(0), goB=goB.unsqueeze(0),
                trA=trA.unsqueeze(0), trB=trB.unsqueeze(0),
                betasA=betasA.unsqueeze(0), betasB=betasB.unsqueeze(0),
                out={"poseA_hat": poseA_b.cpu(), "poseB_hat": poseB_gt.cpu()},
                out_dir=self.out_dir,
                tag=f"frame{frame_id}_ep{trainer.current_epoch:04d}_GT",
            )

            # Sample diverse reactions
            with torch.no_grad():
                samples_out = pl_module.sample(
                    poseA_b, trans_A=trA_b, rot_A=goA_b,
                    n_samples=self.n_samples
                )
            poseB_samples = samples_out[0]  # [1, n_samples, 21, 3]

            for s in range(self.n_samples):
                poseB_s = poseB_samples[0, s].unsqueeze(0).cpu()
                export_pair_obj(
                    bm=self.bm,
                    poseA=poseA_b.cpu(), poseB=poseB_s,
                    goA=goA.unsqueeze(0), goB=goB.unsqueeze(0),
                    trA=trA.unsqueeze(0), trB=trB.unsqueeze(0),
                    betasA=betasA.unsqueeze(0), betasB=betasB.unsqueeze(0),
                    out={"poseA_hat": poseA_b.cpu(), "poseB_hat": poseB_s},
                    out_dir=self.out_dir,
                    tag=f"frame{frame_id}_ep{trainer.current_epoch:04d}_s{s}",
                )
