import torch
from .base_module import BaseReactionPriorModule
from models.CINN.cinn_proxemic_prior import ReactionPrior, reaction_prior_loss


class CINNProxemicsModule(BaseReactionPriorModule):
    """
    Joint p(z_B, d_rel, r_rel | z_A).
    Batch is expected to unpack as:
      poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids
    where goA/goB are [B, 3, 3] rotation matrices.
    """

    def build_model(self, latentD, hidden_dim=256, n_layers=8, **_):
        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

    def forward_pass(self, batch):
        poseA = batch.poseA.to(self.device)
        poseB = batch.poseB.to(self.device)
        goA = batch.goA.to(self.device)
        goB = batch.goB.to(self.device)
        trA = batch.trA.to(self.device)
        trB = batch.trB.to(self.device)
        out = self.model(poseA, poseB, trA, goA, trB, goB)
        return reaction_prior_loss(out, lambda_sym=self.hparams.lambda_sym)

    @torch.no_grad()
    def sample(self, poseA, trans_A, rot_A, n_samples=1):
        return self.model.sample_reaction(poseA, trans_A, rot_A,
                                          n_samples=n_samples)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=1e-4)
        return optimizer