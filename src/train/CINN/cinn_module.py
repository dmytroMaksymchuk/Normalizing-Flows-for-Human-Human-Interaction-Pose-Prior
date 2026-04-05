import torch

from .base_module import BaseReactionPriorModule
from models.CINN.cinn_prior import ReactionPrior, reaction_prior_loss


class CINNModule(BaseReactionPriorModule):
    """Original p(z_B | z_A)"""

    def build_model(self, latentD, hidden_dim=256, n_layers=8, **_):
        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

    def forward_pass(self, batch):
        poseA, poseB, *_ = batch
        poseA = poseA.to(self.device)
        poseB = poseB.to(self.device)
        out = self.model(poseA, poseB)
        return reaction_prior_loss(out, lambda_sym=self.hparams.lambda_sym)

    @torch.no_grad()
    def sample(self, poseA, n_samples=1):
        return self.model.sample_reaction(poseA, n_samples=n_samples)
