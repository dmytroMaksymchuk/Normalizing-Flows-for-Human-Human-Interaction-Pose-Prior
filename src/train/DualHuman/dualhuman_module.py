import torch
from train.CINN.base_module import BaseReactionPriorModule
from models.INN_dualhuman.dualhuman_prior import ReactionPrior, reaction_prior_loss


class DualHumanModule(BaseReactionPriorModule):
    """
    Lightning module for the unconditional DualHuman reaction prior.

    Models an invertible mapping F: u_A <-> u_B, where
        u = [mu, log_sigma]  (VPoser Gaussian latent, dim = 2 * latentD).

    Batch fields used:
        poseA, poseB : [B, 21, 3] body poses in VPoser format
    """

    def build_model(self, latentD, hidden_dim=128, n_layers=4, **_):
        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

    def forward_pass(self, batch):
        poseA = batch.poseA.to(self.device)
        poseB = batch.poseB.to(self.device)
        out = self.model(poseA, poseB)
        return reaction_prior_loss(out, lambda_sym=self.hparams.lambda_sym)

    @torch.no_grad()
    def sample(self, poseA):
        return self.model.sample_reaction(poseA)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.model.flow.parameters(),
            lr=self.hparams.lr,
            weight_decay=1e-4,
        )
