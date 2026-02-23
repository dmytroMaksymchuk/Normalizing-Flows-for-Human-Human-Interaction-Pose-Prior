import torch
import torch.nn as nn
from .conditional_inn import RealNVP


class ReactionPrior(nn.Module):

    def __init__(self, vposer, latentD, beta_dim=16, hidden_dim=128, n_layers=4):
        super().__init__()
        self.vposer = vposer
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        self.latentD = int(latentD)
        self.beta_dim = int(beta_dim)

        # Conditional flow: models p(z_B | z_A)
        # dim = latentD (target variable z_B)
        cond_dim = latentD + beta_dim * 2
        self.flow = RealNVP(
            dim=self.latentD,
            condition_dim=cond_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers
        )

    @torch.no_grad()
    def encode_pose(self, pose):
        qz = self.vposer.encode(pose)  # distribution-like object
        z = qz.mean  # use mean as deterministic latent code
        return z

    def _cond(self, za, betasA, betasB):
        return torch.cat([za, betasA, betasB], dim=-1)  # [B, latentD + 2*beta_dim]

    def forward(self, poseA, poseB, betasA, betasB):
        with torch.no_grad():
            z_A = self.encode_pose(poseA)  # [B, D]
            z_B = self.encode_pose(poseB)  # [B, D]

        cAB = self._cond(z_A, betasA, betasB)
        cBA = self._cond(z_B, betasB, betasA)

        # z_B -> z_base (normal distribution), conditioned on z_A, betasA, betasB
        # Terms to compute log p(z_B | z_A)
        z_base_from_B, log_det_B = self.flow.forward(z_B, c=cAB)

        # Symmetric loss, also model p(z_A | z_B)
        # interaction symmetry
        z_base_from_A, log_det_A = self.flow.forward(z_A, c=cBA)

        return {
            "z_A": z_A, "z_B": z_B,
            "z_base_from_B": z_base_from_B,
            "log_det_B": log_det_B,
            "z_base_from_A": z_base_from_A,
            "log_det_A": log_det_A,
        }

    @torch.no_grad()
    def sample_reaction(self, poseA, betasA, betasB, n_samples=1):
        z_A = self.encode_pose(poseA)  # [B, D]
        cAB = self._cond(z_A, betasA, betasB)  # [B, latentD + 2*beta_dim]

        z_B_samples = self.flow.sample(c=cAB, n_samples=n_samples)

        B, K, D = z_B_samples.shape

        # Flatten for decoding
        z_B_flat = z_B_samples.reshape(B * K, D)  # [B*n_samples, D]
        poseB_flat = self.vposer.decode(z_B_flat)["pose_body"]  # [B*n_samples, 21, 3]

        return poseB_flat.reshape(B, K, 21, 3) if n_samples > 1 else poseB_flat.reshape(B, 21, 3)


def reaction_prior_loss(out, lambda_sym=1.0):

    z_base_from_B = out["z_base_from_B"]  # [B, D]
    log_det_B = out["log_det_B"]  # [B]

    z_base_from_A = out["z_base_from_A"]  # [B, D]
    log_det_A = out["log_det_A"]  # [B]

    # Dimensionality
    dim = z_base_from_B.shape[1]

    # Log probability of base distribution p(z_base) = N(0, I)
    log_pz_B = -0.5 * torch.sum(z_base_from_B ** 2, dim=1) - 0.5 * dim * torch.log(torch.tensor(2 * 3.14159265359))
    log_pz_A = -0.5 * torch.sum(z_base_from_A ** 2, dim=1) - 0.5 * dim * torch.log(torch.tensor(2 * 3.14159265359))

    # Change of variables: log p(z_B | z_A) = log p(z_base) + log |det J|
    log_prob_B_given_A = log_pz_B + log_det_B  # [B]
    log_prob_A_given_B = log_pz_A + log_det_A  # [B]

    # Negative log-likelihood (we minimize NLL = maximize log-likelihood)
    nll_B = -log_prob_B_given_A.mean()
    nll_A = -log_prob_A_given_B.mean()

    # Total loss with symmetric regularization
    loss = nll_B + lambda_sym * nll_A

    logs = {
        "loss_AB": nll_B.item(),  # kept same key name for compatibility
        "loss_BA": nll_A.item(),  # kept same key name for compatibility
        "loss_total": loss.item(),
    }

    return loss, logs
