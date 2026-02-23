import torch
import torch.nn as nn
from .conditional_inn import RealNVP


class ReactionPrior(nn.Module):
    """
    Conditional Reaction Prior using cINN for p(z_B | z_A).

    Changed from original:
    - Now encodes poses to actual latent codes z (not [mu, log_sigma])
    - Flow is conditioned: models p(z_B | z_A)
    - Training uses negative log-likelihood (NLL), not KL
    - Sampling generates diverse reactions from base Gaussian
    """

    def __init__(self, vposer, latentD, hidden_dim=128, n_layers=4):
        super().__init__()
        self.vposer = vposer
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        self.latentD = int(latentD)

        # Conditional flow: models p(z_B | z_A)
        # dim = latentD (target variable z_B)
        # condition_dim = latentD (conditioning on z_A)
        self.flow = RealNVP(
            dim=self.latentD,
            condition_dim=self.latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers
        )

    @torch.no_grad()
    def encode_pose(self, pose):
        """
        Encode pose to VPoser latent code (using mean).

        pose: [B, 21, 3] in VPoser format

        Returns:
          z: [B, latentD]
        """
        qz = self.vposer.encode(pose)  # distribution-like object
        z = qz.mean  # use mean as deterministic latent code
        return z

    def forward(self, poseA, poseB):
        """
        Training forward pass.

        Encodes both poses to latents, then computes log-likelihood terms
        for both directions (A->B and B->A for symmetric loss).

        Returns dict with latents and log-det terms for NLL computation.
        """
        with torch.no_grad():
            z_A = self.encode_pose(poseA)  # [B, D]
            z_B = self.encode_pose(poseB)  # [B, D]

        # Forward: z_B -> z_base (encode), conditioned on z_A
        # This gives us the terms to compute log p(z_B | z_A)
        z_base_from_B, log_det_B = self.flow.forward(z_B, c=z_A)

        # For symmetric loss: also model p(z_A | z_B)
        # (helps training stability and captures interaction symmetry)
        z_base_from_A, log_det_A = self.flow.forward(z_A, c=z_B)

        return {
            "z_A": z_A,
            "z_B": z_B,
            "z_base_from_B": z_base_from_B,
            "log_det_B": log_det_B,
            "z_base_from_A": z_base_from_A,
            "log_det_A": log_det_A,
        }

    @torch.no_grad()
    def sample_reaction(self, poseA, n_samples=1):
        """
        Sample diverse reactions given poseA.

        This is the key difference from your original code:
        - Instead of deterministically predicting one reaction,
        - We can sample multiple diverse reactions from p(z_B | z_A).

        poseA: [B, 21, 3]
        n_samples: int, how many diverse reactions per poseA

        Returns:
          poseB_samples: [B, n_samples, 21, 3] if n_samples > 1
                         [B, 21, 3] if n_samples == 1 (for convenience)
         log_prob: [B, n_samples] log probability of each sample under the model
        """
        z_A = self.encode_pose(poseA)  # [B, D]

        # Sample z_B from p(z_B | z_A)
        # This samples z_base ~ N(0,I) and inverts: z_B = flow^{-1}(z_base | z_A)
        z_B_samples, log_prob = self.flow.sample(c=z_A, n_samples=n_samples)  # [B, n_samples, D], [B, n_samples]

        batch_size = z_B_samples.shape[0]
        num_samples = z_B_samples.shape[1]

        # Flatten for decoding
        z_B_flat = z_B_samples.reshape(batch_size * num_samples, self.latentD)

        # Decode to poses
        decoded = self.vposer.decode(z_B_flat)
        poseB_flat = decoded["pose_body"]  # [B*n_samples, 21, 3]

        # Reshape back
        if n_samples == 1:
            # For convenience, return [B, 21, 3] if only one sample
            poseB_samples = poseB_flat.reshape(batch_size, 21, 3)
        else:
            poseB_samples = poseB_flat.reshape(batch_size, num_samples, 21, 3)

        return poseB_samples, log_prob


def reaction_prior_loss(out, lambda_sym=1.0):
    """
    Negative log-likelihood (NLL) loss for conditional flow.

    Changed from original KL loss to proper cINN loss:

    Primary:   -log p(z_B | z_A)
    Symmetric: -log p(z_A | z_B)

    The log-likelihood is computed via change-of-variables:
      log p(z_B | z_A) = log p(z_base) + log |det J|

    where:
      z_base = flow.forward(z_B, c=z_A)
      log p(z_base) = -0.5 * ||z_base||^2 - const  (standard Gaussian)
    """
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
