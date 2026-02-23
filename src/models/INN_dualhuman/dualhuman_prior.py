import torch
import torch.nn as nn

from .reaction_INN import RealNVP


class ReactionPrior(nn.Module):
    """
    Reaction prior on *Gaussian* VPoser latents:
    - encodes SMPL body poses for A and B via VPoser, getting (mu, log_sigma);
    - forms u = [mu, log_sigma] and learns an invertible map F: u_A -> u_B.
    """
    def __init__(self, vposer, latentD, hidden_dim=128, n_layers=4):
        super().__init__()

        self.vposer = vposer
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        self.latentD = int(latentD)
        self.u_dim = 2 * self.latentD  # [mu, log_sigma]

        self.flow = RealNVP(dim=self.u_dim,
                            hidden_dim=hidden_dim,
                            n_layers=n_layers)

    @torch.no_grad()
    def encode_pose_gauss(self, pose):
        """
        Encode pose with VPoser, return (mu, log_sigma).
        pose: [B, 21, 3] in VPoser format.
        """
        qz = self.vposer.encode(pose)      # distribution-like object

        mu = qz.mean                       # [B, D]
        # VPoser commonly has an attribute 'scale' = std
        if hasattr(qz, "scale"):
            std = qz.scale
        else:
            # fallback: assume 'std' attribute; change if your object differs
            std = qz.std

        log_sigma = torch.log(std + 1e-6)  # [B, D]
        return mu, log_sigma

    @torch.no_grad()
    def encode_pose_to_u(self, pose):
        """
        Encode pose -> u = [mu, log_sigma] of size 2*D.
        """
        mu, log_sigma = self.encode_pose_gauss(pose)
        u = torch.cat([mu, log_sigma], dim=-1)  # [B, 2D]
        return u, mu, log_sigma

    def forward(self, poseA, poseB):
        """
        For training:
        - encode poseA, poseB to uA, uB;
        - predict uB_pred = F(uA) and uA_pred = F^{-1}(uB).
        Returns dict with everything needed for losses.
        """
        with torch.no_grad():
            uA, muA, log_sigmaA = self.encode_pose_to_u(poseA)
            uB, muB, log_sigmaB = self.encode_pose_to_u(poseB)

        uB_pred, _ = self.flow(uA)         # A -> B
        uA_pred, _ = self.flow.inverse(uB) # B -> A

        # split predicted u back into (mu, log_sigma) for convenience
        muB_pred, log_sigmaB_pred = torch.split(uB_pred, self.latentD, dim=-1)
        muA_pred, log_sigmaA_pred = torch.split(uA_pred, self.latentD, dim=-1)

        return {
            "uA": uA,
            "uB": uB,
            "muA": muA,
            "muB": muB,
            "log_sigmaA": log_sigmaA,
            "log_sigmaB": log_sigmaB,
            "uB_pred": uB_pred,
            "uA_pred": uA_pred,
            "muB_pred": muB_pred,
            "log_sigmaB_pred": log_sigmaB_pred,
            "muA_pred": muA_pred,
            "log_sigmaA_pred": log_sigmaA_pred,
        }

    @torch.no_grad()
    def sample_reaction(self, poseA):
        """
        Given poseA, generate a reaction poseB_react:
        - encode A to uA = [muA, log_sigmaA],
        - predict uB_pred = F(uA),
        - decode the predicted muB with VPoser to body pose.
        """
        uA, muA, log_sigmaA = self.encode_pose_to_u(poseA)  # [B, 2D], [B,D], [B,D]
        uB_pred, _ = self.flow(uA)                          # [B, 2D]
        muB_pred, log_sigmaB_pred = torch.split(uB_pred, self.latentD, dim=-1)

        poseB_react = self.vposer.decode(muB_pred)["pose_body"]  # [B, 21, 3]
        return poseB_react





def kl_diag_gaussians(mu_p, log_sigma_p, mu_q, log_sigma_q):
    """
    KL( N(mu_p, sigma_p^2) || N(mu_q, sigma_q^2) ) for diagonal Gaussians.
    All tensors [B, D].
    """
    sigma_p2 = torch.exp(2.0 * log_sigma_p)
    sigma_q2 = torch.exp(2.0 * log_sigma_q)

    term_log = 2.0 * (log_sigma_q - log_sigma_p)          # log(sigma_q^2 / sigma_p^2)
    term_frac = (sigma_p2 + (mu_p - mu_q) ** 2) / sigma_q2
    kl = 0.5 * torch.sum(term_log + term_frac - 1.0, dim=-1)  # [B]
    return kl.mean()

def reaction_prior_loss(out, lambda_sym=1.0):
    """
    KL-based reaction prior loss on Gaussians.
    A->B: KL( q_B || q_B_pred )
    B->A: KL( q_A || q_A_pred )
    """
    muA = out["muA"]
    muB = out["muB"]
    log_sigmaA = out["log_sigmaA"]
    log_sigmaB = out["log_sigmaB"]

    muB_pred = out["muB_pred"]
    log_sigmaB_pred = out["log_sigmaB_pred"]
    muA_pred = out["muA_pred"]
    log_sigmaA_pred = out["log_sigmaA_pred"]

    # A -> B: want predicted q_B_pred close to true q_B
    loss_AB = kl_diag_gaussians(mu_p=muB, log_sigma_p=log_sigmaB,
                                mu_q=muB_pred, log_sigma_q=log_sigmaB_pred)

    # B -> A: want predicted q_A_pred close to true q_A
    loss_BA = kl_diag_gaussians(mu_p=muA, log_sigma_p=log_sigmaA,
                                mu_q=muA_pred, log_sigma_q=log_sigmaA_pred)

    loss = loss_AB + lambda_sym * loss_BA

    logs = {
        "loss_AB": loss_AB.item(),
        "loss_BA": loss_BA.item(),
        "loss_total": loss.item(),
    }
    return loss, logs