import torch
import torch.nn as nn
import torch.nn.functional as F

from .reaction_INN import RealNVP
from ..utils import axis_angle_to_matrix, compute_relative_transform


class ReactionPrior(nn.Module):
    """
        Reaction prior on *Gaussian* VPoser latents:
            - encodes SMPL body poses for A and B via VPoser, getting (mu, log_sigma);
            - forms u = [mu, log_sigma] and learns an invertible map F: u_A <-> u_B.
            - regresses relative translation and rotation (6D) from mu features.
    """

    TRANS_DIM = 3
    ROT_DIM = 6

    def __init__(self, vposer, latentD, hidden_dim=128, n_layers=4):
        super().__init__()

        self.vposer = vposer
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        self.latentD = int(latentD)
        self.u_dim = 2 * self.latentD  # [mu, log_sigma]

        self.register_buffer("u_mean", torch.zeros(self.u_dim))
        self.register_buffer("u_std", torch.ones(self.u_dim))

        self.flow = RealNVP(
            dim=self.u_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

        self.register_buffer("trans_mean", torch.zeros(self.TRANS_DIM))
        self.register_buffer("trans_std", torch.ones(self.TRANS_DIM))
        self.register_buffer("rot6d_mean", torch.zeros(self.ROT_DIM))
        self.register_buffer("rot6d_std", torch.ones(self.ROT_DIM))

        self.prox_head = nn.Sequential(
            nn.Linear(self.latentD * 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, self.TRANS_DIM + self.ROT_DIM),
        )

    def set_translation_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.trans_mean.copy_(mean)
        self.trans_std.copy_(std)

    def set_u_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.u_mean.copy_(mean)
        self.u_std.copy_(std.clamp(min=1e-6))

    def set_rotation_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.rot6d_mean.copy_(mean)
        self.rot6d_std.copy_(std)

    def set_proxemics_stats(
        self,
        trans_mean: torch.Tensor,
        trans_std: torch.Tensor,
        rot6d_mean: torch.Tensor,
        rot6d_std: torch.Tensor,
    ):
        self.set_translation_stats(trans_mean, trans_std)
        self.set_rotation_stats(rot6d_mean, rot6d_std)

    def _pack_prox(self, d_rel: torch.Tensor, r_rel_6d: torch.Tensor) -> torch.Tensor:
        d_norm = (d_rel - self.trans_mean) / (self.trans_std + 1e-8)
        r_norm = (r_rel_6d - self.rot6d_mean) / (self.rot6d_std + 1e-8)
        return torch.cat([d_norm, r_norm], dim=-1)

    def _unpack_prox(self, x: torch.Tensor):
        d_norm = x[:, : self.TRANS_DIM]
        r_norm = x[:, self.TRANS_DIM :]
        d_rel = d_norm * (self.trans_std + 1e-8) + self.trans_mean
        r_rel_6d = r_norm * (self.rot6d_std + 1e-8) + self.rot6d_mean
        return d_rel, r_rel_6d

    def _normalize_u(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.u_mean) / self.u_std

    def _denormalize_u(self, u_norm: torch.Tensor) -> torch.Tensor:
        return u_norm * self.u_std + self.u_mean

    def _prox_features(self, mu_ref: torch.Tensor, mu_tgt: torch.Tensor) -> torch.Tensor:
        return torch.cat([mu_ref, mu_tgt], dim=-1)  # [B, 2*latentD]

    @torch.no_grad()
    def encode_pose_gauss(self, pose):
        """
        Encode pose with VPoser, return (mu, log_sigma).
        pose: [B, 21, 3] in VPoser format.
        """
        qz        = self.vposer.encode(pose)
        mu        = qz.mean
        std       = qz.scale if hasattr(qz, "scale") else qz.std
        log_sigma = torch.log(std + 1e-6)
        return mu, log_sigma

    @torch.no_grad()
    def encode_pose_to_u(self, pose):
        """Encode pose -> u = [mu, log_sigma] of size 2*D."""
        mu, log_sigma = self.encode_pose_gauss(pose)
        u = torch.cat([mu, log_sigma], dim=-1)  # [B, 2D]
        return u, mu, log_sigma

    def forward(self, poseA, poseB, trans_A, rot_A, trans_B, rot_B, detach_prox_pred: bool = False):
        """
        Training forward pass.
        Encodes poseA and poseB to uA, uB, then runs bidirectional flow and
        regresses relative translation/rotation.
        Returns dict with everything needed for losses.
        """
        with torch.no_grad():
            uA, muA, log_sigmaA = self.encode_pose_to_u(poseA)
            uB, muB, log_sigmaB = self.encode_pose_to_u(poseB)

        uA_norm = self._normalize_u(uA)
        uB_norm = self._normalize_u(uB)

        uB_pred_norm, _ = self.flow.forward(uA_norm)   # A -> B
        uA_pred_norm, _ = self.flow.inverse(uB_norm)   # B -> A

        uB_pred = self._denormalize_u(uB_pred_norm)
        uA_pred = self._denormalize_u(uA_pred_norm)

        muB_pred = uB_pred[:, : self.latentD]
        muA_pred = uA_pred[:, : self.latentD]

        if detach_prox_pred:
            muB_pred = muB_pred.detach()
            muA_pred = muA_pred.detach()

        d_rel, r_rel_6d = compute_relative_transform(trans_A, rot_A, trans_B, rot_B)
        d_rel_inv, r_rel_6d_inv = compute_relative_transform(trans_B, rot_B, trans_A, rot_A)
        prox_target_AB = self._pack_prox(d_rel, r_rel_6d)
        prox_target_BA = self._pack_prox(d_rel_inv, r_rel_6d_inv)

        prox_pred_AB_norm = self.prox_head(self._prox_features(muA, muB_pred))
        prox_pred_BA_norm = self.prox_head(self._prox_features(muB, muA_pred))

        return {
            "uA": uA, "uB": uB,
            "muA": muA, "muB": muB,
            "log_sigmaA": log_sigmaA, "log_sigmaB": log_sigmaB,
            "uB_pred": uB_pred, "uA_pred": uA_pred,
            "d_rel": d_rel,
            "r_rel_6d": r_rel_6d,
            "d_rel_inv": d_rel_inv,
            "r_rel_6d_inv": r_rel_6d_inv,
            "prox_target_AB": prox_target_AB,
            "prox_target_BA": prox_target_BA,
            "prox_pred_AB_norm": prox_pred_AB_norm,
            "prox_pred_BA_norm": prox_pred_BA_norm,
        }

    @torch.no_grad()
    def sample_reaction(self, poseA, temperature: float = 1.0):
        """
        Given poseA, generate a reaction poseB by sampling from the learned distribution:
          - encode A to uA = [muA, log_sigmaA],
          - predict uB_pred = F(uA) = [muB_pred, log_sigmaB_pred],
          - sample z_B ~ N(muB_pred, exp(log_sigmaB_pred)),
          - decode z_B with VPoser to body pose.
        """
        uA, muA, _ = self.encode_pose_to_u(poseA)
        uA_norm = self._normalize_u(uA)
        uB_pred_norm, _ = self.flow.forward(uA_norm)
        uB_pred = self._denormalize_u(uB_pred_norm)
        muB_pred, log_sigmaB_pred = torch.split(uB_pred, self.latentD, dim=-1)
        
        # Sample from the predicted Gaussian distribution
        sigmaB_pred = torch.exp(log_sigmaB_pred)
        eps = temperature * torch.randn_like(muB_pred)
        z_B = muB_pred + sigmaB_pred * eps
        
        poseB_react = self.vposer.decode(z_B)["pose_body"]

        muB_sampled, _ = self.encode_pose_gauss(poseB_react)
        prox_pred_norm = self.prox_head(self._prox_features(muA, muB_sampled))
        d_rel_pred, r_rel_6d_pred = self._unpack_prox(prox_pred_norm)

        return poseB_react, d_rel_pred, r_rel_6d_pred


def reaction_prior_loss(out, lambda_sym=1.0, lambda_prox=1.0, latentD=None):
    """
    MSE-based reaction prior loss.
      A->B: MSE( uB_pred, uB )
      B->A: MSE( uA_pred, uA )
    """
    uB_pred = out["uB_pred"]
    uA_pred = out["uA_pred"]
    uB      = out["uB"].detach()
    uA      = out["uA"].detach()

    loss_AB = F.mse_loss(uB_pred, uB)
    loss_BA = F.mse_loss(uA_pred, uA)

    prox_target_AB = out["prox_target_AB"].detach()
    prox_target_BA = out["prox_target_BA"].detach()
    prox_pred_AB_norm = out["prox_pred_AB_norm"]
    prox_pred_BA_norm = out["prox_pred_BA_norm"]

    loss_prox_AB = F.mse_loss(prox_pred_AB_norm, prox_target_AB)
    loss_prox_BA = F.mse_loss(prox_pred_BA_norm, prox_target_BA)

    loss = loss_AB + lambda_sym * loss_BA + lambda_prox * (loss_prox_AB + lambda_sym * loss_prox_BA)

    logs = {
        "loss_AB":    loss_AB.item(),
        "loss_BA":    loss_BA.item(),
        "loss_prox_AB": loss_prox_AB.item(),
        "loss_prox_BA": loss_prox_BA.item(),
        "loss_total": loss.item(),
    }

    if latentD is not None:
        D = int(latentD)

        muB_pred,        log_sigmaB_pred = uB_pred[:, :D], uB_pred[:, D:]
        muB_target,      log_sigmaB_target = uB[:, :D],    uB[:, D:]
        muA_pred,        log_sigmaA_pred = uA_pred[:, :D], uA_pred[:, D:]
        muA_target,      log_sigmaA_target = uA[:, :D],    uA[:, D:]

        logs.update({
            # A -> B breakdown
            "loss_AB_mu":        F.mse_loss(muB_pred,        muB_target).item(),
            "loss_AB_log_sigma": F.mse_loss(log_sigmaB_pred, log_sigmaB_target).item(),
            # B -> A breakdown
            "loss_BA_mu":        F.mse_loss(muA_pred,        muA_target).item(),
            "loss_BA_log_sigma": F.mse_loss(log_sigmaA_pred, log_sigmaA_target).item(),
        })

    return loss, logs