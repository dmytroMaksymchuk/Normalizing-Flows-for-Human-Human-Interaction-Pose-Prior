import torch
import torch.nn as nn
from .conditional_inn import RealNVP


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle [B, 3] -> rotation matrix [B, 3, 3] via Rodrigues."""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)   # [B, 1]
    axis  = aa / angle                                        # [B, 3]
    ca, sa = angle.cos(), angle.sin()

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)

    K = torch.stack([
        zeros, -z,  y,
        z,  zeros, -x,
       -y,  x,  zeros
    ], dim=-1).reshape(-1, 3, 3)

    I = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0)
    R = I + sa.unsqueeze(-1) * K + (1 - ca).unsqueeze(-1) * (K @ K)
    return R
def rotation_matrix_to_6d(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix [B, 3, 3] to 6D representation [B, 6].
    """
    return R[..., :2].permute(0, 2, 1).reshape(-1, 6)

def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation [B, 6] back to rotation matrix [B, 3, 3].
    Gram-Schmidt orthonormalization.
    """
    a1 = x[:, :3]
    a2 = x[:, 3:6]
    b1 = nn.functional.normalize(a1, dim=-1)
    b2 = nn.functional.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # [B, 3, 3]

class ReactionPrior(nn.Module):
    """
    cINN for p(z_B, d_rel, r_rel | z_A).
    Output:
        - z_B     : VPoser latent of person B              [B, latentD]
        - d_rel   : relative root translation (B w.r.t. A) [B, 3]
        - r_rel   : relative root orientation (6D)          [B, 6]
    Total output dim = latentD + 3 + 6 = latentD + 9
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
        self.joint_dim = self.latentD + self.TRANS_DIM + self.ROT_DIM

        self.register_buffer("trans_mean", torch.zeros(self.TRANS_DIM))
        self.register_buffer("trans_std", torch.ones(self.TRANS_DIM))

        self.flow = RealNVP(
            dim=self.joint_dim,  # now predicts z_B + d_rel + r_rel jointly
            condition_dim=self.latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers
        )

    def set_translation_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.trans_mean.copy_(mean)
        self.trans_std.copy_(std)

    def _pack(
        self,
        z_B: torch.Tensor,       # [B, latentD]
        d_rel: torch.Tensor,     # [B, 3]  raw (unnormalized)
        r_rel_6d: torch.Tensor,  # [B, 6]
    ) -> torch.Tensor:
        """Normalize translation and concatenate into a single flow target."""
        d_norm = (d_rel - self.trans_mean) / (self.trans_std + 1e-8)
        return torch.cat([z_B, d_norm, r_rel_6d], dim=-1)  # [B, joint_dim]

    def _unpack(self, x: torch.Tensor):
        """Split and denormalize flow output into (z_B, d_rel, r_rel_6d)."""
        z_B = x[:, :self.latentD]
        d_norm = x[:, self.latentD: self.latentD + self.TRANS_DIM]
        r_6d = x[:, self.latentD + self.TRANS_DIM:]
        d_rel = d_norm * (self.trans_std + 1e-8) + self.trans_mean
        return z_B, d_rel, r_6d

    @staticmethod
    def compute_relative_transform(
            trans_A: torch.Tensor,  # [B, 3]
            rot_A: torch.Tensor,  # [B, 3] axis-angle  OR  [B, 3, 3] rotation matrix
            trans_B: torch.Tensor,  # [B, 3]
            rot_B: torch.Tensor,  # [B, 3] axis-angle  OR  [B, 3, 3] rotation matrix
    ):
        """
        Accepts either axis-angle [B, 3] or rotation matrix [B, 3, 3].
        Converts to rotation matrix internally if needed.
        """
        # Normalize to rotation matrices
        if rot_A.dim() == 2:  # axis-angle [B, 3]
            rot_A = axis_angle_to_matrix(rot_A)  # [B, 3, 3]
        if rot_B.dim() == 2:
            rot_B = axis_angle_to_matrix(rot_B)

        d_rel = torch.bmm(
            rot_A.transpose(1, 2),
            (trans_B - trans_A).unsqueeze(-1)  # [B, 3, 1]
        ).squeeze(-1)  # [B, 3]

        R_rel = torch.bmm(rot_A.transpose(1, 2), rot_B)  # [B, 3, 3]
        r_rel_6d = rotation_matrix_to_6d(R_rel)  # [B, 6]

        return d_rel, r_rel_6d

    @torch.no_grad()
    def encode_pose(self, pose):
        """pose: [B, 21, 3] -> z: [B, latentD]"""
        return self.vposer.encode(pose).mean

    def forward(self, poseA, poseB, trans_A, rot_A, trans_B, rot_B):
        """
        Training forward pass.

        Args:
          poseA, poseB  : [B, 21, 3]  body poses in VPoser format
          trans_A/B     : [B, 3]      global root translations
          rot_A/B       : [B, 3, 3]   global root rotation matrices

        Returns dict with latents and log-det for NLL computation.
        """
        with torch.no_grad():
            z_A = self.encode_pose(poseA)  # [B, latentD]
            z_B = self.encode_pose(poseB)  # [B, latentD]

        d_rel, r_rel_6d = self.compute_relative_transform(trans_A, rot_A, trans_B, rot_B)
        target_BA = self._pack(z_B, d_rel, r_rel_6d)  # [B, joint_dim]

        # Forward direction: p(z_B, d_rel, r_rel | z_A)
        z_base_BA, log_det_BA = self.flow.forward(target_BA, c=z_A)

        # Symmetric direction: p(z_A, d_rel_inv, r_rel_inv | z_B)
        # Invert the relative transform for the symmetric case
        d_rel_inv, r_rel_6d_inv = self.compute_relative_transform(trans_B, rot_B, trans_A, rot_A)
        target_AB = self._pack(z_A, d_rel_inv, r_rel_6d_inv)
        z_base_AB, log_det_AB = self.flow.forward(target_AB, c=z_B)

        return {
            "z_A": z_A,
            "z_B": z_B,
            "d_rel": d_rel,
            "r_rel_6d": r_rel_6d,
            "z_base_BA": z_base_BA,
            "log_det_BA": log_det_BA,
            "z_base_AB": z_base_AB,
            "log_det_AB": log_det_AB,
        }

    @torch.no_grad()
    def sample_reaction(self, poseA, trans_A, rot_A, n_samples=1, temperature=1.0):
        """
        Sample diverse reactions given person A's pose and root transform.

        Returns:
          poseB_samples : [B, n_samples, 21, 3]  or  [B, 21, 3] if n_samples==1
          d_rel_samples : [B, n_samples, 3]  relative translation (in A's frame)
          r_rel_samples : [B, n_samples, 3, 3]  relative rotation matrix
          log_prob      : [B, n_samples]
        """
        z_A = self.encode_pose(poseA)  # [B, latentD]

        joint_samples, log_prob = self.flow.sample(c=z_A, n_samples=n_samples, temperature=temperature)

        B, N, _ = joint_samples.shape
        joint_flat = joint_samples.reshape(B * N, self.joint_dim)

        z_B_flat, d_rel_flat, r_rel_6d_flat = self._unpack(joint_flat)

        # Decode poses
        poseB_flat = self.vposer.decode(z_B_flat)["pose_body"]  # [B*N, 21, 3]
        R_rel_flat = rotation_6d_to_matrix(r_rel_6d_flat)  # [B*N, 3, 3]

        if n_samples == 1:
            return (
                poseB_flat.reshape(B, 21, 3),
                d_rel_flat.reshape(B, 3),
                R_rel_flat.reshape(B, 3, 3),
                log_prob,
            )
        return (
            poseB_flat.reshape(B, N, 21, 3),
            d_rel_flat.reshape(B, N, 3),
            R_rel_flat.reshape(B, N, 3, 3),
            log_prob,
        )

def reaction_prior_loss(out, lambda_sym=1.0, latentD=32):
    """
    NLL loss for joint flow p(z_B, d_rel, r_rel | z_A).
    """
    dim = out["z_base_BA"].shape[1]

    def nll(z_base, log_det):
        log_pz = -0.5 * torch.sum(z_base ** 2, dim=1) \
                 - 0.5 * dim * torch.log(torch.tensor(2 * 3.14159265359, device=z_base.device))
        return -(log_pz + log_det).mean()

    nll_BA = nll(out["z_base_BA"], out["log_det_BA"])
    nll_AB = nll(out["z_base_AB"], out["log_det_AB"])

    loss = nll_BA + lambda_sym * nll_AB

    logs = {
        "loss_AB": nll_BA.item(),
        "loss_BA": nll_AB.item(),
        "loss_total": loss.item(),
    }

    return loss, logs