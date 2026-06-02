import torch

def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle [B, 3] -> rotation matrix [B, 3, 3] via Rodrigues."""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = aa / angle
    ca, sa = angle.cos(), angle.sin()

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)

    K = torch.stack(
        [
            zeros, -z, y,
            z, zeros, -x,
            -y, x, zeros,
        ],
        dim=-1,
    ).reshape(-1, 3, 3)

    I = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0)
    R = I + sa.unsqueeze(-1) * K + (1 - ca).unsqueeze(-1) * (K @ K)
    return R

def rotation_matrix_to_6d(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix [B, 3, 3] -> 6D representation [B, 6]."""
    return R[..., :2].permute(0, 2, 1).reshape(-1, 6)

def compute_relative_transform(
    trans_A: torch.Tensor,  # [B, 3]
    rot_A: torch.Tensor,  # [B, 3] axis-angle OR [B, 3, 3]
    trans_B: torch.Tensor,  # [B, 3]
    rot_B: torch.Tensor,  # [B, 3] axis-angle OR [B, 3, 3]
):
    """
    Accepts either axis-angle [B, 3] or rotation matrix [B, 3, 3].
    Converts to rotation matrix internally if needed.
    """
    if rot_A.dim() == 2:
        rot_A = axis_angle_to_matrix(rot_A)
    if rot_B.dim() == 2:
        rot_B = axis_angle_to_matrix(rot_B)

    d_rel = torch.bmm(
        rot_A.transpose(1, 2),
        (trans_B - trans_A).unsqueeze(-1),
    ).squeeze(-1)

    R_rel = torch.bmm(rot_A.transpose(1, 2), rot_B)
    r_rel_6d = rotation_matrix_to_6d(R_rel)

    return d_rel, r_rel_6d