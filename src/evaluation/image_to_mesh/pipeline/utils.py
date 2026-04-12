import math

import numpy as np
import torch

_RX180_CACHE: dict = {}
def _rx180(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _RX180_CACHE:
        _RX180_CACHE[key] = torch.tensor(
            [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            dtype=torch.float32, device=device)
    return _RX180_CACHE[key]


def _perspective_project_torch(
    joints_bev: torch.Tensor,
    H: int,
    W: int,
    fov_deg: float = 60.0,
) -> torch.Tensor:
    fx = (W / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    cx, cy = W / 2.0, H / 2.0

    x = joints_bev[..., 0]
    y = joints_bev[..., 1]
    z = joints_bev[..., 2].clamp(min=1e-4)

    u = fx * x / z + cx
    v = fx * y / z + cy
    return torch.stack([u, v], dim=-1)


def _smplx_joints_2d_batch(bm, pose_body, root_orient, transl, betas,
                            H, W, num_joints=22, fov_deg=60.0):
    dev = pose_body.device
    B = pose_body.shape[0]

    out = bm(
        pose_body=pose_body.reshape(B, -1).to(dev),
        root_orient=root_orient.reshape(B, 3).to(dev),
        trans=transl.reshape(B, 3).to(dev),
        betas=betas.reshape(B, -1).to(dev),
    )
    joints_world = out.Jtr[:, :num_joints, :]
    R = _rx180(dev)
    joints_bev = (R @ joints_world.permute(0, 2, 1)).permute(0, 2, 1)
    return _perspective_project_torch(joints_bev, H, W, fov_deg)


def _collate_frames(frames: list[dict], device) -> dict:
    keys = frames[0].keys()
    out = {}
    for k in keys:
        tensors = [f[k] for f in frames]
        if isinstance(tensors[0], torch.Tensor):
            out[k] = torch.cat([t.unsqueeze(0) if t.dim() == 0 else t for t in tensors], dim=0).to(device)
        else:
            out[k] = tensors
    return out

def _to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)