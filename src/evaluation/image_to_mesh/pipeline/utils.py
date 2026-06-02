import math
import json
from pathlib import Path

import cv2
import numpy as np
import torch


# (openpose BODY_25 idx, projected SMPL-X idx)
DEFAULT_BODY25_TO_SMPLX22 = (
    (0, 15),   # nose                 
    (1, 12),   # neck                 --> slightly different placement
    (2, 17),   # right shoulder
    (3, 19),   # right elbow
    (4, 21),   # right wrist
    (5, 16),   # left shoulder
    (6, 18),   # left elbow
    (7, 20),   # left wrist
    # (8, 0),    # mid-hip / pelvis     --> different placement
    (9, 2),    # right hip
    (10, 5),   # right knee
    (11, 8),   # right ankle
    (12, 1),   # left hip
    (13, 4),   # left knee
    (14, 7),   # left ankle
    (19, 10),  # left front foot
    (22, 11),  # right front foot    
)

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
    # Keep projection consistent with lib.mesh_render.perspective_projection_bev.
    f = max(H, W) / (2.0 * math.tan(math.radians(fov_deg / 2.0)))
    cx, cy = W / 2.0, H / 2.0

    x = joints_bev[..., 0]
    y = joints_bev[..., 1]
    z = joints_bev[..., 2].clamp(min=1e-4)

    u = f * x / z + cx
    v = f * y / z + cy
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


def load_openpose_people_from_json(json_path: str) -> list[dict[str, torch.Tensor]]:
    """Load all people from one OpenPose JSON as [{xy:(25,2), conf:(25,)}]."""
    p = Path(json_path)
    if not p.is_file():
        return []

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    people = data.get("people", [])
    out: list[dict[str, torch.Tensor]] = []
    for person in people:
        flat = person.get("pose_keypoints_2d", [])
        if not flat:
            continue

        arr = torch.tensor(flat, dtype=torch.float32)
        if arr.numel() % 3 != 0:
            continue
        kpts = arr.reshape(-1, 3)
        if kpts.shape[0] < 25:
            continue

        out.append({
            "xy": kpts[:25, :2],
            "conf": kpts[:25, 2],
        })

    return out


def match_openpose_people_to_ab(
        joints2d_a: torch.Tensor,
        joints2d_b: torch.Tensor,
        people: list[dict[str, torch.Tensor]],
        joint_pairs: tuple[tuple[int, int], ...] = DEFAULT_BODY25_TO_SMPLX22,
        conf_threshold: float = 0.2,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
    """Assign OpenPose detections to A/B by minimum joint-distance cost."""
    if not people:
        return None, None

    smpl_idx = torch.tensor([s for _, s in joint_pairs], dtype=torch.long)
    op_idx = torch.tensor([o for o, _ in joint_pairs], dtype=torch.long)

    a_sub = joints2d_a[smpl_idx]
    b_sub = joints2d_b[smpl_idx]

    def _cost(ref_xy: torch.Tensor, person: dict[str, torch.Tensor]) -> torch.Tensor:
        p_xy = person["xy"][op_idx]
        p_cf = person["conf"][op_idx]
        valid = p_cf >= conf_threshold
        if not torch.any(valid):
            return torch.tensor(float("inf"), dtype=torch.float32)
        d = ref_xy[valid] - p_xy[valid]
        return torch.sqrt((d ** 2).sum(dim=-1)).mean()

    costs_a = [float(_cost(a_sub, p).item()) for p in people]
    costs_b = [float(_cost(b_sub, p).item()) for p in people]

    if len(people) == 1:
        c_a, c_b = costs_a[0], costs_b[0]
        if c_a <= c_b:
            return people[0], None
        return None, people[0]

    best_pair = (None, None)
    best_score = float("inf")

    for i in range(len(people)):
        for j in range(len(people)):
            if i == j:
                continue
            score = costs_a[i] + costs_b[j]
            if score < best_score:
                best_score = score
                best_pair = (people[i], people[j])

    return best_pair


def openpose_joint_loss(
        pred_joints2d: torch.Tensor,
        target_person: dict[str, torch.Tensor] | None,
        joint_pairs: tuple[tuple[int, int], ...] = DEFAULT_BODY25_TO_SMPLX22,
        conf_threshold: float = 0.2,
        use_confidence_weights: bool = True,
) -> torch.Tensor | None:
    """MSE on mapped joints with confidence mask/weights."""
    if target_person is None:
        return None

    dev = pred_joints2d.device
    smpl_idx = torch.tensor([s for _, s in joint_pairs], dtype=torch.long, device=dev)
    op_idx = torch.tensor([o for o, _ in joint_pairs], dtype=torch.long, device=dev)

    pred = pred_joints2d[smpl_idx]
    tgt = target_person["xy"].to(dev)[op_idx]
    conf = target_person["conf"].to(dev)[op_idx]

    valid = conf >= conf_threshold
    if not torch.any(valid):
        return None

    sq_err = ((pred[valid] - tgt[valid]) ** 2).sum(dim=-1)
    if use_confidence_weights:
        w = conf[valid]
        return (sq_err * w).sum() / (w.sum() + 1e-8)
    return sq_err.mean()


def save_bev_openpose_overlay(
        image_path: str,
        out_path: str,
        bev_a_xy: torch.Tensor | np.ndarray,
        bev_b_xy: torch.Tensor | np.ndarray,
        openpose_a: dict[str, torch.Tensor] | None,
        openpose_b: dict[str, torch.Tensor] | None,
        joint_pairs: tuple[tuple[int, int], ...] = DEFAULT_BODY25_TO_SMPLX22,
        conf_threshold: float = 0.2,
) -> bool:
    """Save one debug image overlaying BEV-projected and OpenPose matched joints."""
    img = cv2.imread(image_path)
    if img is None:
        return False

    h, w = img.shape[:2]
    overlay = img.copy()

    smpl_idx = [s for _, s in joint_pairs]
    op_idx = [o for o, _ in joint_pairs]

    def _draw_points(points_xy: torch.Tensor | np.ndarray, color: tuple[int, int, int], radius: int = 4):
        if isinstance(points_xy, torch.Tensor):
            arr = points_xy.detach().cpu().numpy()
        else:
            arr = np.asarray(points_xy)
        for x, y in arr:
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= xi < w and 0 <= yi < h:
                cv2.circle(overlay, (xi, yi), radius, color, -1)
    # BEV projected points (mapped subset) in blue/cyan.
    _draw_points(bev_a_xy[smpl_idx], color=(255, 0, 0), radius=4)   # BGR: blue
    _draw_points(bev_b_xy[smpl_idx], color=(255, 255, 0), radius=4) # BGR: cyan

    # OpenPose matched points in red/orange.
    if openpose_a is not None:
        conf_a = openpose_a["conf"][op_idx].detach().cpu().numpy()
        pts_a = openpose_a["xy"][op_idx].detach().cpu().numpy()
        for (x, y), c in zip(pts_a, conf_a):
            if float(c) < conf_threshold:
                continue
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= xi < w and 0 <= yi < h:
                cv2.circle(overlay, (xi, yi), 3, (0, 0, 255), -1)  # red

    if openpose_b is not None:
        conf_b = openpose_b["conf"][op_idx].detach().cpu().numpy()
        pts_b = openpose_b["xy"][op_idx].detach().cpu().numpy()
        for (x, y), c in zip(pts_b, conf_b):
            if float(c) < conf_threshold:
                continue
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= xi < w and 0 <= yi < h:
                cv2.circle(overlay, (xi, yi), 3, (0, 165, 255), -1)  # orange

    # Legend.
    cv2.putText(overlay, "BEV A", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(overlay, "BEV B", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(overlay, "OpenPose A", (120, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(overlay, "OpenPose B", (120, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(out_path, overlay)
    return bool(ok)