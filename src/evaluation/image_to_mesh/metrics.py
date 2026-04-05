from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class JointBatch:
    """Canonical evaluation container.

    All joints are expected in shape (N, K, 3), in millimetres, in a single
    declared coordinate space.
    """

    joints: Array
    space: str
    unit: str = "mm"

    def __post_init__(self):
        if self.joints.ndim != 3 or self.joints.shape[-1] != 3:
            raise ValueError(f"Expected joints with shape (N, K, 3), got {self.joints.shape}")
        if self.unit != "mm":
            raise ValueError(f"Evaluation expects millimetres, got {self.unit!r}")


@dataclass(frozen=True)
class TwoPersonEvalResult:
    mpjpe_a: float
    pa_mpjpe_a: float
    mpjpe_b: float
    pa_mpjpe_b: float
    mpjpe_mean: float
    pa_mpjpe_mean: float
    joint_pa_mpjpe: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mpjpe_a": self.mpjpe_a,
            "pa_mpjpe_a": self.pa_mpjpe_a,
            "mpjpe_b": self.mpjpe_b,
            "pa_mpjpe_b": self.pa_mpjpe_b,
            "mpjpe_mean": self.mpjpe_mean,
            "pa_mpjpe_mean": self.pa_mpjpe_mean,
            "joint_pa_mpjpe": self.joint_pa_mpjpe,
        }


def validate_mask(mask: Array, n: int, k: int) -> Array:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (n, k):
        raise ValueError(f"Expected mask shape {(n, k)}, got {mask.shape}")
    if not mask.any():
        raise ValueError("mask must have at least one True entry")
    return mask


def root_align(joints: Array, root_idx: int = 0) -> Array:
    joints = np.asarray(joints)
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"Expected (N, K, 3), got {joints.shape}")
    if not 0 <= root_idx < joints.shape[1]:
        raise IndexError(f"root_idx {root_idx} out of bounds for K={joints.shape[1]}")
    return joints - joints[:, root_idx:root_idx + 1, :]


def compute_similarity_transform(s1: Array, s2: Array) -> Array:
    s1 = np.asarray(s1, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    if s1.shape != s2.shape:
        raise ValueError(f"Shape mismatch: {s1.shape} vs {s2.shape}")

    transposed = False
    if s1.shape[0] not in (2, 3):
        s1, s2 = s1.T, s2.T
        transposed = True

    mu1 = s1.mean(axis=1, keepdims=True)
    mu2 = s2.mean(axis=1, keepdims=True)
    ss1 = s1 - mu1
    ss2 = s2 - mu2

    var1 = np.sum(ss1 ** 2)
    if var1 == 0:
        raise ValueError("Degenerate input: zero variance in source points")

    k = ss2 @ ss1.T
    u, sig, vh = np.linalg.svd(k)
    z = np.eye(u.shape[0])
    z[-1, -1] *= np.sign(np.linalg.det(u @ vh))
    r = u @ z @ vh
    scale = np.sum(sig * np.diag(z)) / var1
    t = mu2 - scale * (r @ mu1)
    s1_hat = scale * (r @ s1) + t

    return s1_hat.T if transposed else s1_hat


def keypoint_mpjpe(pred: Array, gt: Array, mask: Array, alignment: str = "none") -> float:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(f"Expected matching (N, K, 3) arrays, got {pred.shape} and {gt.shape}")

    n, k = pred.shape[:2]
    mask = validate_mask(mask, n, k)

    if alignment == "procrustes":
        pred = np.stack([compute_similarity_transform(p, g) for p, g in zip(pred, gt)], axis=0)
    elif alignment == "scale":
        pred_dot_pred = np.einsum("nkc,nkc->n", pred, pred)
        pred_dot_gt = np.einsum("nkc,nkc->n", pred, gt)
        pred = pred * (pred_dot_gt / pred_dot_pred)[:, None, None]
    elif alignment != "none":
        raise ValueError(f"Unknown alignment: {alignment!r}")

    return float(np.linalg.norm(pred - gt, ord=2, axis=-1)[mask].mean())


def joint_pa_mpjpe_two_person(pred_a: Array, gt_a: Array, pred_b: Array, gt_b: Array) -> float:
    pred_joint = np.concatenate([pred_a, pred_b], axis=1)
    gt_joint = np.concatenate([gt_a, gt_b], axis=1)
    mask_joint = np.ones(pred_joint.shape[:2], dtype=bool)
    return keypoint_mpjpe(pred_joint, gt_joint, mask_joint, alignment="procrustes")


def eval_two_person(
    pred_a: Array,
    gt_a: Array,
    pred_b: Array,
    gt_b: Array,
    mask: Optional[Array] = None,
    root_idx: int = 0,
) -> TwoPersonEvalResult:
    pred_a = np.asarray(pred_a)
    gt_a = np.asarray(gt_a)
    pred_b = np.asarray(pred_b)
    gt_b = np.asarray(gt_b)

    if pred_a.shape != gt_a.shape or pred_b.shape != gt_b.shape:
        raise ValueError("Prediction and ground-truth shapes must match per person")
    if pred_a.shape != pred_b.shape:
        raise ValueError("Person A and B must use the same batch/joint layout")

    n, k = pred_a.shape[:2]
    if mask is None:
        mask = np.ones((n, k), dtype=bool)
    else:
        mask = validate_mask(mask, n, k)

    pa, ga = root_align(pred_a, root_idx), root_align(gt_a, root_idx)
    pb, gb = root_align(pred_b, root_idx), root_align(gt_b, root_idx)

    mpjpe_a = keypoint_mpjpe(pa, ga, mask, alignment="none")
    pa_mpjpe_a = keypoint_mpjpe(pa, ga, mask, alignment="procrustes")
    mpjpe_b = keypoint_mpjpe(pb, gb, mask, alignment="none")
    pa_mpjpe_b = keypoint_mpjpe(pb, gb, mask, alignment="procrustes")
    mpjpe_mean = (mpjpe_a + mpjpe_b) / 2.0
    pa_mpjpe_mean = (pa_mpjpe_a + pa_mpjpe_b) / 2.0
    joint_pa = joint_pa_mpjpe_two_person(pred_a, gt_a, pred_b, gt_b)

    return TwoPersonEvalResult(
        mpjpe_a=mpjpe_a,
        pa_mpjpe_a=pa_mpjpe_a,
        mpjpe_b=mpjpe_b,
        pa_mpjpe_b=pa_mpjpe_b,
        mpjpe_mean=mpjpe_mean,
        pa_mpjpe_mean=pa_mpjpe_mean,
        joint_pa_mpjpe=joint_pa,
    )