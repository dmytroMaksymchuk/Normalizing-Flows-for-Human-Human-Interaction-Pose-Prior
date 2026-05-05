import numpy as np
import torch
from external.human_body_prior.body_model.body_model import BodyModel


def _get_verts(
    bm: BodyModel,
    pose: torch.Tensor,
    go,
    tr,
    betas: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run SMPL-X forward and return (V, 3) vertex tensor on CPU."""
    with torch.no_grad():
        out = bm(
            pose_body=torch.as_tensor(pose,  dtype=torch.float32).reshape(1, -1).to(device),
            root_orient=torch.as_tensor(go,  dtype=torch.float32).reshape(1, 3).to(device),
            trans=torch.as_tensor(tr,        dtype=torch.float32).reshape(1, 3).to(device),
            betas=torch.as_tensor(betas,     dtype=torch.float32).reshape(1, -1).to(device),
        )
    return out.v[0].cpu()   # (V, 3)


def _contact_mask(
    vA: torch.Tensor,   # (V, 3)
    vB: torch.Tensor,   # (V, 3)
    threshold: float,
) -> torch.Tensor:
    """
    Boolean mask over vA: True where vertex is within `threshold` metres of
    any vertex in vB.  Uses the same nearest-neighbour strategy as
    _detect_contact_pairs so behaviour is consistent with your training code.
    """
    D = torch.cdist(vA, vB)                  # (V_A, V_B)
    min_dist, _ = D.min(dim=1)               # (V_A,)
    return min_dist < threshold              # (V_A,) bool


def compute_pcc(
    bm: BodyModel,
    # ── Ground-truth pair ──────────────────────────────────────
    pose_A_gt,  go_A_gt,  tr_A_gt,  betas_A,
    pose_B_gt,  go_B_gt,  tr_B_gt,  betas_B,
    # ── Predicted pair (BEV / refined / …) ────────────────────
    pose_A_pred, go_A_pred, tr_A_pred,
    pose_B_pred, go_B_pred, tr_B_pred,
    device: torch.device,
    contact_threshold: float = 0.02,
) -> dict:
    """
    Percentage of Correct Contact points (PCC) with Precision, Recall and F1.

    Contact is defined per-body via nearest-neighbour distance < contact_threshold.
    All three metrics are computed symmetrically over both bodies and averaged.

    Returns
    -------
    dict with:
        pcc_recall    – recall:    of GT contacts, fraction recovered        ↑ better
        pcc_precision – precision: of predicted contacts, fraction correct   ↑ better
        pcc_f1        – F1:        harmonic mean of precision & recall       ↑ better
        pcc_recall_A / _B    – per-body recall
        pcc_precision_A / _B – per-body precision
        pcc_f1_A / _B        – per-body F1
        n_contact_gt_A / _B   – #GT contact vertices per body
        n_contact_pred_A / _B – #predicted contact vertices per body
        n_correct_A / _B      – #correctly predicted contact vertices
        has_gt_contact         – False when GT has no contacts (skip in aggregation)
    """
    device = "cpu"

    # ── 1. Vertices ───────────────────────────────────────────────────────────
    vA_gt   = _get_verts(bm, pose_A_gt,   go_A_gt,   tr_A_gt,   betas_A, device)
    vB_gt   = _get_verts(bm, pose_B_gt,   go_B_gt,   tr_B_gt,   betas_B, device)
    vA_pred = _get_verts(bm, pose_A_pred, go_A_pred, tr_A_pred, betas_A, device)
    vB_pred = _get_verts(bm, pose_B_pred, go_B_pred, tr_B_pred, betas_B, device)

    # ── 2. Contact masks ──────────────────────────────────────────────────────
    gt_mask_A   = _contact_mask(vA_gt,   vB_gt,   contact_threshold)
    gt_mask_B   = _contact_mask(vB_gt,   vA_gt,   contact_threshold)
    pred_mask_A = _contact_mask(vA_pred, vB_pred, contact_threshold)
    pred_mask_B = _contact_mask(vB_pred, vA_pred, contact_threshold)

    # ── 3. Counts ─────────────────────────────────────────────────────────────
    n_gt_A    = int(gt_mask_A.sum())
    n_gt_B    = int(gt_mask_B.sum())
    n_pred_A  = int(pred_mask_A.sum())
    n_pred_B  = int(pred_mask_B.sum())
    correct_A = int((gt_mask_A & pred_mask_A).sum())
    correct_B = int((gt_mask_B & pred_mask_B).sum())

    # ── 4. Per-body precision / recall / F1 ──────────────────────────────────
    def _prf(correct: int, n_gt: int, n_pred: int):
        recall    = correct / n_gt    if n_gt    > 0 else 0.0
        precision = correct / n_pred  if n_pred  > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        return precision, recall, f1

    prec_A, rec_A, f1_A = _prf(correct_A, n_gt_A, n_pred_A)
    prec_B, rec_B, f1_B = _prf(correct_B, n_gt_B, n_pred_B)

    # ── 5. Macro-average over both bodies ─────────────────────────────────────
    pcc_recall    = (rec_A  + rec_B)  / 2
    pcc_precision = (prec_A + prec_B) / 2
    pcc_f1        = (f1_A   + f1_B)   / 2

    return {
        # ── Aggregate (report these in the table) ──────────────────────────
        "pcc_recall":      pcc_recall,
        "pcc_precision":   pcc_precision,
        "pcc_f1":          pcc_f1,          # ← primary metric
        # ── Per-body breakdown ─────────────────────────────────────────────
        # "pcc_recall_A":    rec_A,
        # "pcc_recall_B":    rec_B,
        # "pcc_precision_A": prec_A,
        # "pcc_precision_B": prec_B,
        # "pcc_f1_A":        f1_A,
        # "pcc_f1_B":        f1_B,
        # ── Raw counts (diagnostic) ────────────────────────────────────────
        # "n_contact_gt_A":    n_gt_A,
        # "n_contact_gt_B":    n_gt_B,
        # "n_contact_pred_A":  n_pred_A,
        # "n_contact_pred_B":  n_pred_B,
        # "n_correct_A":       correct_A,
        # "n_correct_B":       correct_B,
        # "has_gt_contact":    (n_gt_A + n_gt_B) > 0,
    }
def get_joints(bm, pose, global_orient, transl, betas, device="cpu"):
    """Run BodyModel forward pass and return 3D joints (mm scale).

    Args:
        bm            : BodyModel (on CPU)
        pose          : (1, 21, 3) body pose, axis-angle
        global_orient : (1, 3)  axis-angle
        transl        : (1, 3)  translation  (same unit as SMPL-X, metres)
        betas         : (1, 16) shape params
        device        : torch device string

    Returns:
        np.ndarray of shape (1, J, 3) in MILLIMETRES
    """
    bm = bm.to(device)
    with torch.no_grad():
        body = bm(
            pose_body=pose.view(1, -1).to(device),          # (1, 63)
            root_orient=global_orient.view(1, 3).to(device),
            trans=transl.view(1, 3).to(device),
            betas=betas.to(device),
        )
    # body.Jtr: (1, J, 3) in metres — convert to mm
    joints_mm = body.Jtr.cpu().numpy() * 1000.0             # → mm
    return joints_mm                                         # (1, J, 3)


def compute_reconstruciton_metrics(
    bm,
    pair,           # dict with keys: poseA, poseB, goA, goB, trA, trB, betasA, betasB
    refinedA,       # (1, 21, 3) refined body_pose
    refinedB,       # (1, 21, 3)
    go_A_ref,       # (1, 3)  refined global_orient A
    go_B_ref,       # (1, 3)  refined global_orient B
    tr_A_ref,       # (1, 3)  refined transl A
    tr_B_ref,       # (1, 3)  refined transl B
    root_idx=0,     # pelvis joint index in SMPL-X joint set
):
    # ── Get joints for BEV ────────────────────────────────────────────────────
    joints_bev_a = get_joints(bm, pair["poseA"].unsqueeze(0),
                              pair["goA"], pair["trA"], pair["betasA"])
    joints_bev_b = get_joints(bm, pair["poseB"].unsqueeze(0),
                              pair["goB"], pair["trB"], pair["betasB"])

    # ── Get joints for refined ────────────────────────────────────────────────
    joints_ref_a = get_joints(bm, refinedA.cpu(),
                              go_A_ref, tr_A_ref, pair["betasA"])
    joints_ref_b = get_joints(bm, refinedB.cpu(),
                              go_B_ref, tr_B_ref, pair["betasB"])

    # ── Root-align each person for per-person metrics ─────────────────────────
    bev_a_r = root_align(joints_bev_a, root_idx)
    bev_b_r = root_align(joints_bev_b, root_idx)
    ref_a_r = root_align(joints_ref_a, root_idx)
    ref_b_r = root_align(joints_ref_b, root_idx)

    J = joints_bev_a.shape[1]
    mask = np.ones((1, J), dtype=bool)

    metrics = {
        "mpjpe_A":    keypoint_mpjpe(ref_a_r, bev_a_r, mask, alignment="none"),
        "pa_mpjpe_A": keypoint_mpjpe(ref_a_r, bev_a_r, mask, alignment="procrustes"),
        "mpjpe_B":    keypoint_mpjpe(ref_b_r, bev_b_r, mask, alignment="none"),
        "pa_mpjpe_B": keypoint_mpjpe(ref_b_r, bev_b_r, mask, alignment="procrustes"),
    }
    metrics["mpjpe_mean"]    = (metrics["mpjpe_A"]    + metrics["mpjpe_B"])    / 2
    metrics["pa_mpjpe_mean"] = (metrics["pa_mpjpe_A"] + metrics["pa_mpjpe_B"]) / 2

    metrics["joint_pa_mpjpe"] = joint_pa_mpjpe_two_person(
        joints_ref_a, joints_bev_a,
        joints_ref_b, joints_bev_b,
    )
    return metrics


def compute_similarity_transform(S1, S2):
    """Procrustes similarity transform (sR, t): aligns S1 to S2.

    Args:
        S1 (np.ndarray): predicted joints, shape (K, 3) or (3, K)
        S2 (np.ndarray): target joints,    shape (K, 3) or (3, K)
    Returns:
        S1_hat (np.ndarray): S1 aligned to S2, same shape as input S1
    """
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1, S2 = S1.T, S2.T
        transposed = True

    mu1 = S1.mean(axis=1, keepdims=True)
    mu2 = S2.mean(axis=1, keepdims=True)
    SS1 = S1 - mu1
    SS2 = S2 - mu2

    var1 = np.sum(SS1 ** 2)

    K = SS2 @ SS1.T

    U, sig, Vh = np.linalg.svd(K)
    Z = np.eye(U.shape[0])
    Z[-1, -1] *= np.sign(np.linalg.det(U @ Vh))
    R = U @ Z @ Vh

    scale = np.sum(sig * np.diag(Z)) / var1
    t = mu2 - scale * (R @ mu1)
    S1_hat = scale * (R @ S1) + t

    if transposed:
        S1_hat = S1_hat.T
    return S1_hat


# identical to mmpose
def keypoint_mpjpe(pred, gt, mask, alignment='none'):
    """Mean per-joint position error (MPJPE / PA-MPJPE).

    Args:
        pred      (np.ndarray): predicted keypoints, shape (N, K, 3)
        gt        (np.ndarray): ground-truth keypoints, shape (N, K, 3)
        mask      (np.ndarray): valid joints boolean mask, shape (N, K).
                                False = occluded/invalid, excluded from mean.
        alignment (str): 'none' → raw MPJPE
                         'procrustes' → PA-MPJPE (per-sample Procrustes)
                         'scale'      → scale-only alignment

    Returns:
        float: mean error in the same unit as input (mm if inputs are in mm)

    Note: keypoint_mpjpe returns a SINGLE float regardless of alignment.
          Call it twice to get both MPJPE and PA-MPJPE.
    """
    assert mask.any(), "mask must have at least one True entry"

    if alignment == 'procrustes':
        pred = np.stack([
            compute_similarity_transform(pred_i, gt_i)
            for pred_i, gt_i in zip(pred, gt)
        ])
    elif alignment == 'scale':
        pred_dot_pred = np.einsum('nkc,nkc->n', pred, pred)
        pred_dot_gt   = np.einsum('nkc,nkc->n', pred, gt)
        pred = pred * (pred_dot_gt / pred_dot_pred)[:, None, None]
    elif alignment != 'none':
        raise ValueError(f"Unknown alignment: {alignment!r}")

    return np.linalg.norm(pred - gt, ord=2, axis=-1)[mask].mean()

def root_align(joints, root_idx=0):
    """
    Subtract root joint (pelvis) per sample.
    """
    return joints - joints[:, root_idx:root_idx + 1, :]


def joint_pa_mpjpe_two_person(pred_a, gt_a, pred_b, gt_b):
    """BUDDI-style joint two-person PA-MPJPE.

    Concatenates both people's joints and runs a SINGLE Procrustes per frame.
    This penalises errors in relative placement between the two people.
    Do NOT root-align before calling — world/camera-space coords are needed.

    Args:
        pred_a, gt_a: (N, K, 3) — person A predicted / ground-truth
        pred_b, gt_b: (N, K, 3) — person B predicted / ground-truth
    Returns:
        float: joint PA-MPJPE in mm
    """
    pred_joint = np.concatenate([pred_a, pred_b], axis=1)   # (N, 2K, 3)
    gt_joint   = np.concatenate([gt_a,   gt_b],   axis=1)
    mask_joint = np.ones(pred_joint.shape[:2], dtype=bool)
    return keypoint_mpjpe(pred_joint, gt_joint, mask_joint, alignment='procrustes')

def eval_two_person(pred_a, gt_a, pred_b, gt_b, mask=None, root_idx=0):
    """Compute all metrics for a two-person prediction batch.

    Args:
        pred_a, gt_a, pred_b, gt_b: (N, K, 3) in world/camera coords (mm)
        mask: (N, K) bool, True = valid joint. If None, all joints are used.
        root_idx: pelvis joint index (0 for SMPL/SMPL-X)
    Returns:
        dict with keys: mpjpe_a, pa_mpjpe_a, mpjpe_b, pa_mpjpe_b,
                        mpjpe_mean, pa_mpjpe_mean, joint_pa_mpjpe
    """
    N, K = pred_a.shape[:2]
    if mask is None:
        mask = np.ones((N, K), dtype=bool)

    pa, ga = root_align(pred_a, root_idx), root_align(gt_a, root_idx)
    pb, gb = root_align(pred_b, root_idx), root_align(gt_b, root_idx)

    results = {
        'mpjpe_a':       keypoint_mpjpe(pa, ga, mask, alignment='none'),
        'pa_mpjpe_a':    keypoint_mpjpe(pa, ga, mask, alignment='procrustes'),
        'mpjpe_b':       keypoint_mpjpe(pb, gb, mask, alignment='none'),
        'pa_mpjpe_b':    keypoint_mpjpe(pb, gb, mask, alignment='procrustes'),
    }
    results['mpjpe_mean']    = (results['mpjpe_a']    + results['mpjpe_b'])    / 2
    results['pa_mpjpe_mean'] = (results['pa_mpjpe_a'] + results['pa_mpjpe_b']) / 2
    results['joint_pa_mpjpe'] = joint_pa_mpjpe_two_person(pred_a, gt_a, pred_b, gt_b)
    return results

def resolve_ab_assignment(
    bm,
    pose_A_pred, go_A_pred, tr_A_pred, betas_A,
    pose_B_pred, go_B_pred, tr_B_pred, betas_B,
    pose_A_gt,   go_A_gt,   tr_A_gt,
    pose_B_gt,   go_B_gt,   tr_B_gt,
    num_joints: int = 22,
) -> bool:
    mask = np.ones((1, num_joints), dtype=bool)

    # Always CPU — avoids corrupting comparator.bm_smplx
    jA_pred = root_align(get_joints(bm, pose_A_pred, go_A_pred, tr_A_pred, betas_A, device='cpu')[:, :num_joints])
    jB_pred = root_align(get_joints(bm, pose_B_pred, go_B_pred, tr_B_pred, betas_B, device='cpu')[:, :num_joints])
    jA_gt   = root_align(get_joints(bm, pose_A_gt,   go_A_gt,   tr_A_gt,   betas_A, device='cpu')[:, :num_joints])
    jB_gt   = root_align(get_joints(bm, pose_B_gt,   go_B_gt,   tr_B_gt,   betas_B, device='cpu')[:, :num_joints])

    err_straight = (keypoint_mpjpe(jA_pred, jA_gt, mask, alignment="none") +
                    keypoint_mpjpe(jB_pred, jB_gt, mask, alignment="none"))
    err_swapped  = (keypoint_mpjpe(jA_pred, jB_gt, mask, alignment="none") +
                    keypoint_mpjpe(jB_pred, jA_gt, mask, alignment="none"))
    if err_swapped < err_straight:
        print(f"Swapping A/B reduces error: {err_straight:.1f} → {err_swapped:.1f} mm")
    return bool(err_swapped < err_straight)


