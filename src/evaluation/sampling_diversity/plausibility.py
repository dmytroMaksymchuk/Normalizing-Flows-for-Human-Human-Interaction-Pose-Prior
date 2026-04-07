import os
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from evaluation.utils import (
    build_windowed_test_split,
    sample_frames_flat,
    load_vposer,
    load_my_model,
    load_dualhuman_model,
    unpack_sample,
    to_batch_tensors,
    write_csv,
)
from evaluation.sampling_diversity.sample import (
    sample_with_cinn,
    sample_with_dualhuman_latent_gaussian,
)
from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix, ReactionPrior
from kid import build_interaction_vector, pose_kid


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    hi4d_root:           str = r"D:/Hi4D"
    vposer_dir:          str = r"../../../external/vposer/V02_05"

    cinn_ckpt_path:      str = (
        r"../../train/output/trained_models/cinn_proxemics/act-norm_perm_merge_ELU_64_6_window-30_cinn_proxemics/"
        r"best-epoch=042-val/loss_total=10.6908-v1.ckpt"
    )
    dualhuman_ckpt_path: str = (
        r"../../train/output/trained_models/dualhuman/act-norm_perm_merge_ELU_64_6_window-30_dualhuman/"
        r"best-epoch=099-val/loss_total=86.4180.ckpt"
    )

    # Must match Hi4DDataModule exactly
    test_ratio:  float = 0.1
    val_ratio:   float = 0.1
    split_seed:  int   = 13
    window_size: int   = 30

    eval_seed:          int = 1234
    n_pairs:            int = 50
    n_samples_per_pair: int = 20
    n_repetitions:      int = 30

    output_dir: str = r"../../output/goal1_eval_dualhuman_vs_cinn"

    include_patterns: Tuple[str, ...] = ("smplx*.npz",)
    exclude_patterns: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Interaction vector helpers
# ---------------------------------------------------------------------------

def _relative_transform(sample: Dict):
    """Compute (d_rel, r_rel_6d) from a batch-tensor sample dict."""
    return ReactionPrior.compute_relative_transform(
        trans_A=sample["trA"].reshape(1, 3).cpu(),
        rot_A=axis_angle_to_matrix(sample["goA"].reshape(1, 3).cpu()),
        trans_B=sample["trB"].reshape(1, 3).cpu(),
        rot_B=axis_angle_to_matrix(sample["goB"].reshape(1, 3).cpu()),
    )


def _interaction_vec(poseA: torch.Tensor, poseB: torch.Tensor,
                     d_rel: torch.Tensor, r_rel_6d: torch.Tensor) -> np.ndarray:
    return build_interaction_vector(
        poseA.reshape(21, 3).cpu(),
        poseB.reshape(21, 3).cpu(),
        d_rel.cpu(),
        r_rel_6d.cpu(),
    ).numpy()


# ---------------------------------------------------------------------------
# Real interaction matrix
# ---------------------------------------------------------------------------

def build_real_interactions_matrix(
    test_ds,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Iterate over every frame in the windowed test split and build X_real.
    Returns (X_real_norm, mean, std) — all shape (N, 135) / (1, 135).
    """
    vecs = []
    for window in test_ds.datasets:
        for frame_idx in range(len(window)):
            sample = to_batch_tensors(unpack_sample(window[frame_idx]), device)
            d_rel, r_rel_6d = _relative_transform(sample)
            vecs.append(_interaction_vec(sample["poseA"], sample["poseB"], d_rel, r_rel_6d))

    X_real = np.stack(vecs, axis=0)
    mean   = X_real.mean(axis=0, keepdims=True)
    std    = X_real.std(axis=0,  keepdims=True) + 1e-8
    return (X_real - mean) / std, mean, std


# ---------------------------------------------------------------------------
# Fake interaction matrix (one repetition)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_fake_interactions_once(
    test_ds,
    cinn_model,
    dualhuman_model,
    device: str,
    n_pairs: int,
    seed: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample `n_pairs` frames from the flat pool, generate one reaction per model,
    and return normalized (X_cinn_norm, X_dual_norm).
    """
    samples = sample_frames_flat(test_ds, n_pairs, seed, device)

    cinn_vecs, dual_vecs = [], []
    for sample in samples:
        d_rel, r_rel_6d = _relative_transform(sample)

        cinn_out = sample_with_cinn(cinn_model, sample, n_samples=1, device=device)
        dual_out = sample_with_dualhuman_latent_gaussian(dualhuman_model, sample, n_samples=1, device=device)

        cinn_vecs.append(_interaction_vec(sample["poseA"], cinn_out["pose_samples"], d_rel, r_rel_6d))
        dual_vecs.append(_interaction_vec(sample["poseA"], dual_out["pose_samples"][0], d_rel, r_rel_6d))

    X_cinn = (np.stack(cinn_vecs) - mean) / std
    X_dual = (np.stack(dual_vecs) - mean) / std
    return X_cinn, X_dual


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate_pose_kid(cfg: EvalConfig) -> Dict:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    # 1. Windowed test split
    test_ds = build_windowed_test_split(
        hi4d_root=cfg.hi4d_root,
        test_ratio=cfg.test_ratio,
        val_ratio=cfg.val_ratio,
        split_seed=cfg.split_seed,
        window_size=cfg.window_size,
        include_patterns=cfg.include_patterns,
        exclude_patterns=cfg.exclude_patterns,
    )

    # 2. Models
    vposer_cinn     = load_vposer(cfg.vposer_dir, device)
    vposer_dual     = load_vposer(cfg.vposer_dir, device)
    cinn_model      = load_my_model(cfg.cinn_ckpt_path, vposer_cinn, device)
    dualhuman_model = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dual, device)

    # 3. Real interaction matrix + normalization stats
    print("Building real interaction matrix...")
    X_real_norm, mean_real, std_real = build_real_interactions_matrix(test_ds, device)
    print(f"  X_real: {X_real_norm.shape}")

    # 4. Repeated KID estimation
    cinn_kids, dual_kids = [], []
    rng = np.random.default_rng(cfg.eval_seed)

    for r in range(cfg.n_repetitions):
        X_cinn_norm, X_dual_norm = build_fake_interactions_once(
            test_ds=test_ds,
            cinn_model=cinn_model,
            dualhuman_model=dualhuman_model,
            device=device,
            n_pairs=cfg.n_pairs,
            seed=cfg.eval_seed + r,
            mean=mean_real,
            std=std_real,
        )

        # Subsample real to match fake set size for a fair KID comparison
        n_fake = X_cinn_norm.shape[0]
        idx_real = rng.choice(X_real_norm.shape[0], size=n_fake, replace=False)
        X_real_sub = X_real_norm[idx_real]

        cinn_kid, _ = pose_kid(X_real_sub, X_cinn_norm)
        dual_kid, _ = pose_kid(X_real_sub, X_dual_norm)

        cinn_kids.append(cinn_kid)
        dual_kids.append(dual_kid)
        print(f"[rep {r+1:02d}/{cfg.n_repetitions}] KID_cinn={cinn_kid:.5f}  KID_dual={dual_kid:.5f}")

    cinn_kids = np.array(cinn_kids)
    dual_kids = np.array(dual_kids)

    # 5. Save
    results = {
        "cinn_kid_mean": float(cinn_kids.mean()),
        "cinn_kid_std":  float(cinn_kids.std()),
        "dual_kid_mean": float(dual_kids.mean()),
        "dual_kid_std":  float(dual_kids.std()),
        "n_repetitions": cfg.n_repetitions,
        "n_pairs":       cfg.n_pairs,
    }

    summary_path = os.path.join(cfg.output_dir, "pose_kid_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    write_csv(
        os.path.join(cfg.output_dir, "pose_kid_per_rep.csv"),
        ["rep", "cinn_kid", "dual_kid"],
        [{"rep": i, "cinn_kid": c, "dual_kid": d}
         for i, (c, d) in enumerate(zip(cinn_kids.tolist(), dual_kids.tolist()))],
    )

    print(f"\n=== Pose-KID summary ===")
    print(f"cINN  KID: {results['cinn_kid_mean']:.6f} ± {results['cinn_kid_std']:.6f}")
    print(f"DualH KID: {results['dual_kid_mean']:.6f} ± {results['dual_kid_std']:.6f}")
    print(f"Saved to:  {cfg.output_dir}")

    return results


def main():
    cfg = EvalConfig()
    evaluate_pose_kid(cfg)


if __name__ == "__main__":
    main()