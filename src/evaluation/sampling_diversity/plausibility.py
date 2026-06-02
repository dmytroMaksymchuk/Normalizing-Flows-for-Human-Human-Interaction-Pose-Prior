import os
import json
import random
from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)



from src.evaluation.utils import (
    build_windowed_test_split,
    sample_window_indices,
    sample_frames_from_windows_in_range,
    load_vposer,
    load_my_model,
    load_dualhuman_model,
    unpack_sample,
    to_batch_tensors,
    write_csv,
)
from src.data_loader.InterX_Dataloader import build_interx_splits
from src.evaluation.sampling_diversity.sample import (
    sample_with_cinn,
    sample_with_dualhuman_latent_gaussian,
)
from src.evaluation.sampling_diversity.kid import pose_kid
 

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    eval_seed:          int = 1234
    n_pairs:            int = 50
    n_repetitions:      int = 20
    interx_real_n_samples: int = 10000

    output_dir: str = r"../../output/goal1_eval_dualhuman_vs_cinn"


# ---------------------------------------------------------------------------
# Pose latent helpers
# ---------------------------------------------------------------------------

def _encode_pose_latent(vposer, pose: torch.Tensor, device: str) -> torch.Tensor:
    """Encode a pose tensor [B, 21, 3] or [21, 3] to a VPoser mean latent [B, D]."""
    pose_batch = pose.reshape(-1, 21, 3).to(device)
    return vposer.encode(pose_batch).mean


def _latent_pair_vector(vposer, poseA: torch.Tensor, poseB: torch.Tensor, device: str) -> np.ndarray:
    zA = _encode_pose_latent(vposer, poseA, device).detach().cpu().reshape(-1)
    zB = _encode_pose_latent(vposer, poseB, device).detach().cpu().reshape(-1)
    return torch.cat([zA, zB], dim=0).numpy()


# ---------------------------------------------------------------------------
# Real interaction matrix
# ---------------------------------------------------------------------------

def _sample_frames_flat_weighted(
    test_ds,
    n_total: int,
    seed: int,
    device: str,
) -> List[Dict]:
    """
    Sample frames uniformly over all frames in a ConcatDataset-like object.
    This avoids over-sampling short sequences.
    """
    rng = random.Random(seed)
    datasets = test_ds.datasets
    lengths = [len(ds) for ds in datasets]
    total_frames = sum(lengths)

    if total_frames == 0:
        return []

    cumulative = []
    running = 0
    for length in lengths:
        running += length
        cumulative.append(running)

    samples = []
    for _ in range(n_total):
        global_idx = rng.randrange(total_frames)
        ds_idx = bisect_right(cumulative, global_idx)
        prev = 0 if ds_idx == 0 else cumulative[ds_idx - 1]
        local_idx = global_idx - prev
        samples.append(to_batch_tensors(unpack_sample(datasets[ds_idx][local_idx]), device))
    return samples


def _build_latent_matrix_from_samples(samples: List[Dict], vposer, device: str) -> np.ndarray:
    vecs = []
    for sample in samples:
        vecs.append(_latent_pair_vector(vposer, sample["poseA"], sample["poseB"], device))
    return np.stack(vecs, axis=0)

def build_real_interactions_matrix(
    test_ds,
    device: str,
    vposer,
) -> np.ndarray:
    """
    Iterate over every frame in the windowed test split and build X_real.
    Returns X_real of shape (N, 64) = [z_A, z_B].
    """
    vecs = []
    for window in test_ds.datasets:
        for frame_idx in range(len(window)):
            sample = to_batch_tensors(unpack_sample(window[frame_idx]), device)
            vecs.append(_latent_pair_vector(vposer, sample["poseA"], sample["poseB"], device))

    X_real = np.stack(vecs, axis=0)
    print(
        f"  X_real stats: mean={float(X_real.mean()):.4f}, "
        f"std={float(X_real.std()):.4f}, "
        f"max_abs={float(np.abs(X_real).max()):.4f}"
    )
    return X_real


def build_real_interactions_matrix_interx(
    test_ds,
    device: str,
    n_samples: int,
    seed: int,
    vposer,
) -> np.ndarray:
    """Build X_real for Inter-X by random frame sampling over all test sequences."""
    samples = _sample_frames_flat_weighted(
        test_ds=test_ds,
        n_total=n_samples,
        seed=seed,
        device=device,
    )
    if not samples:
        raise RuntimeError("Inter-X test split is empty, cannot build real interaction matrix.")
    X_real = _build_latent_matrix_from_samples(samples, vposer=vposer, device=device)
    print(
        f"  X_real stats: mean={float(X_real.mean()):.4f}, "
        f"std={float(X_real.std()):.4f}, "
        f"max_abs={float(np.abs(X_real).max()):.4f}"
    )
    return X_real


# ---------------------------------------------------------------------------
# Fake interaction matrix (one repetition)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_fake_interactions_once(
    test_ds,
    cinn_model,
    dualhuman_model,
    vposer,
    device: str,
    n_pairs: int,
    seed: int,
    cfg: EvalConfig,
    shared_cfg,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample `n_pairs` frames from the flat pool, generate one reaction per model,
    and return normalized (X_cinn_norm, X_dual_norm).
    """
    if shared_cfg.dataset_source.lower() == "interx":
        # Inter-X is sequence-based; sample frames from the full test-frame pool.
        samples = _sample_frames_flat_weighted(
            test_ds=test_ds,
            n_total=n_pairs,
            seed=seed,
            device=device,
        )
    else:
        window_indices = sample_window_indices(test_ds, n_pairs, seed)
        samples = sample_frames_from_windows_in_range(
            test_ds=test_ds,
            window_indices=window_indices,
            n_total=n_pairs,
            seed=seed,
            device=device,
            frame_start=10,
            frame_end=20,
        )

    cinn_vecs, dual_vecs = [], []
    for sample in samples:
        cinn_out = sample_with_cinn(cinn_model, sample, n_samples=1, device=device, temperature=shared_cfg.temperature)
        dual_out = sample_with_dualhuman_latent_gaussian(
            dualhuman_model,
            sample,
            n_samples=1,
            device=device,
            temperature=shared_cfg.temperature,
        )

        cinn_vecs.append(_latent_pair_vector(vposer, sample["poseA"], cinn_out["pose_samples"], device))
        dual_vecs.append(_latent_pair_vector(vposer, sample["poseA"], dual_out["pose_samples"][0], device))

    X_cinn = np.stack(cinn_vecs, axis=0)
    X_dual = np.stack(dual_vecs, axis=0)
    print(
        f"  X_cinn stats: mean={float(X_cinn.mean()):.4f}, "
        f"std={float(X_cinn.std()):.4f}, "
        f"max_abs={float(np.abs(X_cinn).max()):.4f}"
    )
    print(
        f"  X_dual stats: mean={float(X_dual.mean()):.4f}, "
        f"std={float(X_dual.std()):.4f}, "
        f"max_abs={float(np.abs(X_dual).max()):.4f}"
    )
    return X_cinn, X_dual


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate_pose_kid(cfg: EvalConfig, shared_cfg) -> Dict:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    # 1. Test split
    if shared_cfg.dataset_source.lower() == "interx":
        print("Using Inter-X test split for plausibility evaluation.")
        _, test_ds = build_interx_splits(
            interx_root=shared_cfg.interx_root,
            fps_downsample=shared_cfg.interx_fps_downsample,
            split="test",
            return_full_ds=False,
        )
    else:
        print("Using Hi4D test split for plausibility evaluation.")
        test_ds = build_windowed_test_split(
            hi4d_root=shared_cfg.hi4d_root,
            test_ratio=shared_cfg.test_ratio,
            val_ratio=shared_cfg.val_ratio,
            split_seed=shared_cfg.split_seed,
            window_size=shared_cfg.window_size,
            include_patterns=shared_cfg.include_patterns,
            exclude_patterns=shared_cfg.exclude_patterns,
        )

    # 2. Models
    vposer_cinn     = load_vposer(shared_cfg.vposer_dir, device)
    vposer_dual     = load_vposer(shared_cfg.vposer_dir, device)
    cinn_model      = load_my_model(
        shared_cfg.cinn_ckpt_path,
        vposer_cinn,
        device,
        use_cond_encoder=shared_cfg.use_cond_encoder,
        use_cond_base=shared_cfg.use_cond_base,
    )
    dualhuman_model = load_dualhuman_model(shared_cfg.dualhuman_ckpt_path, vposer_dual, device)

    # 3. Real interaction matrix + normalization stats
    print("Building real interaction matrix...")
    if shared_cfg.dataset_source.lower() == "interx":
        X_real = build_real_interactions_matrix_interx(
            test_ds=test_ds,
            device=device,
            n_samples=cfg.interx_real_n_samples,
            seed=cfg.eval_seed + 777,
            vposer=vposer_cinn,
        )
    else:
        X_real = build_real_interactions_matrix(
            test_ds,
            device,
            vposer=vposer_cinn,
        )
    print(f"  X_real: {X_real.shape}")

    # 4. Repeated KID estimation
    cinn_kids, dual_kids = [], []
    rng = np.random.default_rng(cfg.eval_seed)

    for r in range(cfg.n_repetitions):
        X_cinn_norm, X_dual_norm = build_fake_interactions_once(
            test_ds=test_ds,
            cinn_model=cinn_model,
            dualhuman_model=dualhuman_model,
            vposer=vposer_cinn,
            device=device,
            n_pairs=cfg.n_pairs,
            seed=cfg.eval_seed + r,
            cfg=cfg,
            shared_cfg=shared_cfg,
        )

        # Subsample real to match fake set size for a fair KID comparison
        n_fake = X_cinn_norm.shape[0]
        idx_real = rng.choice(X_real.shape[0], size=n_fake, replace=False)
        X_real_sub = X_real[idx_real]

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
    raise RuntimeError(
        "evaluate_pose_kid now expects shared config from evaluate.py. "
        "Run src/evaluation/sampling_diversity/evaluate.py instead."
    )


if __name__ == "__main__":
    main()