import os
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple
from evaluation.utils import build_test_dataset, load_vposer, load_my_model, load_dualhuman_model
from evaluation.sampling_diversity.sample import sample_with_cinn, sample_with_dualhuman_latent_gaussian

from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix, ReactionPrior

@dataclass
class EvalConfig:
    hi4d_root: str = r"D:/Hi4D_fixed"
    vposer_dir: str = r"../../../vposer/V02_05"

    cinn_ckpt_path: str = r"../../train/output/trained_models/cinn_proxemics/best-epoch=099-val/loss_total=-48.2332.ckpt"
    dualhuman_ckpt_path: str = r"../../train/output/trained_models/dual_human_best.pt"

    test_ratio: float = 0.1
    val_ratio: float = 0.1
    split_seed: int = 13
    eval_seed: int = 1234

    n_pairs: int = 50
    n_samples_per_pair: int = 20

    pose_weight: float = 1.0
    trans_weight: float = 0.0

    output_dir: str = r"../../output/goal1_eval_dualhuman_vs_cinn"

    include_patterns: Tuple[str, ...] = ("*/*/smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = (
        "pair10/argue10/smplx_npz/*.npz",
        "pair13/*/smplx_npz/*.npz",
        "pair17/*/smplx_npz/*.npz",
        "pair23/highfive23/smplx_npz/*.npz",
        "pair23/leg23/smplx_npz/*.npz",
    )

# in your main eval file
import numpy as np
import torch

from kid import build_interaction_vector, pose_kid

def build_real_interactions_matrix(test_ds):
    """
    Build X_real of shape (N_real, 135) from the entire test set.
    """
    interaction_vecs = []

    for idx in range(len(test_ds)):
        s = test_ds[idx]

        poseA = s.poseA.reshape(21, 3).cpu()
        poseB = s.poseB.reshape(21, 3).cpu()

        d_rel, r_rel_6d = ReactionPrior.compute_relative_transform(
            trans_A=s.trA.reshape(1,3).cpu(),
            rot_A=axis_angle_to_matrix(s.goA.reshape(1,3).cpu()),
            trans_B=s.trB.reshape(1,3).cpu(),
            rot_B=axis_angle_to_matrix(s.goB.reshape(1,3).cpu()),
        )

        d_rel = d_rel.cpu()
        r_rel_6d = r_rel_6d.cpu()

        v = build_interaction_vector(poseA, poseB, d_rel, r_rel_6d)
        interaction_vecs.append(v.numpy())

    X_real = np.stack(interaction_vecs, axis=0)  # (N_real, 135)

    # Optional: standardize using mean/std over real data
    mean = X_real.mean(axis=0, keepdims=True)
    std = X_real.std(axis=0, keepdims=True) + 1e-8
    X_real_norm = (X_real - mean) / std

    return X_real_norm, mean, std


@torch.no_grad()
def sample_one_cinn_interaction(
    cinn_model, sample, device: str,
    rel_pos: torch.Tensor, rel_rot6d: torch.Tensor,
):
    """
    Generate one reaction pose B for this sample with cINN, return 135D vector.
    """
    out = sample_with_cinn(
        cinn_model=cinn_model,
        sample=sample,
        n_samples=1,
        device=device,
    )
    poseB_gen = out["pose_samples"]      # [21,3]

    poseA = sample.poseA.reshape(21,3).cpu()
    rel_pos = rel_pos.cpu()
    rel_rot6d = rel_rot6d.cpu()

    v = build_interaction_vector(poseA, poseB_gen.cpu(), rel_pos, rel_rot6d)
    return v.numpy()


@torch.no_grad()
def sample_one_dual_interaction(
    dualhuman_model, sample, device: str,
    rel_pos: torch.Tensor, rel_rot6d: torch.Tensor,
):
    out = sample_with_dualhuman_latent_gaussian(
        dualhuman_model=dualhuman_model,
        sample=sample,
        n_samples=1,
        device=device,
    )
    poseB_gen = out["pose_samples"][0]   # [21,3]

    poseA = sample.poseA.reshape(21,3).cpu()
    rel_pos = rel_pos.cpu()
    rel_rot6d = rel_rot6d.cpu()

    v = build_interaction_vector(poseA, poseB_gen.cpu(), rel_pos, rel_rot6d)
    return v.numpy()

def build_fake_interactions_once(
    test_ds,
    cinn_model,
    dualhuman_model,
    device: str,
    n_pairs: int,
    seed: int,
    mean: np.ndarray,
    std: np.ndarray,
):
    """
    Returns:
      X_cinn_norm, X_dual_norm: (M,135) numpy arrays normalized with (mean,std)
    """
    rng = random.Random(seed)
    all_indices = list(range(len(test_ds)))
    chosen = rng.sample(all_indices, min(n_pairs, len(all_indices)))

    cinn_vecs = []
    dual_vecs = []

    for idx in chosen:
        s = test_ds[idx]

        d_rel, r_rel_6d = ReactionPrior.compute_relative_transform(
            trans_A=s.trA.reshape(1, 3).cpu(),
            rot_A=axis_angle_to_matrix(s.goA.reshape(1, 3).cpu()),
            trans_B=s.trB.reshape(1, 3).cpu(),
            rot_B=axis_angle_to_matrix(s.goB.reshape(1, 3).cpu()),
        )

        cinn_v = sample_one_cinn_interaction(
            cinn_model, s, device, d_rel, r_rel_6d
        )
        dual_v = sample_one_dual_interaction(
            dualhuman_model, s, device, d_rel, r_rel_6d
        )

        cinn_vecs.append(cinn_v)
        dual_vecs.append(dual_v)

    X_cinn = np.stack(cinn_vecs, axis=0)
    X_dual = np.stack(dual_vecs, axis=0)

    # normalize with real-data stats
    X_cinn_norm = (X_cinn - mean) / std
    X_dual_norm = (X_dual - mean) / std

    return X_cinn_norm, X_dual_norm


def evaluate_pose_kid_dualhuman_vs_cinn(cfg: EvalConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    full_ds, test_ds = build_test_dataset(
        hi4d_root=cfg.hi4d_root,
        test_ratio=cfg.test_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.split_seed,
        include_patterns=cfg.include_patterns,
        exclude_patterns=cfg.exclude_patterns,
    )

    # Load models
    vposer_cinn = load_vposer(cfg.vposer_dir, device)
    vposer_dual = load_vposer(cfg.vposer_dir, device)
    cinn_model = load_my_model(cfg.cinn_ckpt_path, vposer_cinn, device)
    dualhuman_model = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dual, device)

    # === 1) Build global REAL interaction matrix and its normalization ===
    X_real_norm, mean_real, std_real = build_real_interactions_matrix(test_ds)

    # === 2) Repeated sampling for FAKE sets and KID ===
    R = 30  # number of repetitions
    cinn_kids = []
    dual_kids = []

    for r in range(R):
        seed_r = cfg.eval_seed + r

        X_cinn_norm, X_dual_norm = build_fake_interactions_once(
            test_ds=test_ds,
            cinn_model=cinn_model,
            dualhuman_model=dualhuman_model,
            device=device,
            n_pairs=cfg.n_pairs,
            seed=seed_r,
            mean=mean_real,
            std=std_real,
        )

        # Subsample real to same size as fake for fairness
        n_fake = X_cinn_norm.shape[0]
        idx_real = np.random.choice(X_real_norm.shape[0], size=n_fake, replace=False)
        X_real_sub = X_real_norm[idx_real]

        cinn_mean, _ = pose_kid(X_real_sub, X_cinn_norm)
        dual_mean, _ = pose_kid(X_real_sub, X_dual_norm)

        cinn_kids.append(cinn_mean)
        dual_kids.append(dual_mean)

        print(f"[rep {r+1:02d}/{R}] KID_cinn={cinn_mean:.5f}  KID_dual={dual_mean:.5f}")

    cinn_kids = np.array(cinn_kids)
    dual_kids = np.array(dual_kids)

    results = {
        "cinn_kid_mean": float(cinn_kids.mean()),
        "cinn_kid_std": float(cinn_kids.std()),
        "dual_kid_mean": float(dual_kids.mean()),
        "dual_kid_std": float(dual_kids.std()),
        "R": R,
        "n_pairs": cfg.n_pairs,
    }

    # Save summary
    import json
    summary_path = os.path.join(cfg.output_dir, "pose_kid_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Pose-KID summary ===")
    print(f"cINN   KID: {results['cinn_kid_mean']:.6f} ± {results['cinn_kid_std']:.6f}")
    print(f"DualH KID: {results['dual_kid_mean']:.6f} ± {results['dual_kid_std']:.6f}")
    print(f"Saved summary to: {summary_path}")

    return results

def main():
    cfg = EvalConfig()
    results = evaluate_pose_kid_dualhuman_vs_cinn(cfg)


if __name__ == "__main__":
    main()