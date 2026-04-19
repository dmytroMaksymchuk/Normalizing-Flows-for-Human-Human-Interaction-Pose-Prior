import math

import torch
from torch.utils.data import random_split
import random

from data_loader.FastHi4DSequence import FastHi4DSequence
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.tools.model_loader import load_model
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from models.INN_dualhuman.dualhuman_prior import ReactionPrior as DualHumanReactionPrior
from train.DualHuman.dualhuman_module import DualHumanModule


# Loading models -----------------------------------------------
def load_vposer(vposer_dir: str, device: str):
    vp, _ = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    return vp.to(device).eval()


def load_my_model(my_ckpt_path: str, vposer, device: str, n_layers=6, hidden_dim=64):
    pl_module = CINNProxemicsModule.load_from_checkpoint(
        my_ckpt_path,
        map_location=device,
        vposer=vposer,
        latentD=int(vposer.latentD),
        n_layers=n_layers,
        hidden_dim=hidden_dim
    )
    return pl_module.model.to(device).eval()

def load_dualhuman_model(dualhuman_ckpt_path: str, vposer, device: str):
    latentD = int(vposer.latentD)
    pl_module = DualHumanModule.load_from_checkpoint(
        dualhuman_ckpt_path,
        map_location=device,
        vposer=vposer,
        latentD=latentD,
        n_layers=6,
        hidden_dim=64,
    )
    return pl_module.model.to(device).eval()

# --------------------------------------------------------------

# Dataset loading -----------------------------------------------
def build_test_dataset(
    hi4d_root,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=13,
    include_patterns=("*/*/smplx_npz/*.npz",),
    exclude_patterns=(),
):
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )

    n = len(ds)
    test_n = int(test_ratio * n)
    val_n = int(val_ratio * n)
    train_n = n - test_n - val_n

    g = torch.Generator().manual_seed(seed)
    _, _, test_ds = random_split(ds, [train_n, val_n, test_n], generator=g)
    return ds, test_ds
# --------------------------------------------------------------

# Data handling -----------------------------------------------
def unpack_sample(sample):
    if hasattr(sample, "poseA"):
        frame_id = getattr(sample, "frame_id", "unknown_frame")
        return {
            "poseA": sample.poseA,
            "poseB": sample.poseB,
            "goA": sample.goA,
            "goB": sample.goB,
            "trA": sample.trA,
            "trB": sample.trB,
            "frame_id": frame_id,
        }
    if isinstance(sample, dict):
        return sample

    poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = sample
    return {
        "poseA": poseA,
        "poseB": poseB,
        "goA": goA,
        "goB": goB,
        "trA": trA,
        "trB": trB,
        "frame_id": frame_id,
    }


def to_batch_tensors(sample_dict, device: str):
    return {
        "poseA": sample_dict["poseA"].reshape(1, 21, 3).to(device),
        "poseB": sample_dict["poseB"].reshape(1, 21, 3).to(device),
        "goA": sample_dict["goA"].reshape(1, 3).to(device),
        "goB": sample_dict["goB"].reshape(1, 3).to(device),
        "trA": sample_dict["trA"].reshape(1, 3).to(device),
        "trB": sample_dict["trB"].reshape(1, 3).to(device),
        "betasA": sample_dict.get("betasA", torch.zeros(1, 16)).to(device),
        "betasB": sample_dict.get("betasB", torch.zeros(1, 16)).to(device),
        "frame_id": sample_dict["frame_id"],
    }

# --------------------------------------------------------------

# Corrupt -----------------------------------------------
def randn_like_seeded(x: torch.Tensor, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(x.shape, generator=g, device="cpu", dtype=x.dtype).to(x.device)

def sample_random_test_indices(test_ds, n_pairs: int, seed: int):
    rng = random.Random(seed)
    all_indices = list(range(len(test_ds)))
    return rng.sample(all_indices, min(n_pairs, len(all_indices)))
def make_noisy_variant(
    poseB: torch.Tensor,
    trB: torch.Tensor,
    goB: torch.Tensor,
    pose_sigma: float,
    trans_sigma: float,
    rot_sigma: float,
    seed: int,
):
    pose_noise = randn_like_seeded(poseB, seed + 0)
    trans_noise = randn_like_seeded(trB, seed + 1)
    rot_noise = randn_like_seeded(goB, seed + 2)

    poseB_noisy = poseB + pose_sigma * pose_noise
    trB_noisy = trB + trans_sigma * trans_noise
    goB_noisy = goB + rot_sigma * rot_noise

    return poseB_noisy, trB_noisy, goB_noisy
# --------------------------------------------------------------

# Probability Evaluation -----------------------------------------------
def diag_gaussian_log_prob(x: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor):
    var = torch.exp(2.0 * log_sigma).clamp_min(1e-8)
    return -0.5 * (((x - mu) ** 2) / var + 2.0 * log_sigma + math.log(2.0 * math.pi)).sum(dim=-1)
# --------------------------------------------------------------



"""
eval_toolkit.py
---------------
Reusable utilities for Hi4D-based evaluation:
  - Window-based test split (mirrors Hi4DDataModule exactly)
  - Frame sampling from windows
  - Derangement for mismatch construction
  - Binary classification metrics
  - CSV writing
  - Standard plots (ROC, histograms, metrics-vs-noise)
"""

import os
import csv
import glob
import random
from typing import Dict, List

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from torch.utils.data import Subset, ConcatDataset

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from evaluation.utils import to_batch_tensors, unpack_sample


# ---------------------------------------------------------------------------
# Window-based test split
# ---------------------------------------------------------------------------

def discover_sequences(hi4d_root: str) -> List[str]:
    candidates = sorted(glob.glob(os.path.join(hi4d_root, "*", "*")))
    seqs = [d for d in candidates if os.path.isdir(d)]
    if not seqs:
        raise FileNotFoundError(
            f"No sequence directories found under {hi4d_root}. "
            "Expected structure: <root>/pair<N>/<action>/."
        )
    return seqs


def make_windows(seq_ds, window_size: int) -> List[Subset]:
    n = len(seq_ds)
    return [
        Subset(seq_ds, list(range(start, start + window_size)))
        for start in range(0, n - window_size + 1, window_size)
    ]


def build_windowed_test_frame_ids(
        hi4d_root: str,
        test_ratio: float,
        split_seed: int,
        window_size: int,
        include_patterns: tuple = ("smplx*.npz",),
        exclude_patterns: tuple = (),
):
    seq_dirs = discover_sequences(hi4d_root)
    all_windows = []

    for seq_dir in seq_dirs:
        seq_dir += "/smplx_npz/"
        ds = FastHi4DSequence(
            seq_dir=seq_dir,
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
        )

        n_frames = len(ds)
        if n_frames < window_size:
            continue

        # This identically mirrors your make_windows() logic:
        # [Subset(seq_ds, list(range(start, start + window_size))) for start in range(0, n - window_size + 1, window_size)]
        for start in range(0, n_frames - window_size + 1, window_size):
            all_windows.append((ds, list(range(start, start + window_size))))

    # Because all_windows has the exact same initial order and size as in build_windowed_test_split,
    # random.shuffle with the same split_seed will produce the exact same permutation.
    rng = random.Random(split_seed)
    rng.shuffle(all_windows)

    n = len(all_windows)
    n_test = max(1, round(test_ratio * n))
    test_windows = all_windows[n - n_test:]

    # Add the print to mathematically verify they match the original
    print(
        f"[build_windowed_test_frame_ids] total_windows={n} | "
        f"test_windows={len(test_windows)} | "
        f"approx_frames={len(test_windows) * window_size}"
    )

    return test_windows

def build_windowed_test_split(
    hi4d_root: str,
    test_ratio: float,
    val_ratio: float,
    split_seed: int,
    window_size: int,
    include_patterns: tuple = ("*.npz",),
    exclude_patterns: tuple = (),
) -> ConcatDataset:
    """
    Reproduces the exact same window list and split as Hi4DDataModule.
    Returns a ConcatDataset of test-split windows only.
    """
    seq_dirs = discover_sequences(hi4d_root)
    all_windows: List[Subset] = []

    for seq_dir in seq_dirs:
        # seq_dir += "/smplx_npz/"
        ds = Hi4DMultiSequence(
            hi4d_root=seq_dir,
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
        )
        if len(ds) < window_size:
            continue
        all_windows.extend(make_windows(ds, window_size))

    rng = random.Random(split_seed)
    rng.shuffle(all_windows)

    n = len(all_windows)
    n_test = max(1, round(test_ratio * n))

    test_windows = all_windows[n - n_test:]
    print(
        f"[build_windowed_test_split] total_windows={n} | "
        f"test_windows={len(test_windows)} | "
        f"approx_frames={len(test_windows) * window_size}"
    )
    return ConcatDataset(test_windows)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_window_indices(test_ds: ConcatDataset, n: int, seed: int) -> List[int]:
    """Sample `n` window indices (into test_ds.datasets) without replacement."""
    rng = random.Random(seed)
    n_windows = len(test_ds.datasets)
    return rng.sample(list(range(n_windows)), min(n, n_windows))


def sample_frames_from_windows(
    test_ds: ConcatDataset,
    window_indices: List[int],
    n_total: int,
    seed: int,
    device: str,
) -> List[Dict]:
    """
    Sample `n_total` frames from the given windows (round-robin, random position).
    Returns a list of sample dicts ready for model inference.
    """
    rng = random.Random(seed)
    n_windows = len(window_indices)
    samples = []
    for i in range(n_total):
        win_idx = window_indices[i % n_windows]
        window  = test_ds.datasets[win_idx]
        frame   = rng.randrange(len(window))
        samples.append(to_batch_tensors(unpack_sample(window[frame]), device))
    return samples


def sample_frames_flat(
    test_ds: ConcatDataset,
    n_total: int,
    seed: int,
    device: str,
) -> List[Dict]:
    """
    Sample `n_total` frames uniformly from the entire pool of test frames
    (all windows, all positions) with replacement.
    n_total can exceed the number of windows.
    """
    rng = random.Random(seed)
    windows = test_ds.datasets          # list of Subset windows
    n_windows = len(windows)
    samples = []
    for _ in range(n_total):
        win  = windows[rng.randrange(n_windows)]
        frame = rng.randrange(len(win))
        samples.append(to_batch_tensors(unpack_sample(win[frame]), device))
    return samples

def make_derangement(n: int, seed: int) -> List[int]:
    """Permutation where no element maps to itself — used for mismatch pairing."""
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(i != perm[i] for i in range(n)):
            return perm


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_binary_metrics(
    pos_scores: List[float], neg_scores: List[float]
) -> Dict[str, float]:
    y_true  = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores
    return {
        "roc_auc":           float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "pair_acc":          sum(p > n for p, n in zip(pos_scores, neg_scores))
                             / max(len(pos_scores), 1),
        "mean_margin":       sum(p - n for p, n in zip(pos_scores, neg_scores))
                             / max(len(pos_scores), 1),
        "pos_mean":          sum(pos_scores) / max(len(pos_scores), 1),
        "neg_mean":          sum(neg_scores) / max(len(neg_scores), 1),
    }


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def write_csv(path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_roc_curves(
    scores_rows: List[Dict],
    methods: List[str],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, label, title in [
        (axes[0], "mismatch", "ROC: positive vs mismatch"),
        (axes[1], "noisy",    "ROC: positive vs noisy (all levels)"),
    ]:
        for method in methods:
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == label]
            y_true, y_score = [1]*len(pos)+[0]*len(neg), pos+neg
            fpr, tpr, _ = roc_curve(y_true, y_score)
            ax.plot(fpr, tpr, label=f"{method} (AUC={roc_auc_score(y_true, y_score):.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_per_noise_roc_curves(
    scores_rows: List[Dict],
    methods: List[str],
    output_dir: str,
) -> None:
    noise_levels = sorted({x["noise_level"] for x in scores_rows if x["label"] == "noisy"})
    for noise_level in noise_levels:
        fig, ax = plt.subplots(figsize=(8, 6))
        for method in methods:
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]
            y_true, y_score = [1]*len(pos)+[0]*len(neg), pos+neg
            fpr, tpr, _ = roc_curve(y_true, y_score)
            ax.plot(fpr, tpr, label=f"{method} (AUC={roc_auc_score(y_true, y_score):.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set(title=f"ROC: positive vs noisy (σ={noise_level})",
               xlabel="False positive rate", ylabel="True positive rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"roc_noise_{noise_level}.png"), dpi=200)
        plt.close(fig)


def plot_per_noise_histograms(
    scores_rows: List[Dict],
    methods: List[str],
    output_dir: str,
) -> None:
    noise_levels = sorted({x["noise_level"] for x in scores_rows if x["label"] == "noisy"})
    for noise_level in noise_levels:
        fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 4.5))
        if len(methods) == 1:
            axes = [axes]
        for ax, method in zip(axes, methods):
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]
            ax.hist(pos, bins=20, alpha=0.6, density=True, label="positive")
            ax.hist(neg, bins=20, alpha=0.6, density=True, label=f"noisy σ={noise_level}")
            ax.set(title=method, xlabel="score", ylabel="density")
            ax.legend()
        plt.suptitle(f"Histograms: σ={noise_level}")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"hist_noise_{noise_level}.png"), dpi=200)
        plt.close(fig)


def plot_metrics_vs_noise(
    scores_rows: List[Dict],
    per_noise_rows: List[Dict],
    methods: List[str],
    output_dir: str,
) -> None:
    noise_levels = sorted({x["noise_level"] for x in scores_rows if x["label"] == "noisy"})
    noise_nums   = [float(nl) for nl in noise_levels]
    metrics      = ["roc_auc", "average_precision", "pair_acc", "mean_margin"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, metric in zip(axes.flat, metrics):
        for method in methods:
            values = [
                next((r[metric] for r in per_noise_rows
                      if r["method"] == method and r["noise_level"] == nl), 0.0)
                for nl in noise_levels
            ]
            ax.plot(noise_nums, values, "o-", label=method, linewidth=2, markersize=8)
        ax.set(title=metric.replace("_", " ").title(), xlabel="Noise σ", ylabel="Score")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.suptitle("Model Performance vs Noise Level")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metrics_vs_noise.png"), dpi=200)
    plt.close(fig)

