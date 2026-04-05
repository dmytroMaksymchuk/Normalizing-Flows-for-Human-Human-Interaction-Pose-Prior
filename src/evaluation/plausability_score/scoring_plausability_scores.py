import os
import csv
import random
from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Tuple

import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from evaluation.plausability_score.get_plausibility_score import cinn_plausability_one_frame, \
    dualhuman_plausability_one_frame
from evaluation.utils import build_test_dataset, load_vposer, load_my_model, load_dualhuman_model, \
    to_batch_tensors, unpack_sample, make_noisy_variant
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

@dataclass
class EvalConfig:
    hi4d_root: str = r"D:/Hi4D_fixed"
    vposer_dir: str = r"../../../vposer/V02_05"

    my_ckpt_path: str = r"../../train/output/trained_models/cinn_proxemics/best-epoch=099-val/loss_total=-48.2332.ckpt"
    dualhuman_ckpt_path: str = r"../../train/output/trained_models/dual_human_best.pt"

    output_dir: str = r"../../output/goal2_easy_dualhuman_vs_mymodel"

    test_ratio: float = 0.1
    val_ratio: float = 0.1
    split_seed: int = 13
    eval_seed: int = 87

    n_positive_pairs: int = 200

    # Multiple noise levels
    pose_noise_sigmas: List[float] = None
    trans_noise_sigmas: List[float] = None
    rot_noise_sigmas: List[float] = None

    # Defaults to single level if None
    def __post_init__(self):
        if self.pose_noise_sigmas is None:
            self.pose_noise_sigmas = [0.10]
        if self.trans_noise_sigmas is None:
            self.trans_noise_sigmas = [0.00]
        if self.rot_noise_sigmas is None:
            self.rot_noise_sigmas = [0.00]

    include_patterns: Tuple[str, ...] = ("*/*/smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = (
        "pair10/argue10/smplx_npz/*.npz",
        "pair13/*/smplx_npz/*.npz",
        "pair17/*/smplx_npz/*.npz",
        "pair23/highfive23/smplx_npz/*.npz",
        "pair23/leg23/smplx_npz/*.npz",
    )


def sample_random_test_indices(test_ds, n_pairs: int, seed: int):
    rng = random.Random(seed)
    all_indices = list(range(len(test_ds)))
    return rng.sample(all_indices, min(n_pairs, len(all_indices)))


def make_derangement(n: int, seed: int) -> List[int]:
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(i != perm[i] for i in range(n)):
            return perm


def compute_binary_metrics(pos_scores: List[float], neg_scores: List[float]) -> Dict[str, float]:
    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores

    roc_auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    pair_acc = sum(float(p > n) for p, n in zip(pos_scores, neg_scores)) / max(len(pos_scores), 1)
    mean_margin = sum((p - n) for p, n in zip(pos_scores, neg_scores)) / max(len(pos_scores), 1)

    return {
        "roc_auc": float(roc_auc),
        "average_precision": float(ap),
        "pair_acc": float(pair_acc),
        "mean_margin": float(mean_margin),
        "pos_mean": float(sum(pos_scores) / max(len(pos_scores), 1)),
        "neg_mean": float(sum(neg_scores) / max(len(neg_scores), 1)),
    }


def plot_histograms(scores_rows: List[Dict], out_path: str):
    # Count unique noise levels for subplot layout
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] != "positive"))
    n_levels = len(noise_levels)
    if n_levels == 0:
        n_levels = 1

    fig, axes = plt.subplots(2, max(n_levels, 2), figsize=(4 * max(n_levels, 2), 8))
    if n_levels == 1:
        axes = axes.reshape(2, 1)

    methods = ["my_model", "dualhuman"]

    for r, method in enumerate(methods):
        for c, noise_level in enumerate(noise_levels):
            ax = axes[r, c] if n_levels > 1 else axes[r, 0]

            pos = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]

            ax.hist(pos, bins=20, alpha=0.6, density=True, label="positive")
            ax.hist(neg, bins=20, alpha=0.6, density=True, label=f"noisy σ={noise_level}")
            ax.set_title(f"{method}: σ={noise_level}")
            ax.set_xlabel("score")
            ax.set_ylabel("density")
            ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_roc_curves(scores_rows: List[Dict], out_path: str):
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] == "noisy"))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Mismatch ROC
    ax = axes[0]
    for method in ["my_model", "dualhuman"]:
        pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
        neg = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "mismatch"]

        y_true = [1] * len(pos) + [0] * len(neg)
        y_score = pos + neg

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{method} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_title("ROC: positive vs mismatch")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()

    # Noisy ROCs (all levels combined)
    ax = axes[1]
    for method in ["my_model", "dualhuman"]:
        pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
        neg = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "noisy"]

        y_true = [1] * len(pos) + [0] * len(neg)
        y_score = pos + neg

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{method} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_title("ROC: positive vs noisy (all levels)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_per_noise_roc_curves(scores_rows: List[Dict], output_dir: str):
    """ROC curves for each noise level separately"""
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] == "noisy"))

    for noise_level in noise_levels:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        for method in ["my_model", "dualhuman"]:
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]

            y_true = [1] * len(pos) + [0] * len(neg)
            y_score = pos + neg

            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc = roc_auc_score(y_true, y_score)
            ax.plot(fpr, tpr, label=f"{method} (AUC={auc:.3f})")

        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set_title(f"ROC: positive vs noisy (σ={noise_level})")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"roc_noise_{noise_level}.png"), dpi=200)
        plt.close(fig)
def plot_per_noise_histograms(scores_rows: List[Dict], output_dir: str):
    """Histograms for each noise level separately"""
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] == "noisy"))

    for noise_level in noise_levels:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        methods = ["my_model", "dualhuman"]

        for c, method in enumerate(methods):
            ax = axes[c]
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]

            ax.hist(pos, bins=20, alpha=0.6, density=True, label="positive")
            ax.hist(neg, bins=20, alpha=0.6, density=True, label=f"noisy σ={noise_level}")
            ax.set_title(f"{method}")
            ax.set_xlabel("score")
            ax.set_ylabel("density")
            ax.legend()

        plt.suptitle(f"Histograms: σ={noise_level}")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"hist_noise_{noise_level}.png"), dpi=200)
        plt.close(fig)


def plot_metrics_vs_noise(scores_rows: List[Dict], per_noise_rows: List[Dict], output_dir: str):
    """Line plots showing metrics degradation vs noise level"""
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] == "noisy"))
    noise_nums = [float(nl) for nl in noise_levels]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # Keep existing 2x2

    metrics = ["roc_auc", "average_precision", "pair_acc", "mean_margin"]
    methods = ["my_model", "dualhuman"]

    metric_idx = 0
    for row in range(2):
        for col in range(2):
            if metric_idx >= len(metrics):
                break
            metric = metrics[metric_idx]
            ax = axes[row, col]

            for method in methods:
                values = []
                for noise_level in noise_levels:
                    row_data = next((x for x in per_noise_rows
                                     if x["method"] == method and x["noise_level"] == noise_level), None)
                    values.append(row_data[metric] if row_data else 0.0)

                ax.plot(noise_nums, values, 'o-', label=method, linewidth=2, markersize=8)

            ax.set_title(metric.replace("_", " ").title())
            ax.set_xlabel("Noise σ")
            ax.set_ylabel("Score")
            ax.grid(True, alpha=0.3)
            ax.legend()
            metric_idx += 1

    plt.suptitle("Model Performance vs Noise Level")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metrics_vs_noise.png"), dpi=200)
    plt.close(fig)



def run_eval(cfg: EvalConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Pose noise levels: {cfg.pose_noise_sigmas}")
    print(f"Trans noise levels: {cfg.trans_noise_sigmas}")
    print(f"Rot noise levels: {cfg.rot_noise_sigmas}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    ds, test_ds = build_test_dataset(
        hi4d_root=cfg.hi4d_root,
        test_ratio=cfg.test_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.split_seed,
        include_patterns=cfg.include_patterns,
        exclude_patterns=cfg.exclude_patterns,
    )

    vposer_cinn = load_vposer(cfg.vposer_dir, device)
    vposer_dualhuman = load_vposer(cfg.vposer_dir, device)

    my_model = load_my_model(cfg.my_ckpt_path, vposer_cinn, device)
    dualhuman_model = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dualhuman, device)

    chosen_indices = sample_random_test_indices(test_ds, cfg.n_positive_pairs, cfg.eval_seed)
    perm = make_derangement(len(chosen_indices), cfg.eval_seed + 1)

    selected_samples = [to_batch_tensors(unpack_sample(test_ds[i]), device) for i in chosen_indices]

    scores_rows = []
    paired_rows = []

    # Generate all noisy variants for each noise level combination
    for i, s_pos in enumerate(selected_samples):
        s_mis = selected_samples[perm[i]]

        poseA = s_pos["poseA"]
        poseB_pos = s_pos["poseB"]
        goA = s_pos["goA"]
        goB_pos = s_pos["goB"]
        trA = s_pos["trA"]
        trB_pos = s_pos["trB"]

        poseB_mis = s_mis["poseB"]
        goB_mis = s_mis["goB"]
        trB_mis = s_mis["trB"]

        frame_id = s_pos["frame_id"]
        mis_frame_id = s_mis["frame_id"]

        # Positive scores (computed once)
        with torch.no_grad():
            my_pos = float(cinn_plausability_one_frame(my_model, poseA, poseB_pos, trA, goA, trB_pos, goB_pos))
            dh_pos = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, poseB_pos))

        # Mismatch scores (computed once)
        with torch.no_grad():
            my_mis = float(cinn_plausability_one_frame(my_model, poseA, poseB_mis, trA, goA, trB_mis, goB_mis))
            dh_mis = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, poseB_mis))

        # Multiple noise levels
        noisy_scores = {"my_model": [], "dualhuman": []}
        for noise_idx, (pose_sigma, trans_sigma, rot_sigma) in enumerate(
                product(cfg.pose_noise_sigmas, cfg.trans_noise_sigmas, cfg.rot_noise_sigmas)
        ):
            poseB_noisy, trB_noisy, goB_noisy = make_noisy_variant(
                poseB=poseB_pos,
                trB=trB_pos,
                goB=goB_pos,
                pose_sigma=pose_sigma,
                trans_sigma=trans_sigma,
                rot_sigma=rot_sigma,
                seed=cfg.eval_seed + 1000 + i * 10 + noise_idx,
            )

            with torch.no_grad():
                my_noisy = float(
                    cinn_plausability_one_frame(my_model, poseA, poseB_noisy, trA, goA, trB_noisy, goB_noisy))
                dh_noisy = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, poseB_noisy))

            noise_level = f"{pose_sigma:.2f}"  # Use pose_sigma as identifier

            # Store in scores_rows
            scores_rows.extend([
                {"pair_id": i, "frame_id": frame_id, "other_frame_id": frame_id,
                 "method": "my_model", "label": "positive", "score": my_pos, "noise_level": "N/A"},
                {"pair_id": i, "frame_id": frame_id, "other_frame_id": mis_frame_id,
                 "method": "my_model", "label": "mismatch", "score": my_mis, "noise_level": "N/A"},
                {"pair_id": i, "frame_id": frame_id, "other_frame_id": frame_id,
                 "method": "my_model", "label": "noisy", "score": my_noisy, "noise_level": noise_level},

                {"pair_id": i, "frame_id": frame_id, "other_frame_id": frame_id,
                 "method": "dualhuman", "label": "positive", "score": dh_pos, "noise_level": "N/A"},
                {"pair_id": i, "frame_id": frame_id, "other_frame_id": mis_frame_id,
                 "method": "dualhuman", "label": "mismatch", "score": dh_mis, "noise_level": "N/A"},
                {"pair_id": i, "frame_id": frame_id, "other_frame_id": frame_id,
                 "method": "dualhuman", "label": "noisy", "score": dh_noisy, "noise_level": noise_level},
            ])

            # Store in paired_rows (one row per noise level)
            paired_rows.append({
                "pair_id": i,
                "frame_id": frame_id,
                "mismatch_frame_id": mis_frame_id,
                "noise_level": noise_level,
                "my_positive": my_pos,
                "my_mismatch": my_mis,
                "my_noisy": my_noisy,
                "dualhuman_positive": dh_pos,
                "dualhuman_mismatch": dh_mis,
                "dualhuman_noisy": dh_noisy,
            })

    # Save CSVs
    raw_csv = os.path.join(cfg.output_dir, "raw_scores.csv")
    with open(raw_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pair_id", "frame_id", "other_frame_id", "method", "label", "score", "noise_level"]
        )
        writer.writeheader()
        writer.writerows(scores_rows)

    paired_csv = os.path.join(cfg.output_dir, "paired_scores.csv")
    with open(paired_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id", "frame_id", "mismatch_frame_id", "noise_level",
                "my_positive", "my_mismatch", "my_noisy",
                "dualhuman_positive", "dualhuman_mismatch", "dualhuman_noisy",
            ]
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    # Summary metrics
    summary_rows = []
    for method in ["my_model", "dualhuman"]:
        pos_scores = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
        mis_scores = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "mismatch"]

        # All noisy levels combined
        noisy_scores = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "noisy"]

        mismatch_metrics = compute_binary_metrics(pos_scores, mis_scores)
        noisy_metrics = compute_binary_metrics(pos_scores, noisy_scores)

        summary_rows.append({"method": method, "task": "positive_vs_mismatch", **mismatch_metrics})
        summary_rows.append({"method": method, "task": "positive_vs_noisy_all", **noisy_metrics})

    summary_csv = os.path.join(cfg.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="") as f:
        fieldnames = [
            "method", "task",
            "roc_auc", "average_precision", "pair_acc", "mean_margin",
            "pos_mean", "neg_mean"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Per-noise-level summary
    noise_levels = sorted(set(x["noise_level"] for x in scores_rows if x["label"] == "noisy"))
    per_noise_csv = os.path.join(cfg.output_dir, "per_noise_summary.csv")
    per_noise_rows = []

    for noise_level in noise_levels:
        for method in ["my_model", "dualhuman"]:
            pos_scores = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg_scores = [x["score"] for x in scores_rows
                          if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]

            metrics = compute_binary_metrics(pos_scores, neg_scores)
            per_noise_rows.append({
                "method": method,
                "noise_level": noise_level,
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "pair_acc": metrics["pair_acc"],
                "mean_margin": metrics["mean_margin"],
                "pos_mean": metrics["pos_mean"],
                "neg_mean": metrics["neg_mean"]
            })

    with open(per_noise_csv, "w", newline="") as f:
        fieldnames = ["method", "noise_level", "roc_auc", "average_precision", "pair_acc", "mean_margin", "pos_mean",
                      "neg_mean"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_noise_rows)

    print("Generating plots...")

    # Original combined plots
    plot_histograms(scores_rows, os.path.join(cfg.output_dir, "score_histograms_combined.png"))
    plot_roc_curves(scores_rows, os.path.join(cfg.output_dir, "roc_curves_combined.png"))

    # NEW per-noise plots
    plot_per_noise_roc_curves(scores_rows, cfg.output_dir)
    plot_per_noise_histograms(scores_rows, cfg.output_dir)
    plot_metrics_vs_noise(scores_rows, per_noise_rows, cfg.output_dir)

    print("All plots saved!")

    print("\nDone.")
    print(f"Saved raw scores to: {raw_csv}")
    print(f"Saved paired scores to: {paired_csv}")
    print(f"Saved summary to: {summary_csv}")
    print(f"Saved per-noise summary to: {per_noise_csv}")
    print(f"All plots saved in: {cfg.output_dir}")



def main():
    cfg = EvalConfig(
        pose_noise_sigmas=[0.05, 0.10, 0.15, 0.20],
        trans_noise_sigmas=[0.00],
        rot_noise_sigmas=[0.00]
    )
    run_eval(cfg)


if __name__ == "__main__":
    main()
