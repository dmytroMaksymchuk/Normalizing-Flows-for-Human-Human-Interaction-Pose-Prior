import os
import csv
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from evaluation.utils import (
    build_windowed_test_split,
    sample_window_indices,
    sample_frames_from_windows,
    write_csv, sample_frames_flat,
)
from evaluation.sampling_diversity.sample import (
    sample_with_cinn,
    sample_with_dualhuman_latent_gaussian,
)
from evaluation.utils import load_vposer, load_my_model, load_dualhuman_model


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    hi4d_root:           str   = r"D:/Hi4D"
    vposer_dir:          str   = r"../../../external/vposer/V02_05"

    cinn_ckpt_path:      str   = (
        r"../../train/output/trained_models/cinn_proxemics/act-norm_perm_merge_ELU_64_6_window-30_cinn_proxemics/"
        r"best-epoch=042-val/loss_total=10.6908-v1.ckpt"
    )
    dualhuman_ckpt_path: str   = r"../../train/output/trained_models/dualhuman/act-norm_perm_merge_ELU_64_6_window-30_dualhuman/best-epoch=099-val/loss_total=86.4180.ckpt"

    # Must match Hi4DDataModule exactly
    test_ratio:  float = 0.1
    val_ratio:   float = 0.1
    split_seed:  int   = 13
    window_size: int   = 30

    eval_seed:           int   = 1234
    n_pairs:             int   = 50
    n_samples_per_pair:  int   = 20

    pose_weight:  float = 1.0
    trans_weight: float = 0.0

    output_dir: str = r"../../output/goal1_eval_dualhuman_vs_cinn"

    include_patterns: Tuple[str, ...] = ("smplx*.npz",)
    exclude_patterns: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------

def average_pairwise_distance(
    pose_samples: torch.Tensor,   # [N, 21, 3]
    pose_weight: float = 1.0,
) -> float:
    N = pose_samples.shape[0]
    total, count = 0.0, 0
    for i in range(N):
        for j in range(i + 1, N):
            dist = torch.norm(pose_samples[i] - pose_samples[j], dim=-1).mean()
            total += (pose_weight * dist).item()
            count += 1
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate_diversity(cfg: EvalConfig) -> Dict:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    # 1. Windowed test split — consistent with Hi4DDataModule
    test_ds = build_windowed_test_split(
        hi4d_root=cfg.hi4d_root,
        test_ratio=cfg.test_ratio,
        val_ratio=cfg.val_ratio,
        split_seed=cfg.split_seed,
        window_size=cfg.window_size,
        include_patterns=cfg.include_patterns,
        exclude_patterns=cfg.exclude_patterns,
    )

    # 2. Load models
    vposer_cinn      = load_vposer(cfg.vposer_dir, device)
    vposer_dual      = load_vposer(cfg.vposer_dir, device)
    cinn_model       = load_my_model(cfg.cinn_ckpt_path, vposer_cinn, device)
    dualhuman_model  = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dual, device)

    # 3. Sample one frame per window (round-robin across windows)
    window_indices = sample_window_indices(test_ds, cfg.n_pairs, cfg.eval_seed)
    samples = sample_frames_flat(test_ds, cfg.n_pairs, cfg.eval_seed, device)


    # 4. Score
    rows: List[Dict] = []

    for eval_idx, sample in enumerate(samples):
        with torch.no_grad():
            cinn_out = sample_with_cinn(
                cinn_model=cinn_model,
                sample=sample,
                n_samples=cfg.n_samples_per_pair,
                device=device,
            )
            dual_out = sample_with_dualhuman_latent_gaussian(
                dualhuman_model=dualhuman_model,
                sample=sample,
                n_samples=cfg.n_samples_per_pair,
                device=device,
            )

        cinn_apd = average_pairwise_distance(cinn_out["pose_samples"], cfg.pose_weight)
        dual_apd = average_pairwise_distance(dual_out["pose_samples"], cfg.pose_weight)

        row = {
            "eval_idx": eval_idx,
            "frame_id": cinn_out["frame_id"],
            "n_samples": cfg.n_samples_per_pair,
            "cinn_apd": cinn_apd,
            "dualhuman_apd": dual_apd,
            "cinn_mean_log_prob": cinn_out["log_prob"].mean().item(),
        }
        rows.append(row)

        print(
            f"[{eval_idx+1:02d}/{len(samples):02d}] {row['frame_id']} | "
            f"cINN APD={cinn_apd:.4f} | DualHuman APD={dual_apd:.4f}"
        )

    # 5. Per-pair CSV
    per_pair_csv = os.path.join(cfg.output_dir, "goal1_dualhuman_vs_cinn.csv")
    write_csv(per_pair_csv, list(rows[0].keys()), rows)

    # 6. Summary CSV
    mean_cinn          = sum(r["cinn_apd"]           for r in rows) / len(rows)
    mean_dual          = sum(r["dualhuman_apd"]       for r in rows) / len(rows)
    mean_cinn_log_prob = sum(r["cinn_mean_log_prob"]  for r in rows) / len(rows)

    summary_csv = os.path.join(cfg.output_dir, "goal1_dualhuman_vs_cinn_summary.csv")
    write_csv(
        summary_csv,
        ["method", "mean_apd", "mean_log_prob", "n_pairs", "n_samples_per_pair"],
        [
            {"method": "cinn",      "mean_apd": mean_cinn, "mean_log_prob": mean_cinn_log_prob,
             "n_pairs": len(rows),  "n_samples_per_pair": cfg.n_samples_per_pair},
            {"method": "dualhuman", "mean_apd": mean_dual, "mean_log_prob": "",
             "n_pairs": len(rows),  "n_samples_per_pair": cfg.n_samples_per_pair},
        ],
    )

    print(f"\nMean cINN APD:      {mean_cinn:.4f}")
    print(f"Mean DualHuman APD: {mean_dual:.4f}")
    print(f"Saved results to:   {cfg.output_dir}")

    return {"per_pair_csv": per_pair_csv, "summary_csv": summary_csv, "rows": rows}


def main():
    cfg = EvalConfig()
    evaluate_diversity(cfg)


if __name__ == "__main__":
    main()