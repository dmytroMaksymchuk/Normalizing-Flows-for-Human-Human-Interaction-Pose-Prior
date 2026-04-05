import os
import csv
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import torch

from evaluation.sampling_diversity.sample import sample_with_cinn, sample_with_dualhuman_latent_gaussian
from evaluation.utils import build_test_dataset, load_vposer, load_my_model, load_dualhuman_model, unpack_sample, \
    to_batch_tensors, sample_random_test_indices

from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix


# =========================
# Config
# =========================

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



def average_pairwise_distance(
    pose_samples: torch.Tensor,    # [N, 21, 3]
    pose_weight: float = 1.0,
) -> float:
    N = pose_samples.shape[0]
    total = 0.0
    count = 0

    for i in range(N):
        for j in range(i + 1, N):
            pose_dist = torch.norm(pose_samples[i] - pose_samples[j], dim=-1).mean()
            dist = pose_weight * pose_dist
            total += dist.item()
            count += 1

    return total / max(count, 1)



def evaluate_goal1_dualhuman_vs_cinn(cfg: EvalConfig):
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

    vposer_cinn = load_vposer(cfg.vposer_dir, device)
    vposer_dual = load_vposer(cfg.vposer_dir, device)
    cinn_model = load_my_model(cfg.cinn_ckpt_path, vposer_cinn, device)
    dualhuman_model = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dual, device)

    chosen_indices = sample_random_test_indices(test_ds, cfg.n_pairs, cfg.eval_seed)

    rows = []

    for eval_idx, subset_idx in enumerate(chosen_indices):
        sample = test_ds[subset_idx]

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

        cinn_apd = average_pairwise_distance(
            pose_samples=cinn_out["pose_samples"],
            pose_weight=cfg.pose_weight,
        )

        dual_apd = average_pairwise_distance(
            pose_samples=dual_out["pose_samples"],
            pose_weight=cfg.pose_weight,
        )

        row = {
            "eval_idx": eval_idx,
            "dataset_idx": subset_idx,
            "frame_id": cinn_out["frame_id"],
            "n_samples": cfg.n_samples_per_pair,
            "cinn_apd": cinn_apd,
            "dualhuman_apd": dual_apd,
            "cinn_mean_log_prob": cinn_out["log_prob"].mean().item(),
        }
        rows.append(row)

        print(
            f"[{eval_idx+1:02d}/{len(chosen_indices):02d}] {row['frame_id']} | "
            f"cINN APD={cinn_apd:.4f} | DualHuman APD={dual_apd:.4f}"
        )

    csv_path = os.path.join(cfg.output_dir, "goal1_dualhuman_vs_cinn.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    if rows:
        mean_cinn = sum(r["cinn_apd"] for r in rows) / len(rows)
        mean_dual = sum(r["dualhuman_apd"] for r in rows) / len(rows)

        with open(os.path.join(cfg.output_dir, "summary.txt"), "w") as f:
            f.write(f"n_pairs: {len(rows)}\n")
            f.write(f"n_samples_per_pair: {cfg.n_samples_per_pair}\n")
            f.write(f"mean_cinn_apd: {mean_cinn:.6f}\n")
            f.write(f"mean_dualhuman_apd: {mean_dual:.6f}\n")

        print(f"\nMean cINN APD: {mean_cinn:.4f}")
        print(f"Mean DualHuman APD: {mean_dual:.4f}")

    summary_csv_path = None

    if rows:
        mean_cinn = sum(r["cinn_apd"] for r in rows) / len(rows)
        mean_dual = sum(r["dualhuman_apd"] for r in rows) / len(rows)
        mean_cinn_log_prob = sum(r["cinn_mean_log_prob"] for r in rows) / len(rows)

        summary_csv_path = os.path.join(
            cfg.output_dir, "goal1_dualhuman_vs_cinn_summary.csv"
        )

        summary_rows = [
            {
                "method": "cinn",
                "mean_apd": mean_cinn,
                "mean_log_prob": mean_cinn_log_prob,
                "n_pairs": len(rows),
                "n_samples_per_pair": cfg.n_samples_per_pair,
            },
            {
                "method": "dualhuman",
                "mean_apd": mean_dual,
                "mean_log_prob": "",
                "n_pairs": len(rows),
                "n_samples_per_pair": cfg.n_samples_per_pair,
            },
        ]

        with open(summary_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "method",
                    "mean_apd",
                    "mean_log_prob",
                    "n_pairs",
                    "n_samples_per_pair",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\nSaved results to: {csv_path}")

    return {
        "per_pair_csv": csv_path,
        "summary_csv": summary_csv_path,
        "rows": rows,
    }

    print(f"\nSaved results to: {csv_path}")


def main():
    cfg = EvalConfig()
    evaluate_goal1_dualhuman_vs_cinn(cfg)


if __name__ == "__main__":
    main()
