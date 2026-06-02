import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# Ensure project root is on sys.path so imports like `src.*` work when running
# this script directly (e.g. via VSCode/debugpy). Insert project root before
# other entries so `src` becomes an importable top-level package.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
# Also ensure `src` is on sys.path so imports like `data_loader.*` (which live
# under src/data_loader) resolve when this script is executed directly.
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from src.evaluation.sampling_diversity.diversity import EvalConfig as DivConfig, evaluate_diversity
from src.evaluation.sampling_diversity.plausibility import EvalConfig as PlausConfig, evaluate_pose_kid


@dataclass
class SharedEvalConfig:
    dataset_source: str = "interx"  # options: "hi4d", "interx"

    hi4d_root: str = r"E://TUDelft/Thesis/Hi4D"
    interx_root: str = r"../external/Inter-X-dataset"
    interx_fps_downsample: int = 4

    vposer_dir: str = r"../external/vposer/V02_05"
    cinn_ckpt_path: str = (
        r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\cond_128_8_window-30_cinn_proxemics\best-epoch=043-val/loss_total=4.1037.ckpt"
    )
    dualhuman_ckpt_path: str = (
        r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\dualhuman\mse_act-norm_perm_merge_ELU_128_8_window-30_dualhuman\best-epoch=099-val/loss_total=1.1687.ckpt"
    )
    use_cond_encoder: bool = True
    use_cond_base: str = "linear"  # options: "none", "linear", "mlp"
    temperature: float = 0.5

    # Must match Hi4DDataModule exactly
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    split_seed: int = 13
    window_size: int = 30

    include_patterns: Tuple[str, ...] = ("smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = ()


def main():
    shared_cfg = SharedEvalConfig()

    div_cfg = DivConfig()
    div_results = evaluate_diversity(div_cfg, shared_cfg)

    plaus_cfg = PlausConfig()
    plaus_results = evaluate_pose_kid(plaus_cfg, shared_cfg)


    # 3) Build a shared table
    # Compute mean APDs from the diversity rows
    rows = div_results["rows"]
    mean_cinn_apd = sum(r["cinn_apd"] for r in rows) / len(rows) if rows else 0.0
    mean_dual_apd = sum(r["dualhuman_apd"] for r in rows) / len(rows) if rows else 0.0

    out_dir = plaus_cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)

    combined_csv = os.path.join(out_dir, "combined_plausibility_diversity_summary.csv")

    fieldnames = [
        "method",
        "kid_mean",
        "kid_std",
        "mean_apd",
        "n_pairs_kid",
        "n_pairs_apd",
        "R_kid",
        "n_samples_per_pair_apd",
    ]

    rows_out = [
        {
            "method": "cinn",
            "kid_mean": plaus_results["cinn_kid_mean"],
            "kid_std": plaus_results["cinn_kid_std"],
            "mean_apd": mean_cinn_apd,
            "n_pairs_kid": plaus_results["n_pairs"],
            "n_pairs_apd": div_cfg.n_pairs,
            # "R_kid": plaus_results["R"],
            "n_samples_per_pair_apd": div_cfg.n_samples_per_pair,
        },
        {
            "method": "dualhuman",
            "kid_mean": plaus_results["dual_kid_mean"],
            "kid_std": plaus_results["dual_kid_std"],
            "mean_apd": mean_dual_apd,
            "n_pairs_kid": plaus_results["n_pairs"],
            "n_pairs_apd": div_cfg.n_pairs,
            # "R_kid": plaus_results["R"],
            "n_samples_per_pair_apd": div_cfg.n_samples_per_pair,
        },
    ]

    with open(combined_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Saved combined summary to: {combined_csv}")


if __name__ == "__main__":
    main()