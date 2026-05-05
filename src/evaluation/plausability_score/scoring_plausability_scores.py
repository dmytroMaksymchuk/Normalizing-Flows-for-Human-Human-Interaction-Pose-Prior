import os
import random
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

_THIS_FILE = Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[2]
_PROJECT_ROOT = _THIS_FILE.parents[3]
for _path in (str(_PROJECT_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluation.utils import (
    build_windowed_test_split,
    sample_window_indices,
    sample_frames_from_windows,
    make_derangement,
    compute_binary_metrics,
    write_csv,
    plot_roc_curves,
    plot_per_noise_roc_curves,
    plot_per_noise_histograms,
    plot_metrics_vs_noise,
)
from evaluation.plausability_score.get_plausibility_score import (
    cinn_plausability_one_frame,
    dualhuman_plausability_one_frame,
)
from evaluation.utils import (
    load_vposer, load_my_model, load_dualhuman_model, make_noisy_variant,
)
from utils.config import load_config

METHODS = ["my_model", "dualhuman"]


def _resolve_relative_path(path_value: str, base_dir: Path) -> str:
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    hi4d_root: str = r"E:/TUDelft/Thesis/Hi4D"
    vposer_dir: str = r"../../../external/vposer/V02_05"

    my_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\aug_online_64_6_window-30_cinn_proxemics\best-epoch=080-val/loss_total=9.4367.ckpt"

    dualhuman_ckpt_path: str = (
        r"../../train/output/trained_models/dualhuman/act-norm_perm_merge_ELU_64_6_window-30_dualhuman/"
        r"best-epoch=099-val/loss_total=86.4180.ckpt"
    )
    output_dir: str = r"../../output/goal2_easy_dualhuman_vs_mymodel"

    test_ratio: float  = 0.1
    val_ratio: float   = 0.1
    split_seed: int    = 13
    window_size: int   = 30

    eval_seed: int        = 87
    n_positive_pairs: int = 200

    pose_noise_sigmas:  List[float] = field(default_factory=lambda: [0.10])
    trans_noise_sigmas: List[float] = field(default_factory=lambda: [0.00])
    rot_noise_sigmas:   List[float] = field(default_factory=lambda: [0.00])

    include_patterns: Tuple[str, ...] = ("smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        config = load_config()
        script_dir = Path(__file__).resolve().parent

        self.hi4d_root = config.get("hi4d_root", self.hi4d_root)
        self.vposer_dir = config.get("vposer_dir", self.vposer_dir)
        self.my_ckpt_path = config.get("cinn_ckpt_path", self.my_ckpt_path)

        self.hi4d_root = _resolve_relative_path(self.hi4d_root, script_dir)
        self.vposer_dir = _resolve_relative_path(self.vposer_dir, script_dir)
        self.my_ckpt_path = _resolve_relative_path(self.my_ckpt_path, script_dir)
        self.dualhuman_ckpt_path = _resolve_relative_path(self.dualhuman_ckpt_path, script_dir)
        self.output_dir = _resolve_relative_path(self.output_dir, script_dir)


# ---------------------------------------------------------------------------
# Scoring loop
# ---------------------------------------------------------------------------

def run_eval(cfg: EvalConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    # 1. Test split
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
    vposer_cinn      = load_vposer(cfg.vposer_dir, device)
    vposer_dualhuman = load_vposer(cfg.vposer_dir, device)
    my_model         = load_my_model(cfg.my_ckpt_path, vposer_cinn, device)
    dualhuman_model  = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dualhuman, device)

    # 3. Sample
    window_indices   = sample_window_indices(test_ds, cfg.n_positive_pairs, cfg.eval_seed)
    perm             = make_derangement(cfg.n_positive_pairs, cfg.eval_seed + 1)
    selected_samples = sample_frames_from_windows(
        test_ds, window_indices, cfg.n_positive_pairs, cfg.eval_seed + 2, device
    )

    noise_combos = list(product(
        cfg.pose_noise_sigmas, cfg.trans_noise_sigmas, cfg.rot_noise_sigmas
    ))

    # 4. Score
    scores_rows: List[Dict] = []
    paired_rows: List[Dict] = []

    for i, s_pos in enumerate(selected_samples):
        s_mis     = selected_samples[perm[i]]
        poseA     = s_pos["poseA"]
        poseB     = s_pos["poseB"]
        goA, goB  = s_pos["goA"], s_pos["goB"]
        trA, trB  = s_pos["trA"], s_pos["trB"]
        frame_id  = s_pos["frame_id"]
        mis_fid   = s_mis["frame_id"]

        with torch.no_grad():
            my_pos  = float(cinn_plausability_one_frame(my_model, poseA, poseB, trA, goA, trB, goB))
            dh_pos  = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, poseB))
            my_mis  = float(cinn_plausability_one_frame(my_model, poseA, s_mis["poseB"], trA, goA, s_mis["trB"], s_mis["goB"]))
            dh_mis  = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, s_mis["poseB"]))

        for noise_idx, (pose_sigma, trans_sigma, rot_sigma) in enumerate(noise_combos):
            poseB_noisy, trB_noisy, goB_noisy = make_noisy_variant(
                poseB=poseB, trB=trB, goB=goB,
                pose_sigma=pose_sigma, trans_sigma=trans_sigma, rot_sigma=rot_sigma,
                seed=cfg.eval_seed + 1000 + i * 10 + noise_idx,
            )
            with torch.no_grad():
                my_noisy = float(cinn_plausability_one_frame(
                    my_model, poseA, poseB_noisy, trA, goA, trB_noisy, goB_noisy))
                dh_noisy = float(dualhuman_plausability_one_frame(
                    dualhuman_model, poseA, poseB_noisy))

            noise_level = f"{pose_sigma:.2f}"

            for method, pos_s, mis_s, noisy_s in [
                ("my_model",  my_pos, my_mis, my_noisy),
                ("dualhuman", dh_pos, dh_mis, dh_noisy),
            ]:
                scores_rows += [
                    dict(pair_id=i, frame_id=frame_id, other_frame_id=frame_id,
                         method=method, label="positive", score=pos_s,   noise_level="N/A"),
                    dict(pair_id=i, frame_id=frame_id, other_frame_id=mis_fid,
                         method=method, label="mismatch", score=mis_s,   noise_level="N/A"),
                    dict(pair_id=i, frame_id=frame_id, other_frame_id=frame_id,
                         method=method, label="noisy",    score=noisy_s, noise_level=noise_level),
                ]

            paired_rows.append(dict(
                pair_id=i, frame_id=frame_id, mismatch_frame_id=mis_fid,
                noise_level=noise_level,
                my_positive=my_pos,       my_mismatch=my_mis,    my_noisy=my_noisy,
                dualhuman_positive=dh_pos, dualhuman_mismatch=dh_mis, dualhuman_noisy=dh_noisy,
            ))

    # 5. CSVs
    write_csv(os.path.join(cfg.output_dir, "raw_scores.csv"),
              ["pair_id", "frame_id", "other_frame_id", "method", "label", "score", "noise_level"],
              scores_rows)
    write_csv(os.path.join(cfg.output_dir, "paired_scores.csv"),
              ["pair_id", "frame_id", "mismatch_frame_id", "noise_level",
               "my_positive", "my_mismatch", "my_noisy",
               "dualhuman_positive", "dualhuman_mismatch", "dualhuman_noisy"],
              paired_rows)

    # 6. Summary
    summary_rows: List[Dict] = []
    for method in METHODS:
        pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
        mis = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "mismatch"]
        noi = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "noisy"]
        summary_rows += [
            {"method": method, "task": "positive_vs_mismatch",  **compute_binary_metrics(pos, mis)},
            {"method": method, "task": "positive_vs_noisy_all", **compute_binary_metrics(pos, noi)},
        ]
    write_csv(os.path.join(cfg.output_dir, "summary.csv"),
              ["method", "task", "roc_auc", "average_precision", "pair_acc", "mean_margin", "pos_mean", "neg_mean"],
              summary_rows)

    # 7. Per-noise summary
    noise_levels   = sorted({x["noise_level"] for x in scores_rows if x["label"] == "noisy"})
    per_noise_rows = []
    for noise_level in noise_levels:
        for method in METHODS:
            pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
            neg = [x["score"] for x in scores_rows
                   if x["method"] == method and x["label"] == "noisy" and x["noise_level"] == noise_level]
            per_noise_rows.append({"method": method, "noise_level": noise_level,
                                   **compute_binary_metrics(pos, neg)})
    write_csv(os.path.join(cfg.output_dir, "per_noise_summary.csv"),
              ["method", "noise_level", "roc_auc", "average_precision", "pair_acc", "mean_margin", "pos_mean", "neg_mean"],
              per_noise_rows)

    # 8. Plots
    print("Generating plots...")
    plot_roc_curves(scores_rows, METHODS, os.path.join(cfg.output_dir, "roc_curves_combined.png"))
    plot_per_noise_roc_curves(scores_rows, METHODS, cfg.output_dir)
    plot_per_noise_histograms(scores_rows, METHODS, cfg.output_dir)
    plot_metrics_vs_noise(scores_rows, per_noise_rows, METHODS, cfg.output_dir)
    print(f"All outputs saved to: {cfg.output_dir}")


def main():
    cfg = EvalConfig(
        pose_noise_sigmas=[0.05, 0.10, 0.15, 0.20],
        trans_noise_sigmas=[0.00],
        rot_noise_sigmas=[0.00],
    )
    run_eval(cfg)


if __name__ == "__main__":
    main()