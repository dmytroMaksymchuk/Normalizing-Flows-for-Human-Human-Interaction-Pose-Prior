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
    plot_mismatch_roc_curves,
    plot_per_noise_roc_curves,
    plot_all_noise_levels_roc_curves,
    plot_mismatch_histograms,
    plot_per_noise_histograms,
    plot_metrics_vs_noise,
)
from data_loader.InterX_Dataloader import build_interx_splits
from evaluation.plausability_score.get_plausibility_score import (
    cinn_plausability_one_frame,
    cinn_plausability_diagnostics_one_frame,
    dualhuman_plausability_one_frame,
)
from evaluation.utils import (
    load_vposer, load_my_model, load_dualhuman_model, make_noisy_variant,
)
from utils.config import load_config
from utils.utils import write_obj_combined, write_obj, export_single_pair_obj
from external.human_body_prior.body_model.body_model import BodyModel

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
    interx_root: str = r"../../../external/Inter-X-dataset"
    vposer_dir: str = r"../../../external/vposer/V02_05"
    smplx_npz_path: str = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    # cinn_ckpt_path: str = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\cond_128_8_window-30_cinn_proxemics\best-epoch=043-val/loss_total=4.1037.ckpt"
    # )
    cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\interx_cond_128_8_window-30_cinn_proxemics\best-epoch=091-val/loss_total=-75.3491-v1.ckpt"

    dualhuman_ckpt_path: str = (
        r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\dualhuman\mse_act-norm_perm_merge_ELU_128_8_interx_dualhuman_fps-4\best-epoch=022-val/loss_total=0.3559.ckpt"
    )
    output_dir: str = r"../../output/goal2_easy_dualhuman_vs_mymodel"

    test_ratio: float  = 0.1
    val_ratio: float   = 0.1
    split_seed: int    = 13
    window_size: int   = 30

    eval_seed: int        = 87
    n_positive_pairs: int = 100
    dataset_source: str = "interx"  # options: "hi4d", "interx"
    interx_fps_downsample: int = 4
    use_cond_base: str = "linear"  # options: "none", "linear", "mlp"

    pose_noise_sigmas:  List[float] = field(default_factory=lambda: [0.10])
    trans_noise_sigmas: List[float] = field(default_factory=lambda: [0.00])
    rot_noise_sigmas:   List[float] = field(default_factory=lambda: [0.00])
    recompute_proxemics_stats: bool = False

    include_patterns: Tuple[str, ...] = ("smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        config = load_config()
        script_dir = Path(__file__).resolve().parent

        self.hi4d_root = config.get("hi4d_root", self.hi4d_root)
        self.interx_root = config.get("interx_root", self.interx_root)
        self.vposer_dir = config.get("vposer_dir", self.vposer_dir)
        self.recompute_proxemics_stats = config.get("recompute_proxemics_stats", self.recompute_proxemics_stats)
        self.dataset_source = config.get("dataset_source", self.dataset_source)
        self.interx_fps_downsample = config.get("interx_fps_downsample", self.interx_fps_downsample)
        self.use_cond_base = config.get("use_cond_base", self.use_cond_base)
        # self.cinn_ckpt_path = config.get("cinn_ckpt_path", self.cinn_ckpt_path)
        # self.dualhuman_ckpt_path = config.get("dualhuman_ckpt_path", self.dualhuman_ckpt_path)

        self.hi4d_root = _resolve_relative_path(self.hi4d_root, script_dir)
        self.interx_root = _resolve_relative_path(self.interx_root, script_dir)
        self.vposer_dir = _resolve_relative_path(self.vposer_dir, script_dir)
        self.smplx_npz_path = _resolve_relative_path(self.smplx_npz_path, script_dir)
        #self.cinn_ckpt_path = _resolve_relative_path(self.cinn_ckpt_path, script_dir)
        #self.dualhuman_ckpt_path = _resolve_relative_path(self.dualhuman_ckpt_path, script_dir)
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
    if cfg.dataset_source.lower() == "interx":
        print("Using Inter-X test split for scoring.")
        _, test_ds = build_interx_splits(
            interx_root=cfg.interx_root,
            fps_downsample=cfg.interx_fps_downsample,
            split="test",
            return_full_ds=False,
        )
    else:
        print("Using Hi4D test split for scoring.")
        test_ds = build_windowed_test_split(
            hi4d_root=cfg.hi4d_root,
            test_ratio=cfg.test_ratio,
            val_ratio=cfg.val_ratio,
            split_seed=cfg.split_seed,
            window_size=cfg.window_size,
            include_patterns=cfg.include_patterns,
            exclude_patterns=cfg.exclude_patterns,
        )

    # Optionally recompute per-dataset (Hi4D) proxemics stats and set them on the model.
    if cfg.recompute_proxemics_stats:
        dataset_name = "Inter-X" if cfg.dataset_source.lower() == "interx" else "Hi4D"
        print(f"Recomputing {dataset_name} proxemics stats (translation + rotation 6D) from test split...")
        # compute stats over `test_ds` similarly to Hi4DDataModule.compute_proxemics_stats
        from torch.utils.data import DataLoader
        from train.CINN.hi4d_datamodule import smplx_interaction_collate_batch
        from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix, rotation_matrix_to_6d

        all_drel = []
        all_rrel6d = []
        loader = DataLoader(
            test_ds,
            batch_size=256,
            shuffle=False,
            num_workers=4,
            collate_fn=smplx_interaction_collate_batch,
        )
        with torch.no_grad():
            for batch in loader:
                trA = batch.trA.reshape(-1, 3).to(device)
                trB = batch.trB.reshape(-1, 3).to(device)
                goA = batch.goA.reshape(-1, 3).to(device)
                goB = batch.goB.reshape(-1, 3).to(device)
                rotA = axis_angle_to_matrix(goA)
                rotB = axis_angle_to_matrix(goB)
                d_rel = torch.bmm(rotA.transpose(1, 2), (trB - trA).unsqueeze(-1)).squeeze(-1)
                R_rel = torch.bmm(rotA.transpose(1, 2), rotB)
                r_rel_6d = rotation_matrix_to_6d(R_rel)
                all_drel.append(d_rel)
                all_rrel6d.append(r_rel_6d)

        all_drel = torch.cat(all_drel, dim=0)
        all_rrel6d = torch.cat(all_rrel6d, dim=0)
        trans_mean = all_drel.mean(dim=0).to(device)
        trans_std = all_drel.std(dim=0).to(device)
        rot6d_mean = all_rrel6d.mean(dim=0).to(device)
        rot6d_std = all_rrel6d.std(dim=0).to(device)
        print(f"[Eval] {dataset_name} proxemics stats computed | trans_mean={trans_mean} | trans_std={trans_std}")
        print(f"[Eval] {dataset_name} proxemics stats computed | rot6d_mean={rot6d_mean} | rot6d_std={rot6d_std}")

    # 2. Models
    vposer_cinn      = load_vposer(cfg.vposer_dir, device)
    vposer_dualhuman = load_vposer(cfg.vposer_dir, device)
    my_model         = load_my_model(
        cfg.cinn_ckpt_path,
        vposer_cinn,
        device,
        use_cond_encoder=True,
        use_cond_base=cfg.use_cond_base,
    )
    dualhuman_model  = load_dualhuman_model(cfg.dualhuman_ckpt_path, vposer_dualhuman, device)

    # Apply recomputed stats (if requested) onto the loaded model
    if cfg.recompute_proxemics_stats:
        # Print model's current stats vs computed dataset stats for comparison
        try:
            model_trans_mean = getattr(my_model, "trans_mean", None)
            model_trans_std = getattr(my_model, "trans_std", None)
            model_rot6d_mean = getattr(my_model, "rot6d_mean", None)
            model_rot6d_std = getattr(my_model, "rot6d_std", None)

            print("[Eval] CINN model proxemics stats (before applying Hi4D stats):")
            print(f"  model trans_mean={model_trans_mean}")
            print(f"  model trans_std ={model_trans_std}")
            print(f"  model rot6d_mean={model_rot6d_mean}")
            print(f"  model rot6d_std ={model_rot6d_std}")

            if getattr(my_model.flow, "base_head", None) is None:
                print("[WARN] This checkpoint is loaded without a conditional base head; z_base will only be compared to a zero-centered base.")

            dataset_name = "Inter-X" if cfg.dataset_source.lower() == "interx" else "Hi4D"
            print(f"[Eval] {dataset_name} dataset proxemics stats (recomputed):")
            print(f"  {dataset_name.lower()} trans_mean={trans_mean}")
            print(f"  {dataset_name.lower()} trans_std ={trans_std}")
            print(f"  {dataset_name.lower()} rot6d_mean={rot6d_mean}")
            print(f"  {dataset_name.lower()} rot6d_std ={rot6d_std}")

            my_model.set_proxemics_stats(trans_mean, trans_std, model_rot6d_mean, model_rot6d_std)
            
            print(f"[Eval] Applied {dataset_name} translation stats to CINN model.")
        except Exception as e:
            print(f"[WARN] Could not compare/apply proxemics stats to model: {e}")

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
    zbase_rows: List[Dict] = []

    for i, s_pos in enumerate(selected_samples):
        s_mis     = selected_samples[perm[i]]
        poseA     = s_pos["poseA"]
        poseB     = s_pos["poseB"]
        goA, goB  = s_pos["goA"], s_pos["goB"]
        trA, trB  = s_pos["trA"], s_pos["trB"]
        frame_id  = s_pos["frame_id"]
        mis_fid   = s_mis["frame_id"]

        with torch.no_grad():
            diag_pos = cinn_plausability_diagnostics_one_frame(my_model, poseA, poseB, trA, goA, trB, goB)
            my_pos  = float(diag_pos["log_prob"])
            dh_pos  = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, poseB))
            diag_mis = cinn_plausability_diagnostics_one_frame(my_model, poseA, s_mis["poseB"], trA, goA, s_mis["trB"], s_mis["goB"])
            my_mis  = float(diag_mis["log_prob"])
            dh_mis  = float(dualhuman_plausability_one_frame(dualhuman_model, poseA, s_mis["poseB"]))

        def _append_zbase_row(label: str, diag: dict):
            z_base = diag["z_base"]
            base_mu = diag["base_mu"]
            delta = diag["delta"]
            delta_std = diag["delta_std"]
            zbase_rows.append(dict(
                pair_id=i,
                frame_id=frame_id,
                other_frame_id=frame_id if label == "positive" else mis_fid,
                label=label,
                log_prob=float(diag["log_prob"]),
                z_base_norm=float(z_base.norm(dim=-1).mean().item()),
                z_base_abs_mean=float(z_base.abs().mean().item()),
                base_mu_norm=float(base_mu.norm(dim=-1).mean().item()),
                base_mu_abs_mean=float(base_mu.abs().mean().item()),
                delta_norm=float(delta.norm(dim=-1).mean().item()),
                delta_abs_mean=float(delta.abs().mean().item()),
                delta_std_norm=float(delta_std.norm(dim=-1).mean().item()),
                delta_std_abs_mean=float(delta_std.abs().mean().item()),
            ))

        _append_zbase_row("positive", diag_pos)
        _append_zbase_row("mismatch", diag_mis)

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
                    method=method,
                    noise_level=noise_level,
                    my_positive=my_pos,       my_mismatch=my_mis,    my_noisy=my_noisy,
                    dualhuman_positive=dh_pos, dualhuman_mismatch=dh_mis, dualhuman_noisy=dh_noisy,
                ))

    # 4b. Export mesh visualizations for top examples
    print("\nExporting mesh visualizations...")
    mesh_export_dir = os.path.join(cfg.output_dir, "mesh_examples")
    os.makedirs(mesh_export_dir, exist_ok=True)
    
    # Get top 10 positive and mismatch examples by CINN score
    my_model_rows = [r for r in paired_rows]
    my_model_rows_sorted_pos = sorted(my_model_rows, key=lambda x: x["my_positive"], reverse=True)
    my_model_rows_sorted_mis = sorted(my_model_rows, key=lambda x: x["my_mismatch"], reverse=True)
    
    top_positive_pairs = my_model_rows_sorted_pos[:min(10, len(my_model_rows_sorted_pos))]
    top_mismatch_pairs = my_model_rows_sorted_mis[:min(10, len(my_model_rows_sorted_mis))]
    
    bm = None
    try:
        print("Loading body model for visualization...")
        bm = BodyModel(
            bm_fname=cfg.smplx_npz_path,
            num_betas=16,
            num_expressions=None,
        ).to("cpu")
        print("Body model loaded successfully")
    except Exception as e:
        print(f"[WARN] Could not load body model for mesh export: {e}")
    
    if bm is not None:
        print(f"Exporting top {len(top_positive_pairs)} positive pairs...")
        for rank, row in enumerate(top_positive_pairs):
            try:
                pair_id = row["pair_id"]
                s_pos = selected_samples[pair_id]
                
                # Extract data and move to CPU
                poseA = s_pos["poseA"]
                poseB = s_pos["poseB"]
                trA = s_pos["trA"]
                trB = s_pos["trB"]
                goA = s_pos["goA"]
                goB = s_pos["goB"]
                
                # Create dummy betas if not present
                betasA = torch.zeros(1, 16, device="cpu")
                betasB = torch.zeros(1, 16, device="cpu")
                
                score_b = row["my_positive"]
                out_subdir = os.path.join(mesh_export_dir, f"positive_{rank:02d}")
                
                # Reshape for export function
                if poseA.dim() == 1:
                    poseA = poseA.unsqueeze(0)
                if poseB.dim() == 1:
                    poseB = poseB.unsqueeze(0)
                if trA.dim() == 1:
                    trA = trA.unsqueeze(0)
                if trB.dim() == 1:
                    trB = trB.unsqueeze(0)
                
                export_single_pair_obj(
                    bm=bm,
                    poseA=poseA.cpu(),
                    poseB=poseB.cpu(),
                    goA=goA.cpu(),
                    goB=goB.cpu(),
                    trA=trA.cpu(),
                    trB=trB.cpu(),
                    betasA=betasA,
                    betasB=betasB,
                    out_dir=out_subdir,
                    tag=f"positive_{rank:02d}_score{score_b:.4f}",
                )
                print(f"  Saved positive pair {rank}: {out_subdir}")
            except Exception as e:
                print(f"  [ERROR] Failed to export positive pair {rank}: {e}")
        
        print(f"Exporting top {len(top_mismatch_pairs)} mismatch pairs...")
        for rank, row in enumerate(top_mismatch_pairs):
            try:
                pair_id = row["pair_id"]
                s_pos = selected_samples[pair_id]
                s_mis = selected_samples[perm[pair_id]]
                
                poseA = s_pos["poseA"]
                poseB = s_mis["poseB"]
                trA = s_pos["trA"]
                trB = s_mis["trB"]
                goA = s_pos["goA"]
                goB = s_mis["goB"]
                
                betasA = torch.zeros(1, 16, device="cpu")
                betasB = torch.zeros(1, 16, device="cpu")
                
                score_b = row["my_mismatch"]
                out_subdir = os.path.join(mesh_export_dir, f"mismatch_{rank:02d}")
                
                # Reshape for export function
                if poseA.dim() == 1:
                    poseA = poseA.unsqueeze(0)
                if poseB.dim() == 1:
                    poseB = poseB.unsqueeze(0)
                if trA.dim() == 1:
                    trA = trA.unsqueeze(0)
                if trB.dim() == 1:
                    trB = trB.unsqueeze(0)
                
                export_single_pair_obj(
                    bm=bm,
                    poseA=poseA.cpu(),
                    poseB=poseB.cpu(),
                    goA=goA.cpu(),
                    goB=goB.cpu(),
                    trA=trA.cpu(),
                    trB=trB.cpu(),
                    betasA=betasA,
                    betasB=betasB,
                    out_dir=out_subdir,
                    tag=f"mismatch_{rank:02d}_score{score_b:.4f}",
                )
                print(f"  Saved mismatch pair {rank}: {out_subdir}")
            except Exception as e:
                print(f"  [ERROR] Failed to export mismatch pair {rank}: {e}")
        
        print(f"Mesh visualizations saved to: {mesh_export_dir}")
    else:
        print("[WARN] Skipping mesh export - body model not available")

    # 5. CSVs
    write_csv(os.path.join(cfg.output_dir, "raw_scores.csv"),
              ["pair_id", "frame_id", "other_frame_id", "method", "label", "score", "noise_level"],
              scores_rows)
    write_csv(os.path.join(cfg.output_dir, "paired_scores.csv"),
              ["pair_id", "frame_id", "mismatch_frame_id", "method", "noise_level",
               "my_positive", "my_mismatch", "my_noisy",
               "dualhuman_positive", "dualhuman_mismatch", "dualhuman_noisy"],
              paired_rows)

    # 5b. z_base diagnostics
    write_csv(os.path.join(cfg.output_dir, "z_base_diagnostics.csv"),
              ["pair_id", "frame_id", "other_frame_id", "label", "log_prob",
               "z_base_norm", "z_base_abs_mean", "base_mu_norm", "base_mu_abs_mean",
               "delta_norm", "delta_abs_mean", "delta_std_norm", "delta_std_abs_mean"],
              zbase_rows)

    zbase_summary_rows: List[Dict] = []
    for label in ["positive", "mismatch"]:
        rows = [r for r in zbase_rows if r["label"] == label]
        if not rows:
            continue
        def _mean(key: str):
            return sum(r[key] for r in rows) / len(rows)
        def _std(key: str):
            mean = _mean(key)
            return (sum((r[key] - mean) ** 2 for r in rows) / len(rows)) ** 0.5
        zbase_summary_rows.append(dict(
            label=label,
            n=len(rows),
            log_prob_mean=_mean("log_prob"),
            log_prob_std=_std("log_prob"),
            z_base_norm_mean=_mean("z_base_norm"),
            z_base_norm_std=_std("z_base_norm"),
            base_mu_norm_mean=_mean("base_mu_norm"),
            base_mu_norm_std=_std("base_mu_norm"),
            delta_norm_mean=_mean("delta_norm"),
            delta_norm_std=_std("delta_norm"),
            delta_std_norm_mean=_mean("delta_std_norm"),
            delta_std_norm_std=_std("delta_std_norm"),
        ))

    write_csv(os.path.join(cfg.output_dir, "z_base_summary.csv"),
              ["label", "n", "log_prob_mean", "log_prob_std",
               "z_base_norm_mean", "z_base_norm_std",
               "base_mu_norm_mean", "base_mu_norm_std",
               "delta_norm_mean", "delta_norm_std",
               "delta_std_norm_mean", "delta_std_norm_std"],
              zbase_summary_rows)

    print("z_base diagnostics summary:")
    for row in zbase_summary_rows:
        print(
            f"  {row['label']}: n={row['n']}, "
            f"log_prob={row['log_prob_mean']:.3f}±{row['log_prob_std']:.3f}, "
            f"|z_base|={row['z_base_norm_mean']:.3f}±{row['z_base_norm_std']:.3f}, "
            f"|mu|={row['base_mu_norm_mean']:.3f}±{row['base_mu_norm_std']:.3f}, "
            f"|z-mu|={row['delta_norm_mean']:.3f}±{row['delta_norm_std']:.3f}, "
            f"| (z-mu)/sigma |= {row['delta_std_norm_mean']:.3f}±{row['delta_std_norm_std']:.3f}"
        )

    def _pairwise_stats(rows: List[Dict], positive_key: str, negative_key: str) -> Dict[str, float]:
        if not rows:
            return {"pair_acc": 0.0, "mean_margin": 0.0}

        pair_count = len(rows)
        wins = 0
        margin_sum = 0.0
        for row in rows:
            positive_score = float(row[positive_key])
            negative_score = float(row[negative_key])
            wins += positive_score > negative_score
            margin_sum += positive_score - negative_score

        return {
            "pair_acc": wins / pair_count,
            "mean_margin": margin_sum / pair_count,
        }

    # 6. Summary
    summary_rows: List[Dict] = []
    for method in METHODS:
        pos = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "positive"]
        mis = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "mismatch"]
        noi = [x["score"] for x in scores_rows if x["method"] == method and x["label"] == "noisy"]
        method_pair_rows = [r for r in paired_rows if r["method"] == method]
        mismatch_pair_rows: Dict[int, Dict] = {}
        for row in method_pair_rows:
            mismatch_pair_rows.setdefault(row["pair_id"], row)
        summary_rows += [
            {
                "method": method,
                "task": "positive_vs_mismatch",
                **compute_binary_metrics(pos, mis),
                **_pairwise_stats(list(mismatch_pair_rows.values()), "my_positive", "my_mismatch"),
            },
            {
                "method": method,
                "task": "positive_vs_noisy_all",
                **compute_binary_metrics(pos, noi),
                **_pairwise_stats(method_pair_rows, "my_positive", "my_noisy"),
            },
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
            noise_pair_rows = [
                r for r in paired_rows
                if r["method"] == method and r["noise_level"] == noise_level
            ]
            per_noise_rows.append({
                "method": method,
                "noise_level": noise_level,
                **compute_binary_metrics(pos, neg),
                **_pairwise_stats(noise_pair_rows, "my_positive", "my_noisy"),
            })
    write_csv(os.path.join(cfg.output_dir, "per_noise_summary.csv"),
              ["method", "noise_level", "roc_auc", "average_precision", "pair_acc", "mean_margin", "pos_mean", "neg_mean"],
              per_noise_rows)

    # 8. Plots
    print("Generating plots...")
    plot_roc_curves(scores_rows, METHODS, os.path.join(cfg.output_dir, "roc_curves_combined.png"))
    plot_mismatch_roc_curves(scores_rows, METHODS, cfg.output_dir)
    plot_all_noise_levels_roc_curves(scores_rows, METHODS, cfg.output_dir)
    plot_per_noise_roc_curves(scores_rows, METHODS, cfg.output_dir)
    plot_mismatch_histograms(scores_rows, METHODS, cfg.output_dir)
    plot_per_noise_histograms(scores_rows, METHODS, cfg.output_dir)
    plot_metrics_vs_noise(scores_rows, per_noise_rows, METHODS, cfg.output_dir)
    print(f"All outputs saved to: {cfg.output_dir}")


def main():
    cfg = EvalConfig(
        pose_noise_sigmas=[0.001, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20],
        trans_noise_sigmas=[0.00],
        rot_noise_sigmas=[0.00],
    )
    run_eval(cfg)


if __name__ == "__main__":
    main()