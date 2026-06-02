import argparse
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

# Ensure project imports work when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from external.human_body_prior.body_model.body_model import BodyModel
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.tools.model_loader import load_model
from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix
from src.utils.utils import export_single_pair_obj
from src.evaluation.utils import write_csv
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from evaluation.utils import (
    load_my_model,
    load_dualhuman_model,
    load_vposer,
    build_windowed_test_split,
    unpack_sample,
)


@dataclass
class EvalConfig:
    hi4d_root: str = r"E://TUDelft/Thesis/Hi4D"
    vposer_dir: str = r"./external/vposer/V02_05"
    smplx_npz_path: str = r"./external/smplx_models/smplx/SMPLX_NEUTRAL.npz"

    cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\interx_cond_128_8_window-30_cinn_proxemics\best-epoch=091-val/loss_total=-75.3491-v1.ckpt"
    # cinn_ckpt_path:      str   = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\mlp-base-cond_128_8_window-30_cinn_proxemics\best-epoch=036-val/loss_total=4.2754.ckpt"
    # )
    # cinn_ckpt_path:      str   = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\cond_128_8_window-30_cinn_proxemics\best-epoch=043-val/loss_total=4.1037.ckpt"
    # )
    # cinn_ckpt_path:      str   = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\no-tanh_cond_128_8_window-30_cinn_proxemics\best-epoch=043-val/loss_total=5.2054.ckpt"
    # )
    # cinn_ckpt_path:      str   = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\no-tanh_cond_256_8_window-30_cinn_proxemics\best-epoch=031-val/loss_total=3.5569.ckpt"
    # )
    
    
    hidden_dim: int = 128
    n_layers: int = 8
    use_cond_encoder: bool = True
    use_cond_base: bool = "mlp"  # options: none, linear, mlp
    
    dualhuman_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\dualhuman\mse_act-norm_perm_merge_ELU_128_8_window-30_dualhuman\best-epoch=099-val/loss_total=1.1687.ckpt"

    eval_seed: int = 1234
    split_seed: int = 13
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    window_size: int = 30
    
    n_samples_per_model: int = 8
    temperature: float = 0.5

    output_dir: str = r"./output/goal1_qualitative_cinn"

    include_patterns: Tuple[str, ...] = ("smplx_npz/*.npz",)
    exclude_patterns: Tuple[str, ...] = ()


def rotation_matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to axis-angle representation.
    Returns axis-angle [B, 3] or [3].
    """
    squeeze = R.dim() == 2
    if squeeze:
        R = R.unsqueeze(0)  # [1, 3, 3]

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]  # [B]
    angle = torch.acos(((trace - 1) / 2).clamp(-1, 1))  # [B]

    ax = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1)  # [B, 3]

    sin_angle = angle.sin().unsqueeze(-1).clamp(min=1e-7)  # [B, 1]
    axis = ax / (2 * sin_angle)  # [B, 3]
    aa = axis * angle.unsqueeze(-1)  # [B, 3]

    near_zero = angle.abs() < 1e-6
    aa[near_zero] = 0.0

    return aa.squeeze(0) if squeeze else aa


def relative_to_world(
    trans_A: torch.Tensor,  # [B, 3]
    rot_A_mat: torch.Tensor,  # [B, 3, 3]
    d_rel: torch.Tensor,  # [B, N, 3]
    R_rel: torch.Tensor,  # [B, N, 3, 3]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert relative transforms to world coordinates.
    trans_B = trans_A + rot_A @ d_rel
    rot_B   = rot_A @ R_rel
    Returns: trans_B_world [B, N, 3], rot_B_world [B, N, 3, 3]
    """
    B, N, _ = d_rel.shape
    rot_A_exp = rot_A_mat.unsqueeze(1).expand(B, N, 3, 3)
    trans_A_exp = trans_A.unsqueeze(1).expand(B, N, 3)

    trans_B_world = trans_A_exp + torch.einsum("bnij,bnj->bni", rot_A_exp, d_rel)
    rot_B_world = torch.einsum("bnij,bnjk->bnik", rot_A_exp, R_rel)
    return trans_B_world, rot_B_world


def _sanitize_tag(text: str) -> str:
    return text.replace("/", "_").replace("\\", "_").replace(":", "_")


def _flip_sample(sample: Dict) -> Dict:
    """Swap A/B fields so we can sample and export the reverse direction."""
    flipped = dict(sample)
    flipped["poseA"] = sample["poseB"]
    flipped["poseB"] = sample["poseA"]
    flipped["goA"] = sample["goB"]
    flipped["goB"] = sample["goA"]
    flipped["trA"] = sample["trB"]
    flipped["trB"] = sample["trA"]
    flipped["betasA"] = sample["betasB"]
    flipped["betasB"] = sample["betasA"]
    flipped["frame_id"] = f'{sample["frame_id"]}_reverse'
    return flipped


def _select_frame(test_ds, frame_id: Optional[str] = None, frame_index: Optional[int] = None):
    flat_index = 0
    for window in test_ds.datasets:
        for frame_idx in range(len(window)):
            raw_sample = window[frame_idx]
            sample = unpack_sample(raw_sample)
            current_id = sample["frame_id"]
            if frame_id is not None and current_id != frame_id:
                flat_index += 1
                continue
            if frame_index is not None and flat_index != frame_index:
                flat_index += 1
                continue
            # Extract betas from raw sample if available
            if hasattr(raw_sample, "betasA"):
                sample["betasA"] = raw_sample.betasA
                sample["betasB"] = raw_sample.betasB
            return sample, flat_index
            flat_index += 1
    raise ValueError(
        f"Could not find frame_id={frame_id!r} frame_index={frame_index!r} in the test split."
    )


@torch.no_grad()
def _export_ground_truth_pair(
    bm: BodyModel,
    sample: Dict,
    out_dir: str,
) -> str:
    tag = _sanitize_tag(sample["frame_id"])
    export_single_pair_obj(
        bm=bm,
        poseA=sample["poseA"].unsqueeze(0),
        poseB=sample["poseB"].unsqueeze(0),
        goA=sample["goA"],
        goB=sample["goB"],
        trA=sample["trA"].unsqueeze(0),
        trB=sample["trB"].unsqueeze(0),
        betasA=sample["betasA"].unsqueeze(0),
        betasB=sample["betasB"].unsqueeze(0),
        out_dir=out_dir,
        tag=f"{tag}_gt",
    )
    return os.path.join(out_dir, f"{tag}_gt_pair.obj")


@torch.no_grad()
def _export_samples_for_model(
    bm: BodyModel,
    sample: Dict,
    pose_samples: torch.Tensor,
    trans_samples: torch.Tensor,
    rot_samples: torch.Tensor,
    log_prob: torch.Tensor,
    out_dir: str,
    model_name: str,
    direction: str,
) -> list[str]:
    """Export samples with log-probability in filename."""
    model_dir = Path(out_dir) / direction / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    tag_root = _sanitize_tag(sample["frame_id"])
    obj_paths: list[str] = []
    
    B = pose_samples.shape[0]
    N = pose_samples.shape[1]
    
    for sample_idx in range(N):
        logp_val = log_prob[0, sample_idx].item() if log_prob is not None else 0.0
        sample_tag = f"{tag_root}_{direction}_{model_name}_sample{sample_idx:02d}_logp{logp_val:.2f}"
        
        poseB_s = pose_samples[0, sample_idx].unsqueeze(0)
        trB_s = trans_samples[0, sample_idx].unsqueeze(0)
        goB_s = rotation_matrix_to_axis_angle(rot_samples[0, sample_idx]).unsqueeze(0)
        
        export_single_pair_obj(
            bm=bm,
            poseA=sample["poseA"].unsqueeze(0),
            poseB=poseB_s,
            goA=sample["goA"],
            goB=goB_s,
            trA=sample["trA"].unsqueeze(0),
            trB=trB_s,
            betasA=sample["betasA"].unsqueeze(0),
            betasB=sample["betasB"].unsqueeze(0),
            out_dir=model_dir,
            tag=sample_tag,
        )
        obj_paths.append(str(model_dir / f"{sample_tag}_pair.obj"))
    return obj_paths


def _sample_cinn_direction(
    model,
    sample: Dict,
    cfg: EvalConfig,
    device: str,
):
    pose_anchor = sample["poseA"].unsqueeze(0).to(device)
    trans_anchor = sample["trA"].unsqueeze(0).to(device)
    go_anchor = sample["goA"].reshape(1, 3).to(device)

    rot_anchor = axis_angle_to_matrix(go_anchor).squeeze(0)
    rot_anchor_exp = rot_anchor.unsqueeze(0)

    with torch.no_grad():
        pose_samples, d_rel, r_rel, log_prob = model.sample_reaction(
            pose_anchor,
            trans_A=trans_anchor,
            rot_A=rot_anchor_exp,
            n_samples=cfg.n_samples_per_model,
            temperature=cfg.temperature,
            custom_mu=None,
        )

    trans_samples, rot_samples = relative_to_world(trans_anchor, rot_anchor_exp, d_rel, r_rel)
    return pose_samples, trans_samples, rot_samples, log_prob


def _sample_dualhuman_direction(model, sample: Dict, cfg: EvalConfig, device: str):
    pose_anchor = sample["poseA"].unsqueeze(0).to(device)

    with torch.no_grad():
        dual_poses = []
        for _ in range(cfg.n_samples_per_model):
            dual_poses.append(model.sample_reaction(pose_anchor))

    pose_samples = torch.cat(dual_poses, dim=0).unsqueeze(0)
    trans_samples = sample["trB"].to(device).reshape(1, 1, 3).repeat(1, cfg.n_samples_per_model, 1)
    rot_samples = axis_angle_to_matrix(
        sample["goB"].to(device).reshape(1, 1, 3).repeat(1, cfg.n_samples_per_model, 1).reshape(-1, 3)
    ).reshape(1, cfg.n_samples_per_model, 3, 3)
    log_prob = None
    return pose_samples, trans_samples, rot_samples, log_prob


def evaluate_qualitative(
    cfg: EvalConfig,
    frame_id: Optional[str] = None,
    frame_index: Optional[int] = None,
) -> Dict:
    """Main evaluation function: select frame, sample from both models, export OBJs with log-probs."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(cfg.eval_seed)
    random.seed(cfg.eval_seed)

    # Build test split
    test_ds = build_windowed_test_split(
        hi4d_root=cfg.hi4d_root,
        test_ratio=cfg.test_ratio,
        val_ratio=cfg.val_ratio,
        split_seed=cfg.split_seed,
        window_size=cfg.window_size,
        include_patterns=cfg.include_patterns,
        exclude_patterns=cfg.exclude_patterns,
    )

    # Select frame
    selected_sample, selected_flat_index = _select_frame(
        test_ds,
        frame_id=frame_id,
        frame_index=frame_index,
    )
    print(f"Selected frame: {selected_sample['frame_id']} (flat index {selected_flat_index})")

    # Load models
    vposer_cinn = load_vposer(cfg.vposer_dir, device)
    vposer_dual = load_vposer(cfg.vposer_dir, device)
    cinn_model = load_my_model(cfg.cinn_ckpt_path, vposer_cinn, device, n_layers=cfg.n_layers, hidden_dim=cfg.hidden_dim, use_cond_encoder=cfg.use_cond_encoder, use_cond_base=cfg.use_cond_base)
    dualhuman_model = load_dualhuman_model(
        cfg.dualhuman_ckpt_path,
        vposer_dual,
        device,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
    )

    # Load body model
    bm = BodyModel(
        bm_fname=cfg.smplx_npz_path,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    out_dir = Path(cfg.output_dir) / _sanitize_tag(selected_sample["frame_id"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export ground truth
    gt_path = _export_ground_truth_pair(bm, selected_sample, str(out_dir))
    print(f"Saved GT pair: {gt_path}")

    directions = {
        "A_to_B": selected_sample,
        "B_to_A": _flip_sample(selected_sample),
    }

    results = {}
    for direction, direction_sample in directions.items():
        print(f"\nSampling {cfg.n_samples_per_model} samples for {direction}..." )

        cinn_pose, cinn_trans, cinn_rot, cinn_log_prob = _sample_cinn_direction(
            cinn_model,
            direction_sample,
            cfg,
            device,
        )
        cinn_paths = _export_samples_for_model(
            bm=bm,
            sample=direction_sample,
            pose_samples=cinn_pose,
            trans_samples=cinn_trans,
            rot_samples=cinn_rot,
            log_prob=cinn_log_prob,
            out_dir=str(out_dir),
            model_name="cinn",
            direction=direction,
        )

        dual_pose, dual_trans, dual_rot, dual_log_prob = _sample_dualhuman_direction(
            dualhuman_model,
            direction_sample,
            cfg,
            device,
        )
        dual_paths = _export_samples_for_model(
            bm=bm,
            sample=direction_sample,
            pose_samples=dual_pose,
            trans_samples=dual_trans,
            rot_samples=dual_rot,
            log_prob=dual_log_prob,
            out_dir=str(out_dir),
            model_name="dualhuman",
            direction=direction,
        )

        results[direction] = {
            "cinn_paths": cinn_paths,
            "dualhuman_paths": dual_paths,
        }

    # Write manifest
    manifest_rows = []
    for direction, direction_result in results.items():
        for path in direction_result["cinn_paths"]:
            manifest_rows.append({"direction": direction, "model": "cinn", "obj_path": path})
        for path in direction_result["dualhuman_paths"]:
            manifest_rows.append({"direction": direction, "model": "dualhuman", "obj_path": path})

    manifest_csv = str(out_dir / "qualitative_manifest.csv")
    write_csv(manifest_csv, ["direction", "model", "obj_path"], manifest_rows)

    total_cinn = sum(len(v["cinn_paths"]) for v in results.values())
    total_dual = sum(len(v["dualhuman_paths"]) for v in results.values())
    print(f"\nSaved cINN samples:      {total_cinn}")
    print(f"Saved DualHuman samples: {total_dual}")
    print(f"Manifest: {manifest_csv}")

    return {
        "frame_id": selected_sample["frame_id"],
        "flat_index": selected_flat_index,
        "gt_path": gt_path,
        "results": results,
        "manifest_csv": manifest_csv,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export qualitative OBJ samples for one selected HI4D frame.")
    parser.add_argument("--frame-id", type=str, default=None, help="Exact frame_id to export, e.g. pair01/action01/000123")
    parser.add_argument("--frame-index", type=int, default=None, help="Flat index within the windowed test split")
    parser.add_argument("--n-samples", type=int, default=8, help="Number of samples to export per model")
    parser.add_argument("--output-dir", type=str, default=EvalConfig.output_dir, help="Directory for qualitative outputs")
    parser.add_argument("--hi4d-root", type=str, default=EvalConfig.hi4d_root)
    parser.add_argument("--vposer-dir", type=str, default=EvalConfig.vposer_dir)
    parser.add_argument("--smplx-npz-path", type=str, default=EvalConfig.smplx_npz_path)
    parser.add_argument("--cinn-ckpt-path", type=str, default=EvalConfig.cinn_ckpt_path)
    parser.add_argument("--dualhuman-ckpt-path", type=str, default=EvalConfig.dualhuman_ckpt_path)
    parser.add_argument("--eval-seed", type=int, default=EvalConfig.eval_seed)
    parser.add_argument("--split-seed", type=int, default=EvalConfig.split_seed)
    parser.add_argument("--test-ratio", type=float, default=EvalConfig.test_ratio)
    parser.add_argument("--val-ratio", type=float, default=EvalConfig.val_ratio)
    parser.add_argument("--window-size", type=int, default=EvalConfig.window_size)
    parser.add_argument("--temperature", type=float, default=EvalConfig.temperature, help="Sampling temperature for both models")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = EvalConfig(
        hi4d_root=args.hi4d_root,
        vposer_dir=args.vposer_dir,
        smplx_npz_path=args.smplx_npz_path,
        cinn_ckpt_path=args.cinn_ckpt_path,
        dualhuman_ckpt_path=args.dualhuman_ckpt_path,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        window_size=args.window_size,
        eval_seed=args.eval_seed,
        n_samples_per_model=args.n_samples,
        output_dir=args.output_dir,
        temperature=args.temperature,
    )
    evaluate_qualitative(cfg, frame_id=args.frame_id, frame_index=args.frame_index)


if __name__ == "__main__":
    main()
