import os
import sys
from pathlib import Path
import torch
from torch.utils.data import random_split

# Make both project root and src importable when launched directly via debugger.
_THIS_FILE = Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[3]
_PROJECT_ROOT = _THIS_FILE.parents[4]
for _p in (str(_PROJECT_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from data_loader.InterX_Dataloader import build_interx_splits
from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel

from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix, rotation_6d_to_matrix
from evaluation.utils import load_dualhuman_model
from src.utils.utils import export_single_pair_obj
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from train.CINN.cinn_pose_only_module import CINNPoseOnlyModule
from train.DualHuman.dualhuman_module import DualHumanModule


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
    test_n  = int(test_ratio * n)
    val_n   = int(val_ratio * n)
    train_n = n - test_n - val_n

    g = torch.Generator().manual_seed(seed)
    _, _, test_ds = random_split(ds, [train_n, val_n, test_n], generator=g)
    return ds, test_ds


def build_interx_test_dataset(
    interx_root,
    fps_downsample=4,
):
    """Build Inter-X test dataset using official split (fast: only loads test sequences, not full dataset)."""
    return build_interx_splits(interx_root=interx_root, fps_downsample=fps_downsample, split="test", return_full_ds=False)


def rotation_matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """
    Returns axis-angle [B, 3] or [3].
    """
    squeeze = R.dim() == 2
    if squeeze:
        R = R.unsqueeze(0)  # [1, 3, 3]

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]          # [B]
    angle = torch.acos(((trace - 1) / 2).clamp(-1, 1))     # [B]

    # Skew-symmetric part gives axis direction
    ax = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1)                                               # [B, 3]

    # Safe normalisation: avoid div-by-zero for near-identity rotations
    sin_angle = angle.sin().unsqueeze(-1).clamp(min=1e-7)   # [B, 1]
    axis = ax / (2 * sin_angle)                              # [B, 3]

    aa = axis * angle.unsqueeze(-1)                          # [B, 3]

    # Near-zero: return zero vector
    near_zero = angle.abs() < 1e-6
    aa[near_zero] = 0.0

    return aa.squeeze(0) if squeeze else aa


def relative_to_world(
    trans_A: torch.Tensor,   # [B, 3]
    rot_A_mat: torch.Tensor, # [B, 3, 3]
    d_rel: torch.Tensor,     # [B, N, 3]
    R_rel: torch.Tensor,     # [B, N, 3, 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    trans_B = trans_A + rot_A @ d_rel
    rot_B   = rot_A @ R_rel
    Returns: trans_B_world [B, N, 3], rot_B_world [B, N, 3, 3]
    """
    B, N, _ = d_rel.shape
    rot_A_exp   = rot_A_mat.unsqueeze(1).expand(B, N, 3, 3)
    trans_A_exp = trans_A.unsqueeze(1).expand(B, N, 3)

    trans_B_world = trans_A_exp + torch.einsum("bnij,bnj->bni", rot_A_exp, d_rel)
    rot_B_world   = torch.einsum("bnij,bnjk->bnik", rot_A_exp, R_rel)
    return trans_B_world, rot_B_world


@torch.no_grad()
def sample_dualhuman_samples(
    dualhuman_model,
    pose_cond: torch.Tensor,
    n_samples: int,
    temperature: float,
):
    pose_samples = []
    d_rel_samples = []
    r_rel_samples = []
    for _ in range(n_samples):
        poseB, d_rel, r_rel_6d = dualhuman_model.sample_reaction(
            pose_cond,
            temperature=temperature,
        )
        pose_samples.append(poseB)
        d_rel_samples.append(d_rel)
        r_rel_samples.append(r_rel_6d)

    pose_samples = torch.cat(pose_samples, dim=0).unsqueeze(0)
    d_rel_samples = torch.cat(d_rel_samples, dim=0).unsqueeze(0)
    r_rel_6d_samples = torch.cat(r_rel_samples, dim=0).unsqueeze(0)
    R_rel_samples = rotation_6d_to_matrix(r_rel_6d_samples.reshape(-1, 6))
    R_rel_samples = R_rel_samples.reshape(1, n_samples, 3, 3)
    return pose_samples, d_rel_samples, R_rel_samples


def load_dualhuman_model_with_fallback(
    dualhuman_ckpt_path: str,
    vposer,
    device: str,
    hidden_dim: int,
    n_layers: int,
):
    """
    Try standard loader first. If checkpoint is from an older DualHuman layout,
    remap compatible keys and do a partial load so sampling can proceed.
    """
    try:
        return load_dualhuman_model(
            dualhuman_ckpt_path,
            vposer,
            device,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )
    except RuntimeError as e:
        print("[WARN] Standard DualHuman load failed; trying legacy-compatible fallback.")
        print(f"[WARN] {str(e).splitlines()[0]}")

    ckpt = torch.load(dualhuman_ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)

    # Minimal params needed for inference-only module init.
    pl_module = DualHumanModule(
        vposer=vposer,
        lr=1e-4,
        lambda_sym=1.0,
        lambda_prox=0.1,
        latentD=int(vposer.latentD),
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        prox_warmup_epochs=0,
        prox_detach_pred=False,
    )

    model_state = pl_module.state_dict()
    remapped_state = {}

    # Legacy checkpoints used prox_head layer index 4 as output [9],
    # while current architecture outputs at index 6.
    legacy_to_new = {
        "model.prox_head.4.weight": "model.prox_head.6.weight",
        "model.prox_head.4.bias": "model.prox_head.6.bias",
    }

    for key, value in state_dict.items():
        target_key = legacy_to_new.get(key, key)
        if target_key in model_state and model_state[target_key].shape == value.shape:
            remapped_state[target_key] = value

    missing, unexpected = pl_module.load_state_dict(remapped_state, strict=False)
    print(
        "[WARN] Loaded DualHuman in fallback mode: "
        f"{len(remapped_state)} matched keys, {len(missing)} missing, {len(unexpected)} unexpected."
    )
    return pl_module.model.to(device).eval()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    project_root = _PROJECT_ROOT.resolve()  # Ensure absolute path
    vposer_dir = project_root / "external" / "vposer" / "V02_05"
    smplx_npz = project_root / "external" / "smplx_repo" / "models" / "smplx" / "SMPLX_NEUTRAL.npz"
    hi4d_root = r"E:\TuDelft\Thesis\Hi4D"
    interx_root = str(project_root / "external" / "Inter-X-dataset")

    # Primary diagnostic target: verify Inter-X -> Inter-X first.
    dataset_source = "interx"  # options: "interx", "hi4d"
    
    
    
    # ckpt_path: str = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\src\train\output\trained_models\cinn_proxemics"
    #     r"\tr_go_upweighted_64_6_window-30_cinn_proxemics"
    #     r"\best-epoch=099-val/loss_total=-52.7389.ckpt"
    # )
    # ckpt_path: str = (
    #     r"C:\TU_Delft\Thesis\dmytro-2025\src\train\output\trained_models\cinn_proxemics\act-norm_perm_merge_ELU_64_6_window-30_cinn_proxemics/"
    #     r"best-epoch=067-val/loss_total=9.2877.ckpt"
    # )
    #ckpt_path: str = "C:\TU_Delft\Thesis\dmytro-2025\src/train\output/trained_models\cinn_proxemics/tr_go_upweighted_128_12_window-30_cinn_proxemics/best-epoch=041-val/loss_total=-54.7102.ckpt"
    # ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\src\train\output\trained_models\cinn_proxemics\tr_10_go_6_upweighted_128_12_window-30_cinn_proxemics\best-epoch=047-val/loss_total=-50.2934.ckpt"

    # Conditional base 
    #ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\base_prior_cond_64_6_window-30_cinn_proxemics\best-epoch=079-val/loss_total=5.1362.ckpt"

    # interx dataset (proxemics)
    ckpt_path_proxemics: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\interx_cond_128_8_window-30_cinn_proxemics\best-epoch=091-val/loss_total=-75.3491-v1.ckpt"
    # pose-only model (new)
    ckpt_path_pose_only: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_pose_only\pose_only_cond-linear_128_8_window-30_cinn\best-epoch=088-val/loss_total=-49.8258.ckpt"
    
    dualhuman_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\dualhuman\mse_act-norm_perm_merge_ELU_128_8_interx_dualhuman_fps-4\best-epoch=009-val/loss_total=2.0028.ckpt"
    #dualhuman_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\dualhuman\mse_act-norm_perm_merge_ELU_128_8_interx_dualhuman_fps-4\best-epoch=009-val/loss_total=2.0028.ckpt"


    # Trained with Augmentation
    #ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\aug_online_64_6_window-30_cinn_proxemics\best-epoch=080-val/loss_total=9.4367.ckpt"
    
    run_name = f"{dataset_source}_qual_images_for_paper"
    use_cond_encoder = True
    use_cond_base = "linear"  # options: none, linear, mlp
    temperature = 0.8
    n_layers = 8
    hidden_dim = 128
    use_custom_mu_from_gt = False  # Toggle: use GT pose B as custom_mu for sampling
    run_cinn_proxemics = True
    run_cinn_pose_only = True
    run_dualhuman = True
    
    out_vis_dir = project_root / "output" / "cinn_proxemic_samples" / run_name / str(temperature)
    out_vis_dir.mkdir(parents=True, exist_ok=True)  # Use Path.mkdir instead of os.makedirs
    print(f"Output directory: {out_vis_dir}")

    vp, _ = load_model(
        str(vposer_dir),
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device).eval()

    bm = BodyModel(bm_fname=str(smplx_npz), num_betas=10, num_expressions=None).to("cpu")

    if dataset_source == "interx":
        full_ds, test_ds = build_interx_test_dataset(interx_root=interx_root, fps_downsample=4)
    else:
        full_ds, test_ds = build_test_dataset(hi4d_root=hi4d_root, seed=13)

    # Sampling configuration
    n_random_samples = 20
    n_anchor_poses = 100  # Number of different person A poses to sample from
    fps_downsample = 4    # Downsample from 120fps to 30fps (same as training) to reduce redundancy
    

    reaction_model_prox = None
    reaction_model_pose = None

    if run_cinn_proxemics:
        pl_module_prox = CINNProxemicsModule.load_from_checkpoint(
            ckpt_path_proxemics,
            map_location=device,
            vposer=vp,
            latentD=int(vp.latentD),
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
            strict=False,
        )
        reaction_model_prox = pl_module_prox.model.to(device).eval()
        print("Loaded CINN proxemics from:", ckpt_path_proxemics)
        print("Loaded translation stats:", reaction_model_prox.trans_mean, reaction_model_prox.trans_std)
        print("Loaded rotation stats:", reaction_model_prox.rot6d_mean, reaction_model_prox.rot6d_std)
        if torch.allclose(reaction_model_prox.rot6d_mean, torch.zeros_like(reaction_model_prox.rot6d_mean)) and \
           torch.allclose(reaction_model_prox.rot6d_std, torch.ones_like(reaction_model_prox.rot6d_std)):
            print("[WARN] Loaded checkpoint uses default rotation stats (zeros/ones).")

    if run_cinn_pose_only:
        pl_module_pose = CINNPoseOnlyModule.load_from_checkpoint(
            ckpt_path_pose_only,
            map_location=device,
            vposer=vp,
            latentD=int(vp.latentD),
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
            strict=False,
        )
        reaction_model_pose = pl_module_pose.model.to(device).eval()
        print("Loaded CINN pose-only from:", ckpt_path_pose_only)

    if run_dualhuman:
        try:
            dualhuman_model = load_dualhuman_model_with_fallback(
                dualhuman_ckpt_path,
                vp,
                device,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
            )
            if reaction_model_prox is not None:
                dualhuman_model.set_proxemics_stats(
                    reaction_model_prox.trans_mean,
                    reaction_model_prox.trans_std,
                    reaction_model_prox.rot6d_mean,
                    reaction_model_prox.rot6d_std,
                )
            print("Loaded DualHuman model from:", dualhuman_ckpt_path)
        except Exception as e:
            print(f"[WARN] DualHuman disabled due to checkpoint incompatibility: {e}")
            dualhuman_model = None
    else:
        dualhuman_model = None

    if dataset_source == "interx":
        full_ds, test_ds = build_interx_test_dataset(interx_root=interx_root, fps_downsample=fps_downsample)
        dataset_len = len(test_ds)
        print(f"Test dataset size: {dataset_len} frames at {120//fps_downsample}fps (will load on-demand)")
        # Pre-compute indices for even distribution, but don't load frames yet
        sample_indices = [int(i * dataset_len / n_anchor_poses) for i in range(n_anchor_poses)]
        sample_items = None  # Will load on-demand in the loop
    else:
        frames_to_use = [
            #"pair37/handshake37/smplx_npz/000051.npz",
            "pair00/highfive00/smplx_npz/000105.npz",
        ]
        sample_items = [full_ds.load_sample(os.path.join(hi4d_root, frame_path)) for frame_path in frames_to_use]
        sample_indices = None

    print(f"\nStarting sampling: {len(sample_indices) if sample_indices else len(sample_items)} anchor poses × {n_random_samples} samples = {(len(sample_indices) if sample_indices else len(sample_items)) * n_random_samples} total outputs")

    gt_out_dir = out_vis_dir / "gt"
    cinn_prox_out_dir = out_vis_dir / "cinn_proxemics"
    cinn_pose_out_dir = out_vis_dir / "cinn_pose_only"
    dualhuman_out_dir = out_vis_dir / "dualhuman"

    gt_out_dir.mkdir(parents=True, exist_ok=True)
    cinn_prox_out_dir.mkdir(parents=True, exist_ok=True)
    cinn_pose_out_dir.mkdir(parents=True, exist_ok=True)
    dualhuman_out_dir.mkdir(parents=True, exist_ok=True)

    for anchor_idx in range(len(sample_indices) if sample_indices else len(sample_items)):
        # Load sample on-demand only when needed
        if dataset_source == "interx":
            smplx_pair = test_ds[sample_indices[anchor_idx]]
        else:
            smplx_pair = sample_items[anchor_idx]
        frame_id = smplx_pair.frame_id.replace("/", "_").replace("\\", "_")

        poseA_b  = smplx_pair.poseA.reshape(1, 21, 3).to(device)
        poseB_b  = smplx_pair.poseB.reshape(1, 21, 3)  # Keep on CPU for GT export
        goA_b    = smplx_pair.goA.reshape(1, 3).to(device)
        goB_b    = smplx_pair.goB.reshape(1, 3)  # Keep on CPU for GT export
        trA_b    = smplx_pair.trA.reshape(1, 3).to(device)
        trB_b    = smplx_pair.trB.reshape(1, 3)  # Keep on CPU for GT export
        betasA_b = smplx_pair.betasA.reshape(1, -1)[:, :10]  # Use only first 10 shape params (SMPL-X standard)
        betasB_b = smplx_pair.betasB.reshape(1, -1)[:, :10]  # Use only first 10 shape params (SMPL-X standard)

        rot_A_mat = axis_angle_to_matrix(goA_b)   # [1, 3, 3]

        # Export ground truth pair once per anchor.
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(), poseB=poseB_b,
            goA=goA_b.cpu(),     goB=goB_b,
            trA=trA_b.cpu(),     trB=trB_b,
            betasA=betasA_b,     betasB=betasB_b,
            out_dir=gt_out_dir,
            tag=f"{frame_id}/pose{anchor_idx:03d}_GT",
        )

        n_items = len(sample_indices) if dataset_source == "interx" else len(sample_items)
        print(f"[{anchor_idx+1:3d}/{n_items}] {frame_id}")

        if reaction_model_prox is not None:
            with torch.no_grad():
                custom_mu_prox = None
                if use_custom_mu_from_gt:
                    custom_mu_prox, gt_log_prob_prox = reaction_model_prox.forward_normalize(
                        poseA_b,
                        poseB_b.to(device),
                        trA_b,
                        rot_A_mat,
                        trB_b.to(device),
                        axis_angle_to_matrix(goB_b.to(device)),
                    )
                    print(f"  Prox custom mu from GT (log_prob={gt_log_prob_prox.item():.2f})")

                poseB_random_prox, d_rel_samples, R_rel_samples, log_prob_prox = \
                    reaction_model_prox.sample_reaction(
                        poseA_b,
                        trans_A=trA_b,
                        rot_A=rot_A_mat,
                        n_samples=n_random_samples,
                        temperature=temperature,
                        custom_mu=custom_mu_prox,
                    )

            poseB_random_prox = poseB_random_prox.cpu()
            d_rel_samples = d_rel_samples.cpu()
            R_rel_samples = R_rel_samples.cpu()
            log_prob_prox = log_prob_prox.cpu()

            print(f"  CINN prox d_rel mean: {d_rel_samples.squeeze(0).mean(0)}")
            print(f"  CINN prox log_prob:   [{log_prob_prox.min().item():.2f}, {log_prob_prox.max().item():.2f}]")

            trans_B_world_prox, rot_B_world_prox = relative_to_world(
                trA_b.cpu(), rot_A_mat.cpu(), d_rel_samples, R_rel_samples
            )

            for s in range(n_random_samples):
                poseB_s = poseB_random_prox[0, s].unsqueeze(0)
                trB_s = trans_B_world_prox[0, s].unsqueeze(0)
                goB_s = rotation_matrix_to_axis_angle(rot_B_world_prox[0, s]).unsqueeze(0)
                betasB_sample = betasA_b  # Keep same shape identity as person A for generated B.

                export_single_pair_obj(
                    bm=bm,
                    poseA=poseA_b.cpu(), poseB=poseB_s,
                    goA=goA_b.cpu(),     goB=goB_s,
                    trA=trA_b.cpu(),     trB=trB_s,
                    betasA=betasA_b,     betasB=betasB_sample,
                    out_dir=cinn_prox_out_dir,
                    tag=f"{frame_id}/pose{anchor_idx:03d}_cinnprox_sample{s:02d}_logp{log_prob_prox[0, s].item():.2f}",
                )

        if reaction_model_pose is not None:
            with torch.no_grad():
                custom_mu_pose = None
                if use_custom_mu_from_gt:
                    custom_mu_pose = reaction_model_pose.encode_pose(poseB_b.to(device))
                    print("  Pose-only custom mu from GT pose B")

                poseB_random_pose, log_prob_pose = reaction_model_pose.sample_reaction(
                    poseA_b,
                    n_samples=n_random_samples,
                    temperature=temperature,
                    custom_mu=custom_mu_pose,
                )

            poseB_random_pose = poseB_random_pose.cpu()
            log_prob_pose = log_prob_pose.cpu()

            print(f"  CINN pose-only log_prob: [{log_prob_pose.min().item():.2f}, {log_prob_pose.max().item():.2f}]")

            trans_B_world_pose = trB_b.cpu().unsqueeze(1).expand(1, n_random_samples, 3)
            rot_B_world_pose = axis_angle_to_matrix(goB_b.to(device)).cpu().unsqueeze(1).expand(1, n_random_samples, 3, 3)

            for s in range(n_random_samples):
                poseB_s = poseB_random_pose[0, s].unsqueeze(0)
                trB_s = trans_B_world_pose[0, s].unsqueeze(0)
                goB_s = rotation_matrix_to_axis_angle(rot_B_world_pose[0, s]).unsqueeze(0)
                betasB_sample = betasA_b

                export_single_pair_obj(
                    bm=bm,
                    poseA=poseA_b.cpu(), poseB=poseB_s,
                    goA=goA_b.cpu(),     goB=goB_s,
                    trA=trA_b.cpu(),     trB=trB_s,
                    betasA=betasA_b,     betasB=betasB_sample,
                    out_dir=cinn_pose_out_dir,
                    tag=f"{frame_id}/pose{anchor_idx:03d}_cinnpose_sample{s:02d}_logp{log_prob_pose[0, s].item():.2f}",
                )

        if dualhuman_model is not None:
            with torch.no_grad():
                dual_pose_samples, dual_d_rel_samples, dual_R_rel_samples = sample_dualhuman_samples(
                    dualhuman_model,
                    poseA_b,
                    n_samples=n_random_samples,
                    temperature=temperature,
                )

            dual_pose_samples = dual_pose_samples.cpu()
            dual_d_rel_samples = dual_d_rel_samples.cpu()
            dual_R_rel_samples = dual_R_rel_samples.cpu()

            dual_trans_B_world, dual_rot_B_world = relative_to_world(
                trA_b.cpu(), rot_A_mat.cpu(), dual_d_rel_samples, dual_R_rel_samples
            )

            print(f"  DualHuman pose samples: {dual_pose_samples.shape[1]} exported")

            for s in range(n_random_samples):
                poseB_s = dual_pose_samples[0, s].unsqueeze(0)
                trB_s = dual_trans_B_world[0, s].unsqueeze(0)
                goB_s = rotation_matrix_to_axis_angle(dual_rot_B_world[0, s]).unsqueeze(0)
                export_single_pair_obj(
                    bm=bm,
                    poseA=poseA_b.cpu(), poseB=poseB_s,
                    goA=goA_b.cpu(),     goB=goB_s,
                    trA=trA_b.cpu(),     trB=trB_s,
                    betasA=betasA_b,     betasB=betasB_b,
                    out_dir=dualhuman_out_dir,
                    tag=f"{frame_id}/pose{anchor_idx:03d}_dualhuman_sample{s:02d}",
                )

    print("Done.")


if __name__ == "__main__":
    main()
