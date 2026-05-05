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
from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel

from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix
from src.utils.utils import export_single_pair_obj
from train.CINN.cinn_proxemics_module import CINNProxemicsModule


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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    project_root = _PROJECT_ROOT
    vposer_dir = project_root / "external" / "vposer" / "V02_05"
    smplx_npz = project_root / "external" / "smplx_repo" / "models" / "smplx" / "SMPLX_NEUTRAL.npz"
    hi4d_root   = r"E:\TuDelft\Thesis\Hi4D"
    
    
    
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
    ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\base_prior_cond_64_6_window-30_cinn_proxemics\best-epoch=079-val/loss_total=5.1362.ckpt"

    # Trained with Augmentation
    #ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\aug_online_64_6_window-30_cinn_proxemics\best-epoch=080-val/loss_total=9.4367.ckpt"
    
    run_name = "cond_base_64_6_window-30_cinn_proxemics_samples"
    use_cond_encoder = True
    use_cond_base = True
    temperature = 0.2
    
    out_vis_dir = project_root / "output" / "cinn_proxemic_samples" / run_name / str(temperature)
    os.makedirs(out_vis_dir, exist_ok=True)

    vp, _ = load_model(
        str(vposer_dir),
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device).eval()

    bm = BodyModel(bm_fname=str(smplx_npz), num_betas=16, num_expressions=None).to("cpu")

    full_ds, test_ds = build_test_dataset(hi4d_root=hi4d_root, seed=13)

    n_random_samples = 30
    

    pl_module = CINNProxemicsModule.load_from_checkpoint(
        ckpt_path,
        map_location=device,
        strict=False,
        vposer=vp,
        latentD=int(vp.latentD),
        n_layers=6,
        hidden_dim=64,
        use_cond_encoder=use_cond_encoder,
        use_cond_base=use_cond_base,
    )
    reaction_model = pl_module.model.to(device).eval()
    print("Loaded model from:", ckpt_path)

    frames_to_use = [
        "pair37/handshake37/smplx_npz/000051.npz",
    ]

    for frame_path in frames_to_use:
        smplx_pair = full_ds.load_sample(os.path.join(hi4d_root, frame_path))
        frame_id = smplx_pair.frame_id.replace("/", "_").replace("\\", "_")

        poseA_b  = smplx_pair.poseA.reshape(1, 21, 3).to(device)
        poseB_b  = smplx_pair.poseB.reshape(1, 21, 3).to(device)
        goA_b    = smplx_pair.goA.reshape(1, 3).to(device)
        goB_b    = smplx_pair.goB.reshape(1, 3).to(device)
        trA_b    = smplx_pair.trA.reshape(1, 3).to(device)
        trB_b    = smplx_pair.trB.reshape(1, 3).to(device)
        betasA_b = smplx_pair.betasA.reshape(1, -1)
        betasB_b = smplx_pair.betasB.reshape(1, -1)

        rot_A_mat = axis_angle_to_matrix(goA_b)   # [1, 3, 3]
        rot_B_mat = axis_angle_to_matrix(goB_b)   # [1, 3, 3]

        with torch.no_grad():
            z_A = reaction_model.encode_pose(poseA_b)   # [1, latentD]
            z_B = reaction_model.encode_pose(poseB_b)   # [1, latentD]

            d_rel_gt, r_rel_6d_gt = reaction_model.compute_relative_transform(
                trA_b, rot_A_mat, trB_b, rot_B_mat
            )
            print(f"\n[Reconstruction Test] {frame_id}")
            print(f"  d_rel GT              : {d_rel_gt.cpu()}")

            # Round-trip: encode → decode through flow 
            target = reaction_model._pack(z_B, d_rel_gt, r_rel_6d_gt)  # [1, joint_dim]
            z_base, log_det_fwd = reaction_model.flow.forward(target, c=z_A)
            x_recon, log_det_inv = reaction_model.flow.inverse(z_base, c=z_A)
            _, d_rel_recon, _ = reaction_model._unpack(x_recon)
            
            # Find probability of z_base under normal distribution conditioned on z_A
            z_prob = reaction_model.flow._log_prob_cond_base(z_base, reaction_model.flow._cond_features(z_A))
            
            print(f"  log p(z_base|z_A)     : {z_prob.item():.4f}")
            print(f"  log_det forward       : {log_det_fwd.item():.4f}")
            print(f" Total log prob (z_base) : {z_prob.item() + log_det_fwd.item():.4f}")

        # Ground truth
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(), poseB=poseB_b.cpu(),
            goA=goA_b.cpu(),     goB=goB_b.cpu(),
            trA=trA_b.cpu(),     trB=trB_b.cpu(),
            betasA=betasA_b,     betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/GT_frame",
        )

        # VPoser encode→decode reconstruction 
        with torch.no_grad():
            poseB_decoded = vp.decode(vp.encode(poseB_b).mean)["pose_body"]

        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(), poseB=poseB_decoded.cpu(),
            goA=goA_b.cpu(),     goB=goB_b.cpu(),
            trA=trA_b.cpu(),     trB=trB_b.cpu(),
            betasA=betasA_b,     betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/VPoser_decoded",
        )

        # Diverse proxemics-aware samples 
        with torch.no_grad():
            poseB_random, d_rel_samples, R_rel_samples, log_prob = \
                reaction_model.sample_reaction(
                    poseA_b,
                    trans_A=trA_b,
                    rot_A=rot_A_mat,
                    n_samples=n_random_samples,
                    temperature=temperature,
                    custom_mu=z_base,                    
                )

        poseB_random  = poseB_random.cpu()
        d_rel_samples = d_rel_samples.cpu()
        R_rel_samples = R_rel_samples.cpu()
        log_prob      = log_prob.cpu()

        print(f"\n[Sampling Stats] {frame_id}")
        print(f"  d_rel_samples mean : {d_rel_samples.squeeze(0).mean(0)}")
        print(f"  d_rel_samples std  : {d_rel_samples.squeeze(0).std(0)}")
        print(f"  log_prob range     : [{log_prob.min().item():.2f}, {log_prob.max().item():.2f}]")

        trans_B_world, rot_B_world = relative_to_world(
            trA_b.cpu(), rot_A_mat.cpu(), d_rel_samples, R_rel_samples
        )

        for s in range(n_random_samples):
            poseB_s = poseB_random[0, s].unsqueeze(0)
            trB_s   = trans_B_world[0, s].unsqueeze(0)
            goB_s   = rotation_matrix_to_axis_angle(
                rot_B_world[0, s]
            ).unsqueeze(0)

            export_single_pair_obj(
                bm=bm,
                poseA=poseA_b.cpu(), poseB=poseB_s,
                goA=goA_b.cpu(),     goB=goB_s,
                trA=trA_b.cpu(),     trB=trB_s,
                betasA=betasA_b,     betasB=betasB_b,
                out_dir=out_vis_dir,
                tag=f"{frame_id}/sample{s:02d}_logp{log_prob[0, s].item():.2f}",
            )

        print(f"Processed: {frame_id} | {n_random_samples} samples → {out_vis_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
