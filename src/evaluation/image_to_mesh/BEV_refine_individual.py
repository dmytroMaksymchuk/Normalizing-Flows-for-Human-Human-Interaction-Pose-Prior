import copy
import math
import os
import torch
from torch import optim

from human_body_prior.body_model.body_model import BodyModel
from evaluation.image_to_mesh.config_single import BEVRefineConfig
from evaluation.image_to_mesh.eval_losses import compute_pcc
from evaluation.image_to_mesh.utils import (
    load_npz_as_dict,
    save_metrics_csv,
)
from src.utils.utils import export_single_pair_obj
from evaluation.utils import load_vposer, load_my_model, to_batch_tensors

# Import new comparator
from src.evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator, \
    ReconstructionSource

def _rx180(device: torch.device) -> torch.Tensor:
    """SMPLX world → BEV camera space flip (mirrors get_refined_source)."""
    return torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                        dtype=torch.float32, device=device)


def _perspective_project_torch(
    joints_bev: torch.Tensor,
    H: int,
    W: int,
    fov_deg: float = 60.0,
) -> torch.Tensor:
    """
    Differentiable pinhole projection that matches projectpointsperspective.

    Args:
        joints_bev: (N, 3) – joints in BEV camera space (after rx180, zero cam_trans)
        H, W      : image height / width in pixels
        fov_deg   : horizontal FOV (60° = DEFAULT_FOV_DEG)

    Returns:
        (N, 2) pixel coordinates  [u (col), v (row)]
    """
    fx = (W / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    cx, cy = W / 2.0, H / 2.0

    x = joints_bev[:, 0]
    y = joints_bev[:, 1]
    z = joints_bev[:, 2].clamp(min=1e-4)   # avoid /0 for behind-camera joints

    u = fx * x / z + cx
    v = fx * y / z + cy
    return torch.stack([u, v], dim=-1)      # (N, 2)


def _smplx_joints_2d(bm, pose_body, root_orient, transl, betas,
                     H, W, num_joints=22, fov_deg=60.0):
    dev = pose_body.device
    out = bm(
        pose_body=pose_body.reshape(1, -1).to(dev),
        root_orient=root_orient.reshape(1, 3).to(dev),
        trans=transl.reshape(1, 3).to(dev),
        betas=betas.reshape(1, -1).to(dev),
    )
    joints_world = out.Jtr[0, :num_joints, :]
    joints_bev = (_rx180(dev) @ joints_world.T).T
    return _perspective_project_torch(joints_bev, H, W, fov_deg)


def denoise_pair_simultaneous(
        reaction_prior,
        vposer,
        comparator: BodyReconstructionComparator,
        device,
        pair: dict,
        lambda_data,
        lambda_prior,
        steps=100,
        lr=1e-2,
        lr_go=1e-3,
        lr_tr=1e-3,
        verbose_every=10,
        num_joints: int = 22,      # DEFAULT_NUM_JOINTS from comparator module
        fov_deg: float = 60.0,     # DEFAULT_FOV_DEG from comparator module
):
    reaction_prior.eval()
    vposer.eval()

    batch = to_batch_tensors(pair, device)
    poseA_org = batch["poseA"]
    poseB_org = batch["poseB"]

    with torch.no_grad():
        z_A = reaction_prior.encode_pose(poseA_org).clone().detach().requires_grad_(True)
        z_B = reaction_prior.encode_pose(poseB_org).clone().detach().requires_grad_(True)

    go_A = batch["goA"].clone().requires_grad_(True)
    go_B = batch["goB"].clone().requires_grad_(True)
    tr_A = batch["trA"].clone().requires_grad_(True)
    tr_B = batch["trB"].clone().requires_grad_(True)

    # ── 2-D joint projection targets from original BEV SMPLX fit ─────────────
    bm = copy.deepcopy(comparator.bm_smplx).to(device)

    H, W = comparator._image_hw()
    betas_A = batch["betasA"].to(device)                # (1, num_betas)
    betas_B = batch["betasB"].to(device)

    with torch.no_grad():
        joints2d_A_org = _smplx_joints_2d(
            bm, poseA_org, batch["goA"], batch["trA"],
            betas_A, H, W, num_joints, fov_deg)         # (num_joints, 2) – fixed target
        joints2d_B_org = _smplx_joints_2d(
            bm, poseB_org, batch["goB"], batch["trB"],
            betas_B, H, W, num_joints, fov_deg)         # (num_joints, 2) – fixed target

    opt = optim.Adam([
        {"params": [z_A, z_B], "lr": lr},
        {"params": [go_A, go_B], "lr": lr_go},
        {"params": [tr_A, tr_B], "lr": lr_tr},
    ])

    print(f"Refining pair... lambda_data={lambda_data}, lambda_prior={lambda_prior}")

    for it in range(steps):
        opt.zero_grad()

        poseA_hat = vposer.decode(z_A)["pose_body"]
        poseB_hat = vposer.decode(z_B)["pose_body"]

        # ── data loss: 2-D joint reprojection (pixels²) ───────────────────────
        joints2d_A_hat = _smplx_joints_2d(
            bm, poseA_hat, go_A, tr_A,
            betas_A, H, W, num_joints, fov_deg)
        joints2d_B_hat = _smplx_joints_2d(
            bm, poseB_hat, go_B, tr_B,
            betas_B, H, W, num_joints, fov_deg)

        loss_reproj_A = torch.mean((joints2d_A_hat - joints2d_A_org) ** 2)
        loss_reproj_B = torch.mean((joints2d_B_hat - joints2d_B_org) ** 2)
        loss_data = loss_reproj_A + loss_reproj_B

        # ── prior loss (unchanged) ────────────────────────────────────────────
        d_rel,     r_rel     = reaction_prior.compute_relative_transform(tr_A, go_A, tr_B, go_B)
        d_rel_sym, r_rel_sym = reaction_prior.compute_relative_transform(tr_B, go_B, tr_A, go_A)

        logp_B_given_A = reaction_prior.flow.log_prob(
            reaction_prior._pack(z_B, d_rel, r_rel), c=z_A)
        logp_A_given_B = reaction_prior.flow.log_prob(
            reaction_prior._pack(z_A, d_rel_sym, r_rel_sym), c=z_B)

        loss_prior = -0.5 * (logp_B_given_A.mean() + logp_A_given_B.mean())
        loss = lambda_data * loss_data + lambda_prior * loss_prior
        loss.backward()

        if it == 0:
            print("\n--- Gradient Sanity Check (Step 0) ---")
            for name, param in [("z_A", z_A), ("z_B", z_B),
                                 ("go_A", go_A), ("go_B", go_B),
                                 ("tr_A", tr_A), ("tr_B", tr_B)]:
                g = param.grad
                if g is not None:
                    print(f"  {name}: mean={g.mean():.2e}  "
                          f"max={g.abs().max():.2e}  norm={g.norm():.2e}")
                else:
                    print(f"  {name}: grad is None!")
            print("--------------------------------------\n")

        opt.step()

        if verbose_every and (it % verbose_every == 0 or it == steps - 1):
            print(f"Step {it + 1:03d}/{steps} | "
                  f"L_tot={loss.item():.4f}  "
                  f"L_data={loss_data.item():.4f}  "
                  f"L_reproj_A={loss_reproj_A.item():.4f}  "
                  f"L_reproj_B={loss_reproj_B.item():.4f}  "
                  f"L_prior={loss_prior.item():.4f}")

    with torch.no_grad():
        poseA_refined = vposer.decode(z_A)["pose_body"]
        poseB_refined = vposer.decode(z_B)["pose_body"]

    return (
        poseA_refined, poseB_refined,
        go_A.detach().cpu(), go_B.detach().cpu(),
        tr_A.detach().cpu(), tr_B.detach().cpu(),
    )


def main():
    cfg = BEVRefineConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(cfg.out_vis_dir, exist_ok=True)

    # Load models
    vp = load_vposer(cfg.vposer_dir, device)
    reaction_model = load_my_model(cfg.cinn_ckpt_path, vp, device)

    comparator = BodyReconstructionComparator(cfg)

    bev = load_npz_as_dict(cfg.bev_npz_path, num_betas=cfg.num_betas)
    gt = load_npz_as_dict(cfg.gt_npz_path, num_betas=cfg.num_betas)
    frame_id = bev["frame_id"]
    base_meta = {"betasA": bev["betasA"], "betasB": bev["betasB"]}
    bev_batch = to_batch_tensors(bev, device)

    bm = comparator.bm_smplx

    # 1. BEV init export
    export_single_pair_obj(bm=bm, out_dir=cfg.out_vis_dir, tag=f"{frame_id}_0_BEV_init",
                           poseA=bev_batch["poseA"].cpu(), poseB=bev_batch["poseB"].cpu(),
                           goA=bev["goA"], goB=bev["goB"], trA=bev["trA"], trB=bev["trB"],
                           **base_meta)

    # 2. VPoser round-trip
    with torch.no_grad():
        poseA_vp = vp.decode(vp.encode(bev_batch["poseA"]).mean)["pose_body"]
        poseB_vp = vp.decode(vp.encode(bev_batch["poseB"]).mean)["pose_body"]

    export_single_pair_obj(bm=bm, out_dir=cfg.out_vis_dir, tag=f"{frame_id}_1_VPoserOnly",
                           poseA=poseA_vp.cpu(), poseB=poseB_vp.cpu(),
                           goA=bev["goA"], goB=bev["goB"], trA=bev["trA"], trB=bev["trB"],
                           **base_meta)

    # 3. CINN refinement
    for l_prior in cfg.lambda_priors:
        print(f"\n--- lambda_prior={l_prior} ---")

        refinedA, refinedB, go_A_ref, go_B_ref, tr_A_ref, tr_B_ref = denoise_pair_simultaneous(
            reaction_prior=reaction_model,
            vposer=vp,
            comparator=comparator,  # NEW
            device=device,
            pair=bev,
            lambda_data=cfg.lambda_data,
            lambda_prior=l_prior,
            steps=cfg.steps,
            lr=cfg.lr,
            lr_go=cfg.lr_go,
            lr_tr=cfg.lr_tr,
            verbose_every=cfg.verbose_every,
        )

        # 4. NEW: Use comparator for metrics (drop-in replacement)
        bev_metrics = comparator.compute_reconstruction_metrics(
            gt, bev_batch["poseA"].cpu(), bev_batch["poseB"].cpu(),
            bev["goA"], bev["goB"], bev["trA"], bev["trB"],
        )
        refined_metrics = comparator.compute_reconstruction_metrics(
            gt, refinedA, refinedB, go_A_ref, go_B_ref, tr_A_ref, tr_B_ref,
        )

        betas_A_t = torch.tensor(bev["betasA"], dtype=torch.float32)
        betas_B_t = torch.tensor(bev["betasB"], dtype=torch.float32)

        gt_pose_A = torch.tensor(gt["poseA"], dtype=torch.float32)
        gt_pose_B = torch.tensor(gt["poseB"], dtype=torch.float32)

        # PCC
        pcc_bev = compute_pcc(
            bm=bm,
            # GT
            pose_A_gt=gt_pose_A, go_A_gt=gt["goA"], tr_A_gt=gt["trA"], betas_A=betas_A_t,
            pose_B_gt=gt_pose_B, go_B_gt=gt["goB"], tr_B_gt=gt["trB"], betas_B=betas_B_t,
            # Predicted: BEV init
            pose_A_pred=bev_batch["poseA"].cpu(), go_A_pred=bev["goA"], tr_A_pred=bev["trA"],
            pose_B_pred=bev_batch["poseB"].cpu(), go_B_pred=bev["goB"], tr_B_pred=bev["trB"],
            device=device,
        )
        pcc_refined = compute_pcc(
            bm=bm,
            # GT (same)
            pose_A_gt=gt_pose_A, go_A_gt=gt["goA"], tr_A_gt=gt["trA"], betas_A=betas_A_t,
            pose_B_gt=gt_pose_B, go_B_gt=gt["goB"], tr_B_gt=gt["trB"], betas_B=betas_B_t,
            # Predicted: refined
            pose_A_pred=refinedA.cpu(), go_A_pred=go_A_ref, tr_A_pred=tr_A_ref,
            pose_B_pred=refinedB.cpu(), go_B_pred=go_B_ref, tr_B_pred=tr_B_ref,
            device=device,
        )

        bev_metrics.update({f"pcc_{k}": v for k, v in pcc_bev.items()})
        refined_metrics.update({f"pcc_{k}": v for k, v in pcc_refined.items()})

        csv_path = os.path.join(cfg.out_vis_dir, f"{frame_id}_metrics_lprior_{l_prior}.csv")
        save_metrics_csv(csv_path, frame_id, cfg.lambda_data, l_prior, bev_metrics, refined_metrics)
        print(f"Saved CSV to: {csv_path}")

        print(f"\n=== GT comparison (lambda_prior={l_prior}) ===")
        print(f"{'Metric':<22} {'BEV':>12} {'Refined':>12} {'Gain':>12} {'Status':>10}")
        print("-" * 76)
        for k in bev_metrics.keys():
            bev_v, ref_v = bev_metrics[k], refined_metrics[k]
            gain = bev_v - ref_v
            print(f"{k:<22} {bev_v:>12.2f} {ref_v:>12.2f} {gain:>+12.2f} "
                  f"{'better' if gain > 0 else 'worse' if gain < 0 else 'same':>10}")

        export_single_pair_obj(bm=bm, out_dir=cfg.out_vis_dir,
                               tag=f"{frame_id}_2_Refined_Lprior{l_prior}",
                               poseA=refinedA.cpu(), poseB=refinedB.cpu(),
                               goA=go_A_ref, goB=go_B_ref, trA=tr_A_ref, trB=tr_B_ref,
                               **base_meta)

        # 5. Multi-view visualization using comparator
        smplx_source = comparator.load_smplx_fit(cfg.bev_npz_path)
        hi4d_source = comparator.load_hi4d_gt(cfg.gt_npz_path)
        refined_source = comparator.get_refined_source(
            refinedA.cpu().numpy(),
            refinedB.cpu().numpy(),
            go_A_ref.numpy(),
            go_B_ref.numpy(),
            tr_A_ref.numpy(),
            tr_B_ref.numpy(),
            bev["betasA"].numpy(),
            bev["betasB"].numpy(),
            label=f"Refined (λ={l_prior})",
            flip=True,
        )

        sources = {
            "BEV_SMPL-X": smplx_source,
            "GT_Hi4D": hi4d_source,
            "Refined": refined_source,
        }

        comparator.export_sources_as_objs(
            sources,
            output_dir=str(cfg.out_vis_dir + f"/objs_lprior{l_prior}"),
            scale_to_mm=False,  # keep meters unless you specifically want mm
        )

        # Generate all overlays
        comparator.visualize_joints(sources,
                                    output_path=os.path.join(cfg.out_vis_dir, f"{frame_id}_joints_lprior{l_prior}.jpg"))
        comparator.render_meshes(sources,
                                 output_path=os.path.join(cfg.out_vis_dir, f"{frame_id}_meshes_lprior{l_prior}.jpg"))
        comparator.visualize_verts(sources, stride=20,
                                   output_path=os.path.join(cfg.out_vis_dir, f"{frame_id}_verts_lprior{l_prior}.jpg"))


if __name__ == "__main__":
    main()