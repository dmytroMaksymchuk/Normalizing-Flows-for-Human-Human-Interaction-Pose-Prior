import copy
import math
import os
import torch
from torch import optim

from human_body_prior.body_model.body_model import BodyModel
from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.eval_losses import compute_pcc
from evaluation.image_to_mesh.utils import (
    load_npz_as_dict,
    save_metrics_csv,
)
from src.utils.utils import export_single_pair_obj
from evaluation.utils import load_vposer, load_my_model, to_batch_tensors

from src.evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator, ReconstructionSource

BATCH_SIZE = 1


def _rx180(device: torch.device) -> torch.Tensor:
    return torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                        dtype=torch.float32, device=device)


def _perspective_project_torch(
    joints_bev: torch.Tensor,
    H: int,
    W: int,
    fov_deg: float = 60.0,
) -> torch.Tensor:
    fx = (W / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    cx, cy = W / 2.0, H / 2.0

    x = joints_bev[..., 0]
    y = joints_bev[..., 1]
    z = joints_bev[..., 2].clamp(min=1e-4)

    u = fx * x / z + cx
    v = fx * y / z + cy
    return torch.stack([u, v], dim=-1)


def _smplx_joints_2d_batch(bm, pose_body, root_orient, transl, betas,
                            H, W, num_joints=22, fov_deg=60.0):
    dev = pose_body.device
    B = pose_body.shape[0]

    out = bm(
        pose_body=pose_body.reshape(B, -1).to(dev),
        root_orient=root_orient.reshape(B, 3).to(dev),
        trans=transl.reshape(B, 3).to(dev),
        betas=betas.reshape(B, -1).to(dev),
    )
    joints_world = out.Jtr[:, :num_joints, :]
    R = _rx180(dev)
    joints_bev = (R @ joints_world.permute(0, 2, 1)).permute(0, 2, 1)
    return _perspective_project_torch(joints_bev, H, W, fov_deg)


def _collate_frames(frames: list[dict], device) -> dict:
    keys = frames[0].keys()
    out = {}
    for k in keys:
        tensors = [f[k] for f in frames]
        if isinstance(tensors[0], torch.Tensor):
            out[k] = torch.cat([t.unsqueeze(0) if t.dim() == 0 else t for t in tensors], dim=0).to(device)
        else:
            out[k] = tensors
    return out


def denoise_batch_simultaneous(
        reaction_prior,
        vposer,
        comparator: BodyReconstructionComparator,
        device,
        image_path,
        pairs: list[dict],
        lambda_data,
        lambda_prior,
        steps=100,
        lr=1e-2,
        lr_go=1e-3,
        lr_tr=1e-3,
        verbose_every=10,
        num_joints: int = 22,
        fov_deg: float = 60.0,
):
    B = len(pairs)
    reaction_prior.eval()
    vposer.eval()

    batches = [to_batch_tensors(p, device) for p in pairs]

    poseA_org = torch.cat([b["poseA"] for b in batches], dim=0)
    poseB_org = torch.cat([b["poseB"] for b in batches], dim=0)
    goA_org   = torch.cat([b["goA"]   for b in batches], dim=0)
    goB_org   = torch.cat([b["goB"]   for b in batches], dim=0)
    trA_org   = torch.cat([b["trA"]   for b in batches], dim=0)
    trB_org   = torch.cat([b["trB"]   for b in batches], dim=0)
    betas_A   = torch.cat([b["betasA"] for b in batches], dim=0)
    betas_B   = torch.cat([b["betasB"] for b in batches], dim=0)

    with torch.no_grad():
        z_A = reaction_prior.encode_pose(poseA_org).clone().detach().requires_grad_(True)
        z_B = reaction_prior.encode_pose(poseB_org).clone().detach().requires_grad_(True)

    go_A = goA_org.clone().requires_grad_(True)
    go_B = goB_org.clone().requires_grad_(True)
    tr_A = trA_org.clone().requires_grad_(True)
    tr_B = trB_org.clone().requires_grad_(True)

    bm = copy.deepcopy(comparator.bm_smplx).to(device)
    H, W = comparator._image_hw(image_path)

    with torch.no_grad():
        joints2d_A_org = _smplx_joints_2d_batch(
            bm, poseA_org, goA_org, trA_org, betas_A, H, W, num_joints, fov_deg)
        joints2d_B_org = _smplx_joints_2d_batch(
            bm, poseB_org, goB_org, trB_org, betas_B, H, W, num_joints, fov_deg)

    opt = optim.Adam([
        {"params": [z_A, z_B], "lr": lr},
        {"params": [go_A, go_B], "lr": lr_go},
        {"params": [tr_A, tr_B], "lr": lr_tr},
    ])

    print(f"Refining batch of {B} pairs... lambda_data={lambda_data}, lambda_prior={lambda_prior}")

    for it in range(steps):
        opt.zero_grad()

        poseA_hat = vposer.decode(z_A)["pose_body"]
        poseB_hat = vposer.decode(z_B)["pose_body"]

        joints2d_A_hat = _smplx_joints_2d_batch(
            bm, poseA_hat, go_A, tr_A, betas_A, H, W, num_joints, fov_deg)
        joints2d_B_hat = _smplx_joints_2d_batch(
            bm, poseB_hat, go_B, tr_B, betas_B, H, W, num_joints, fov_deg)

        loss_reproj_A = torch.mean((joints2d_A_hat - joints2d_A_org) ** 2)
        loss_reproj_B = torch.mean((joints2d_B_hat - joints2d_B_org) ** 2)
        loss_data = loss_reproj_A + loss_reproj_B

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
            print("\\n--- Gradient Sanity Check (Step 0) ---")
            for name, param in [("z_A", z_A), ("z_B", z_B),
                                 ("go_A", go_A), ("go_B", go_B),
                                 ("tr_A", tr_A), ("tr_B", tr_B)]:
                g = param.grad
                if g is not None:
                    print(f"  {name}: mean={g.mean():.2e}  "
                          f"max={g.abs().max():.2e}  norm={g.norm():.2e}")
                else:
                    print(f"  {name}: grad is None!")
            print("--------------------------------------\\n")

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
        poseA_refined.detach().cpu(),
        poseB_refined.detach().cpu(),
        go_A.detach().cpu(),
        go_B.detach().cpu(),
        tr_A.detach().cpu(),
        tr_B.detach().cpu(),
    )


# ── Cumulative results accumulator ───────────────────────────────────────────

class ResultsAccumulator:
    """Accumulates per-frame BEV and refined metrics, keyed by lambda_prior.

    Call .add() for every frame, then .save_summary() once at the end.
    """

    def __init__(self):
        # { l_prior -> { metric_key -> {"bev": [floats], "refined": [floats]} } }
        self._data: dict[float, dict[str, dict[str, list[float]]]] = {}

    def add(
        self,
        l_prior: float,
        bev_metrics: dict[str, float],
        refined_metrics: dict[str, float],
    ) -> None:
        if l_prior not in self._data:
            self._data[l_prior] = {}
        bucket = self._data[l_prior]
        for k in bev_metrics:
            if k not in bucket:
                bucket[k] = {"bev": [], "refined": []}
            bucket[k]["bev"].append(bev_metrics[k])
            bucket[k]["refined"].append(refined_metrics[k])

    # ── shared helper ─────────────────────────────────────────────────────────

    @staticmethod
    def _reduce(values: list[float], is_pcc: bool) -> tuple[float, int]:
        """Return (mean, n) for a list of raw values.

        For pcc metrics, zeros indicate missing data and are excluded.
        """
        if is_pcc:
            valid = [x for x in values if x != 0.0]
        else:
            valid = values
        if not valid:
            return 0.0, 0
        return sum(valid) / len(valid), len(valid)

    # ── public interface ──────────────────────────────────────────────────────

    def print_summary(self) -> None:
        for l_prior, metrics in sorted(self._data.items()):
            n_total = len(next(iter(metrics.values()))["bev"])
            print(f"\n{'='*76}")
            print(f"CUMULATIVE SUMMARY  lambda_prior={l_prior}  ({n_total} frames)")
            print(f"{'='*76}")
            print(f"{'Metric':<22} {'BEV mean':>12} {'Ref mean':>12} "
                  f"{'Gain mean':>12} {'n':>6} {'Status':>8}")
            print("-" * 76)
            for k, v in metrics.items():
                is_pcc = k.startswith("pcc_")
                bev_mean, n_bev = self._reduce(v["bev"],      is_pcc)
                ref_mean, n_ref = self._reduce(v["refined"],  is_pcc)
                n_used = min(n_bev, n_ref)
                if n_used == 0:
                    print(f"{k:<22}  (no valid data)")
                    continue
                gain   = bev_mean - ref_mean
                status = "better" if gain > 0 else "worse" if gain < 0 else "same"
                print(f"{k:<22} {bev_mean:>12.4f} {ref_mean:>12.4f} "
                      f"{gain:>+12.4f} {n_used:>6} {status:>8}")

    def save_summary(self, out_dir: str, lambda_data: float) -> None:
        """Write one CSV per lambda_prior into out_dir."""
        os.makedirs(out_dir, exist_ok=True)
        for l_prior, metrics in sorted(self._data.items()):
            path = os.path.join(out_dir, f"summary_ldata{lambda_data}_lprior{l_prior}.csv")
            rows = ["metric,bev_mean,refined_mean,gain_mean,n_frames"]
            for k, v in metrics.items():
                is_pcc = k.startswith("pcc_")
                bev_mean, n_bev = self._reduce(v["bev"],     is_pcc)
                ref_mean, n_ref = self._reduce(v["refined"], is_pcc)
                n_used = min(n_bev, n_ref)
                if n_used == 0:
                    continue
                gain = bev_mean - ref_mean
                rows.append(f"{k},{bev_mean:.6f},{ref_mean:.6f},{gain:.6f},{n_used}")
            with open(path, "w") as f:
                f.write("\n".join(rows) + "\n")
            print(f"Saved summary CSV → {path}")



def main():
    cfg = BEVRefineConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(cfg.out_vis_dir, exist_ok=True)

    vp = load_vposer(cfg.vposer_dir, device)
    reaction_model = load_my_model(cfg.cinn_ckpt_path, vp, device)
    comparator = BodyReconstructionComparator(cfg)
    bm = comparator.bm_smplx

    # ── discover all (category, cam_id, frame_id) runs ───────────────────────
    runs = cfg.discover_runs()   # list[tuple[str, int, str]]
    if not runs:
        print("No runs discovered. Check dataset_root, cam_ids, and filters.")
        return
    print(f"Discovered {len(runs)} runs across "
          f"{len({r[0] for r in runs})} categories and "
          f"{len({r[1] for r in runs})} camera(s).")

    # Pre-load all frames so batching is straightforward
    all_frames: list[tuple[dict, dict, str, int, str]] = []
    for category, cam_id, frame_id in runs:
        bev_path = cfg.bev_npz_path(category, frame_id, cam_id)
        gt_path  = cfg.gt_npz_path(category, frame_id)
        bev_dict = load_npz_as_dict(bev_path, num_betas=cfg.num_betas)
        gt_dict  = load_npz_as_dict(gt_path,  num_betas=cfg.num_betas)
        all_frames.append((bev_dict, gt_dict, category, cam_id, frame_id))

    accumulator = ResultsAccumulator()

    # ── process in batches ────────────────────────────────────────────────────
    for batch_start in range(0, len(all_frames), BATCH_SIZE):
        batch      = all_frames[batch_start : batch_start + BATCH_SIZE]
        bev_list   = [f[0] for f in batch]
        gt_list    = [f[1] for f in batch]
        categories = [f[2] for f in batch]
        cam_ids    = [f[3] for f in batch]
        frame_ids  = [f[4] for f in batch]

        print(f"==========================================================================")
        print(f"Processing frames {batch_start} - {batch_start + len(batch) - 1} "
              f"(batch size {len(batch)})")
        print(f"==========================================================================")

        # ── 1. BEV init exports ───────────────────────────────────────────────
        for bev, category, cam_id, frame_id in zip(bev_list, categories, cam_ids, frame_ids):
            out_dir = cfg.frame_out_dir(category, cam_id, frame_id)
            os.makedirs(out_dir, exist_ok=True)
            bev_batch = to_batch_tensors(bev, device)
            # export_single_pair_obj(
            #     bm=bm, out_dir=out_dir, tag=f"{frame_id}_0_BEV_init",
            #     poseA=bev_batch["poseA"].cpu(), poseB=bev_batch["poseB"].cpu(),
            #     goA=bev["goA"], goB=bev["goB"], trA=bev["trA"], trB=bev["trB"],
            #     betasA=bev["betasA"], betasB=bev["betasB"],
            # )

        # ── 2. VPoser round-trip ──────────────────────────────────────────────
        # for bev, category, cam_id, frame_id in zip(bev_list, categories, cam_ids, frame_ids):
        #     out_dir = cfg.frame_out_dir(category, cam_id, frame_id)
        #     bev_batch = to_batch_tensors(bev, device)
        #     with torch.no_grad():
        #         poseA_vp = vp.decode(vp.encode(bev_batch["poseA"]).mean)["pose_body"]
        #         poseB_vp = vp.decode(vp.encode(bev_batch["poseB"]).mean)["pose_body"]
            # export_single_pair_obj(
            #     bm=bm, out_dir=out_dir, tag=f"{frame_id}_1_VPoserOnly",
            #     poseA=poseA_vp.cpu(), poseB=poseB_vp.cpu(),
            #     goA=bev["goA"], goB=bev["goB"], trA=bev["trA"], trB=bev["trB"],
            #     betasA=bev["betasA"], betasB=bev["betasB"],
            # )

        # ── 3. Batched CINN refinement ────────────────────────────────────────
        for l_prior in cfg.lambda_priors:
            print(f"\\n--- lambda_prior={l_prior} ---")

            # All frames in a batch share the same camera → use frame 0 for H, W.
            ref_image_path = cfg.image_path(categories[0], frame_ids[0], cam_ids[0])

            (poseA_ref_batch, poseB_ref_batch,
             go_A_batch, go_B_batch,
             tr_A_batch, tr_B_batch) = denoise_batch_simultaneous(
                reaction_prior=reaction_model,
                vposer=vp,
                comparator=comparator,
                device=device,
                image_path=ref_image_path,
                pairs=bev_list,
                lambda_data=cfg.lambda_data,
                lambda_prior=l_prior,
                steps=cfg.steps,
                lr=cfg.lr,
                lr_go=cfg.lr_go,
                lr_tr=cfg.lr_tr,
                verbose_every=cfg.verbose_every,
            )

            # ── 4. Per-frame metrics, exports, visualizations ─────────────────
            for i, (bev, gt, category, cam_id, frame_id) in enumerate(
                    zip(bev_list, gt_list, categories, cam_ids, frame_ids)):

                out_dir = cfg.frame_out_dir(category, cam_id, frame_id)
                bev_batch_i = to_batch_tensors(bev, device)

                refinedA = poseA_ref_batch[i].unsqueeze(0)
                refinedB = poseB_ref_batch[i].unsqueeze(0)
                go_A_ref = go_A_batch[i].unsqueeze(0)
                go_B_ref = go_B_batch[i].unsqueeze(0)
                tr_A_ref = tr_A_batch[i].unsqueeze(0)
                tr_B_ref = tr_B_batch[i].unsqueeze(0)

                bev_metrics = comparator.compute_reconstruction_metrics(
                    gt_npz_path=cfg.gt_npz_path(category, frame_id),
                    camera_npz_path=cfg.camera_npz_path(category),
                    cam_id=cam_id,
                    image_path=cfg.image_path(category, frame_id, cam_id),
                    poseA_pred=bev_batch_i["poseA"].cpu(),
                    poseB_pred=bev_batch_i["poseB"].cpu(),
                    go_A_pred=bev["goA"], go_B_pred=bev["goB"],
                    tr_A_pred=bev["trA"], tr_B_pred=bev["trB"],
                    betasA=bev["betasA"], betasB=bev["betasB"],
                )
                refined_metrics = comparator.compute_reconstruction_metrics(
                    gt_npz_path=cfg.gt_npz_path(category, frame_id),
                    camera_npz_path=cfg.camera_npz_path(category),
                    cam_id=cam_id,
                    image_path=cfg.image_path(category, frame_id, cam_id),
                    poseA_pred=refinedA.cpu(),
                    poseB_pred=refinedB.cpu(),
                    go_A_pred=go_A_ref, go_B_pred=go_B_ref,
                    tr_A_pred=tr_A_ref, tr_B_pred=tr_B_ref,
                    betasA=bev["betasA"], betasB=bev["betasB"],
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
                    pose_A_pred=bev_batch_i["poseA"].cpu(), go_A_pred=bev["goA"], tr_A_pred=bev["trA"],
                    pose_B_pred=bev_batch_i["poseB"].cpu(), go_B_pred=bev["goB"], tr_B_pred=bev["trB"],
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

                # Accumulate into the running summary
                accumulator.add(l_prior, bev_metrics, refined_metrics)

                csv_path = os.path.join(out_dir, f"{frame_id}_metrics_lprior_{l_prior}.csv")
                save_metrics_csv(csv_path, frame_id, cfg.lambda_data, l_prior, bev_metrics, refined_metrics)
                print(f"Saved CSV to: {csv_path}")

                print(f"\\n=== GT comparison  {category}/cam{cam_id}/{frame_id}  (prior={l_prior}) ===")
                print(f"{'Metric':<22} {'BEV':>12} {'Refined':>12} {'Gain':>12} {'Status':>10}")
                print("-" * 76)
                for k in bev_metrics.keys():
                    bev_v, ref_v = bev_metrics[k], refined_metrics[k]
                    gain = bev_v - ref_v
                    print(f"{k:<22} {bev_v:>12.2f} {ref_v:>12.2f} {gain:>+12.2f} "
                          f"{'better' if gain > 0 else 'worse' if gain < 0 else 'same':>10}")

                # export_single_pair_obj(
                #     bm=bm, out_dir=out_dir,
                #     tag=f"{frame_id}_2_Refined_Lprior{l_prior}",
                #     poseA=refinedA.cpu(), poseB=refinedB.cpu(),
                #     goA=go_A_ref, goB=go_B_ref, trA=tr_A_ref, trB=tr_B_ref,
                #     betasA=bev["betasA"], betasB=bev["betasB"],
                # )

                # ── derive per-frame paths ────────────────────────────────────
                # bev_npz_path    = cfg.bev_npz_path(category, frame_id, cam_id)
                # gt_npz_path     = cfg.gt_npz_path(category, frame_id)
                # camera_npz_path = cfg.camera_npz_path(category)
                # image_path      = cfg.image_path(category, frame_id, cam_id)
                #
                # smplx_source   = comparator.load_smplx_fit(bev_npz_path)
                # hi4d_source    = comparator.load_hi4d_gt(gt_npz_path, camera_npz_path, cam_id, image_path)
                # refined_source = comparator.get_refined_source(
                #     refinedA.cpu().numpy(),
                #     refinedB.cpu().numpy(),
                #     go_A_ref.numpy(),
                #     go_B_ref.numpy(),
                #     tr_A_ref.numpy(),
                #     tr_B_ref.numpy(),
                #     bev["betasA"].numpy(),
                #     bev["betasB"].numpy(),
                #     label=f"Refined (\\u03bb={l_prior})",
                #     flip=True,
                # )
                #
                # sources = {
                #     "BEV_SMPL-X": smplx_source,
                #     "GT_Hi4D":    hi4d_source,
                #     "Refined":    refined_source,
                # }

                # comparator.export_sources_as_objs(
                #     sources,
                #     output_dir=os.path.join(out_dir, f"objs_{frame_id}_lprior{l_prior}"),
                #     scale_to_mm=False,
                # )
                # comparator.visualize_joints(
                #     sources,
                #     output_path=os.path.join(out_dir, f"{frame_id}_joints_lprior{l_prior}.jpg"))
                # comparator.render_meshes(
                #     sources,
                #     output_path=os.path.join(out_dir, f"{frame_id}_meshes_lprior{l_prior}.jpg"))
                # comparator.visualize_verts(
                #     sources, stride=20,
                #     output_path=os.path.join(out_dir, f"{frame_id}_verts_lprior{l_prior}.jpg"))

    # ── 5. Final cumulative summary ───────────────────────────────────────────
    accumulator.print_summary()
    accumulator.save_summary(cfg.out_vis_dir, cfg.lambda_data)


if __name__ == "__main__":
    main()