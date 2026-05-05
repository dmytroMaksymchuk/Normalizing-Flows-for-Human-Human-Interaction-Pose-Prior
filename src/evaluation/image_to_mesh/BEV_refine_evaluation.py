from evaluation.utils import to_batch_tensors

import os
import argparse
import torch
import torch.multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from tqdm import tqdm
import csv

from evaluation.image_to_mesh.pipeline.results_accumulator import ResultsAccumulator
from evaluation.image_to_mesh.pipeline.utils import _to_np
from evaluation.image_to_mesh.pipeline.visualization import _viz_init, _viz_task
from evaluation.image_to_mesh.pipeline.gpu_worker import worker

from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.eval_losses import compute_pcc
from evaluation.image_to_mesh.body_reconstruciton_comparison import BodyReconstructionComparator
from evaluation.image_to_mesh.utils import save_metrics_csv
from src.utils.utils import export_single_pair_obj

N_VIZ_WORKERS = 4


def _is_complete(cfg: BEVRefineConfig, pair: str, category: str, cam_id: int, frame_id: str, l_prior: float) -> bool:
    out_dir = cfg.frame_out_dir(pair, category, cam_id, frame_id)
    expected = [
        os.path.join(out_dir, f"{frame_id}_metrics_lprior_{l_prior}.csv"),
        os.path.join(out_dir, f"{frame_id}_joints_lprior{l_prior}.jpg"),
        os.path.join(out_dir, f"{frame_id}_meshes_lprior{l_prior}.jpg"),
        os.path.join(out_dir, f"{frame_id}_verts_lprior{l_prior}.jpg"),
    ]
    return all(os.path.isfile(p) for p in expected)


def main(debug_target=None, run_name=None):
    cfg = BEVRefineConfig(run_name=run_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Output directory: {cfg.out_vis_dir}")

    os.makedirs(cfg.out_vis_dir, exist_ok=True)
    comparator_main = BodyReconstructionComparator(cfg)
    bm = comparator_main.bm_smplx

    runs = cfg.discover_runs_windowed()

    # =======================================================
    # DEBUG FILTERING LOGIC
    # =======================================================
    if debug_target:
        d_pair, d_cat, d_cam, d_frame = debug_target
        runs = [r for r in runs if
                r[0] == d_pair and
                r[1] == d_cat and
                str(r[2]) == str(d_cam) and
                r[3][:6] == d_frame]
        print(f"\n[DEBUG MODE] Isolated to 1 specific frame: {debug_target}\n")

        if not runs:
            print("ERROR: Debug target not found in dataset!")
            return

    if not runs:
        print("No runs discovered.")
        return

    spawn_ctx = mp.get_context("spawn")
    task_queue = spawn_ctx.Queue()
    result_queue = spawn_ctx.Queue()
    accumulator = ResultsAccumulator()

    tasks = []
    n_skipped = 0

    for pair, category, cam_id, frame_id in runs:
        for l_prior in cfg.lambda_priors:

            # Skip logic bypasses if we are strictly debugging one frame
            if not debug_target and _is_complete(cfg, pair, category, cam_id, frame_id, l_prior):
                n_skipped += 1
                out_dir = cfg.frame_out_dir(pair, category, cam_id, frame_id)
                csv_path = os.path.join(out_dir, f"{frame_id}_metrics_lprior_{l_prior}.csv")
                try:
                    with open(csv_path, "r", newline='') as f:
                        reader = csv.DictReader(f)
                        bev_metrics_skipped, refined_metrics_skipped = {}, {}
                        for row in reader:
                            metric_name = row["metric"]
                            bev_metrics_skipped[metric_name] = float(row["bev"])
                            refined_metrics_skipped[metric_name] = float(row["refined"])
                    accumulator.add(l_prior, bev_metrics_skipped, refined_metrics_skipped)
                except Exception as e:
                    tasks.append((pair, category, cam_id, frame_id, l_prior))
                    task_queue.put((pair, category, cam_id, frame_id, l_prior))
                continue

            tasks.append((pair, category, cam_id, frame_id, l_prior))
            task_queue.put((pair, category, cam_id, frame_id, l_prior))

    print(f"Queued {len(tasks)} tasks.")
    if not tasks: return

    # In debug mode, only launch 1 GPU worker for cleaner logs
    n_gpu_workers = 1 if debug_target else 6
    for _ in range(n_gpu_workers):
        task_queue.put(None)

    cfg_dict = asdict(cfg)

    gpu_procs = []
    for wid in range(n_gpu_workers):
        p = spawn_ctx.Process(target=worker, args=(task_queue, result_queue, cfg_dict, wid, "cuda:0", debug_target is not None))
        p.start()
        gpu_procs.append(p)

    viz_pool = ProcessPoolExecutor(
        max_workers=1 if debug_target else N_VIZ_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_viz_init,
        initargs=(cfg_dict,)
    )
    viz_futures = {}

    refine_bar = tqdm(total=len(tasks), desc="Refining", unit="frame", dynamic_ncols=True)
    n_ok, n_fail = 0, 0

    for _ in range(len(tasks)):
        res = result_queue.get()

        if not res["ok"]:
            n_fail += 1
            refine_bar.set_postfix(ok=n_ok, fail=n_fail, refresh=False)
            refine_bar.update(1)
            tqdm.write(f"[ERROR] {res['pair']}/{res['category']}/cam{res['cam_id']}/"
                       f"{res['frame_id']}  l_prior={res['lambda_prior']}: {res['error']}")
            continue

        n_ok += 1
        refine_bar.set_postfix(ok=n_ok, fail=n_fail, refresh=False)
        refine_bar.update(1)

        pair      = res["pair"]
        category  = res["category"]
        cam_id    = res["cam_id"]
        frame_id  = res["frame_id"]
        l_prior   = res["lambda_prior"]
        init      = res["init"]
        gt        = res["gt"]

        refinedA  = torch.from_numpy(res["poseA_ref"])
        refinedB  = torch.from_numpy(res["poseB_ref"])
        go_A_ref  = torch.from_numpy(res["go_A"])
        go_B_ref  = torch.from_numpy(res["go_B"])
        tr_A_ref  = torch.from_numpy(res["tr_A"])
        tr_B_ref  = torch.from_numpy(res["tr_B"])

        out_dir = cfg.frame_out_dir(pair, category, cam_id, frame_id)
        os.makedirs(out_dir, exist_ok=True)

        if "vposer_A" in res:
            vposer_A = torch.from_numpy(res["vposer_A"])
            vposer_B = torch.from_numpy(res["vposer_B"])

            # Export the pure VPoser mesh 
            export_single_pair_obj(
                bm=bm,
                out_dir=out_dir,
                tag=f"{frame_id}_DEBUG_VPoser_Only",
                poseA=vposer_A,
                poseB=vposer_B,
                goA=res["init"]["goA"],  # Use original global orient
                goB=res["init"]["goB"],
                trA=res["init"]["trA"],  # Use original translation
                trB=res["init"]["trB"],
                betasA=torch.tensor(res["init"]["betasA"]),
                betasB=torch.tensor(res["init"]["betasB"])
            )
            tqdm.write(f"Saved pure VPoser debug mesh to {out_dir}")



        init_batch_i = to_batch_tensors(init, device)
        gt_pose_A   = torch.tensor(gt["poseA"],   dtype=torch.float32)
        gt_pose_B   = torch.tensor(gt["poseB"],   dtype=torch.float32)
        betas_A_t   = torch.tensor(init["betasA"], dtype=torch.float32)
        betas_B_t   = torch.tensor(init["betasB"], dtype=torch.float32)

        bev_metrics = comparator_main.compute_reconstruction_metrics(
            gt_npz_path=cfg.gt_npz_path(pair, category, frame_id),
            camera_npz_path=cfg.camera_npz_path(pair, category),
            cam_id=cam_id,
            image_path=cfg.image_path(pair, category, frame_id, cam_id),
            poseA_pred=init_batch_i["poseA"].cpu(),
            poseB_pred=init_batch_i["poseB"].cpu(),
            go_A_pred=init["goA"], go_B_pred=init["goB"],
            tr_A_pred=init["trA"], tr_B_pred=init["trB"],
            betasA=init["betasA"], betasB=init["betasB"],
        )
        refined_metrics = comparator_main.compute_reconstruction_metrics(
            gt_npz_path=cfg.gt_npz_path(pair, category, frame_id),
            camera_npz_path=cfg.camera_npz_path(pair, category),
            cam_id=cam_id,
            image_path=cfg.image_path(pair, category, frame_id, cam_id),
            poseA_pred=refinedA.cpu(),
            poseB_pred=refinedB.cpu(),
            go_A_pred=go_A_ref, go_B_pred=go_B_ref,
            tr_A_pred=tr_A_ref, tr_B_pred=tr_B_ref,
            betasA=init["betasA"], betasB=init["betasB"],
        )

        pcc_bev = compute_pcc(
            bm=bm,
            pose_A_gt=gt_pose_A, go_A_gt=gt["goA"], tr_A_gt=gt["trA"], betas_A=betas_A_t,
            pose_B_gt=gt_pose_B, go_B_gt=gt["goB"], tr_B_gt=gt["trB"], betas_B=betas_B_t,
            pose_A_pred=init_batch_i["poseA"].cpu(), go_A_pred=init["goA"], tr_A_pred=init["trA"],
            pose_B_pred=init_batch_i["poseB"].cpu(), go_B_pred=init["goB"], tr_B_pred=init["trB"],
            device=device,
        )
        pcc_refined = compute_pcc(
            bm=bm,
            pose_A_gt=gt_pose_A, go_A_gt=gt["goA"], tr_A_gt=gt["trA"], betas_A=betas_A_t,
            pose_B_gt=gt_pose_B, go_B_gt=gt["goB"], tr_B_gt=gt["trB"], betas_B=betas_B_t,
            pose_A_pred=refinedA.cpu(), go_A_pred=go_A_ref, tr_A_pred=tr_A_ref,
            pose_B_pred=refinedB.cpu(), go_B_pred=go_B_ref, tr_B_pred=tr_B_ref,
            device=device,
        )

        bev_metrics.update({f"pcc_{k}": v for k, v in pcc_bev.items()})
        refined_metrics.update({f"pcc_{k}": v for k, v in pcc_refined.items()})
        accumulator.add(l_prior, bev_metrics, refined_metrics)

        csv_path = os.path.join(out_dir, f"{frame_id}_metrics_lprior_{l_prior}.csv")
        save_metrics_csv(csv_path, frame_id, cfg.lambda_data, l_prior, bev_metrics, refined_metrics)
        tqdm.write(f"Saved CSV to: {csv_path}")

        tqdm.write(f"\n=== GT comparison  {pair}/{category}/cam{cam_id}/{frame_id}  (prior={l_prior}) ===")
        tqdm.write(f"{'Metric':<22} {'Init':>12} {'Refined':>12} {'Gain':>12} {'Status':>10}")
        tqdm.write("-" * 76)
        for k in bev_metrics.keys():
            bev_v, ref_v = bev_metrics[k], refined_metrics[k]
            gain = bev_v - ref_v
            tqdm.write(f"{k:<22} {bev_v:>12.2f} {ref_v:>12.2f} {gain:>+12.2f} "
                       f"{'better' if gain > 0 else 'worse' if gain < 0 else 'same':>10}")


        label = f"{pair}/{category}/cam{cam_id}/{frame_id} l={l_prior}"

        fut = viz_pool.submit(
            _viz_task,
            label=label,
            out_dir=out_dir,
            frame_id=frame_id,
            l_prior=l_prior,
            image_path=cfg.image_path(pair, category, frame_id, cam_id),
            gt_npz_path=cfg.gt_npz_path(pair, category, frame_id),
            camera_npz_path=cfg.camera_npz_path(pair, category),
            cam_id=cam_id,
            init_poseA_np=_to_np(init["poseA"]),
            init_poseB_np=_to_np(init["poseB"]),
            init_go_A_np=_to_np(init["goA"]),
            init_go_B_np=_to_np(init["goB"]),
            init_tr_A_np=_to_np(init["trA"]),
            init_tr_B_np=_to_np(init["trB"]),
            init_betasA_np=_to_np(init["betasA"]),
            init_betasB_np=_to_np(init["betasB"]),
            refinedA_np=_to_np(refinedA),
            refinedB_np=_to_np(refinedB),
            go_A_np=_to_np(go_A_ref),
            go_B_np=_to_np(go_B_ref),
            tr_A_np=_to_np(tr_A_ref),
            tr_B_np=_to_np(tr_B_ref),
            betasA_np=_to_np(init["betasA"]),
            betasB_np=_to_np(init["betasB"]),
        )
        viz_futures[fut] = label
        fut.add_done_callback(lambda f: print(f"\n[VIZ FAILED] {f.exception()}") if f.exception() else None)

    refine_bar.close()

    for p in gpu_procs:
        p.join()

    n_viz_fail = 0
    viz_bar = tqdm(total=len(viz_futures), desc="Visualizing",
                   unit="frame", dynamic_ncols=True)

    for fut in as_completed(viz_futures):
        label = viz_futures[fut]
        try:
            tqdm.write(fut.result())
        except Exception as exc:
            n_viz_fail += 1
            tqdm.write(f"[VIZ ERROR] {label}: {exc}")
        finally:
            viz_bar.set_postfix(viz_fail=n_viz_fail, refresh=False)
            viz_bar.update(1)

    viz_bar.close()
    viz_pool.shutdown(wait=False)

    print(f"\nFinished: {n_ok} ok, {n_fail} failed, "
          f"{n_viz_fail} viz errors, {n_skipped} skipped "
          f"({len(tasks) + n_skipped} total discovered).")

    accumulator.print_summary()
    accumulator.save_summary(cfg.out_vis_dir, cfg.lambda_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BEV Refinement Pipeline")
    parser.add_argument("--pair", type=str, help="Debug mode: Specify pair (e.g. pair13)")
    parser.add_argument("--cat", type=str, help="Debug mode: Specify category (e.g. basketball13)")
    parser.add_argument("--cam", type=int, help="Debug mode: Specify camera ID (e.g. 4)")
    parser.add_argument("--frame", type=str, help="Debug mode: Specify frame ID (e.g. 000071)")
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional experiment folder name under out_vis_dir (e.g. cinn_v2_openpose_replace).",
    )

    args = parser.parse_args()

    debug_target = None
    if args.pair and args.cat and args.cam is not None and args.frame:
        debug_target = (args.pair, args.cat, args.cam, args.frame)

    main(debug_target=debug_target, run_name=args.run_name)