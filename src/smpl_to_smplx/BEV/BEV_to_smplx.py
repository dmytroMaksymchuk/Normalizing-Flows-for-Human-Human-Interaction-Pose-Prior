import glob
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from smplx import SMPL
import trimesh
from tqdm import tqdm

# ── make evaluation.utils importable ─────────────────────────────────────────
PROJECT_ROOT = Path("E:/TUDelft/Thesis")
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.utils import build_windowed_test_split

# ── Config ────────────────────────────────────────────────────────────────────

HI4D_ROOT          = r"E:\TuDelft\Thesis\Hi4D"
SMPL_MODEL_FOLDER  = r"C:\TU_Delft\Thesis\dmytro-2025\external\smplx_repo\models"

REPO_ROOT          = r"C:\TU_Delft\Thesis\dmytro-2025\external\smplx_repo"
PYTHON_EXE         = r"C:\TU_Delft\Thesis\dmytro-2025\.venv_py10\Scripts\python.exe"
TEMPLATE_CFG       = os.path.join(REPO_ROOT, "config_files", "smpl2smplx_template.yaml")

# ── Windowed test-split parameters (must match automate_Hi4D_BEV.py) ─────────
TEST_RATIO   = 0.1
VAL_RATIO    = 0.1
SPLIT_SEED   = 13
WINDOW_SIZE  = 30
INCLUDE_PATS = ("smplx*.npz",)

ONLY_PAIRS: list[str]   = []
ONLY_SEQS: list[str]    = []
ONLY_CAMERAS: list[str] = ["4", "40", "64"]

# ── Parallelism ───────────────────────────────────────────────────────────────
# Stage 1/3: I/O + numpy/torch threads (GIL is released for numpy ops).
# Stage 2: concurrent transfer_model subprocesses. Keep low if GPU is shared.
STAGE1_WORKERS = 6
STAGE2_WORKERS = 5
STAGE3_WORKERS = 4

STAGE2_SKIP_COMPLETED: bool = False
STAGE2_MERGE_WINDOWS: bool = False



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smpl_model_path = os.path.join(SMPL_MODEL_FOLDER, "smpl", "SMPL_NEUTRAL.pkl")

# ── Global SMPL model — loaded once, reused by all stage-1 workers ────────────
# Previously this was instantiated inside process_bev_npz_verts_from_BEV,
# meaning one expensive model load per NPZ file. Now it's done once at startup.
_smpl_faces: np.ndarray | None = None

def _init_smpl():
    global _smpl_faces
    if _smpl_faces is None:
        m = SMPL(model_path=smpl_model_path, gender="neutral", batch_size=1).to(device)
        faces = m.faces
        if hasattr(faces, "cpu"):
            faces = faces.cpu().numpy()
        _smpl_faces = np.asarray(faces, dtype=np.int64)

# ── Test-frame map ────────────────────────────────────────────────────────────

def get_test_frame_map(hi4d_root: str) -> dict[tuple[str, str], set[int]]:
    test_ds = build_windowed_test_split(
        hi4d_root=hi4d_root,
        test_ratio=TEST_RATIO,
        val_ratio=VAL_RATIO,
        split_seed=SPLIT_SEED,
        window_size=WINDOW_SIZE,
        include_patterns=INCLUDE_PATS,
        exclude_patterns=(),
    )

    frame_map: dict[tuple[str, str], set[int]] = defaultdict(set)
    for subset in test_ds.datasets:
        inner_ds = subset.dataset
        first_sample = inner_ds[subset.indices[0]]
        parts = first_sample.frame_id.split("/")
        key = (parts[0], parts[1])
        for idx in subset.indices:
            frame_map[key].add(int(inner_ds[idx].frame_id.split("/")[-1]))
    return dict(frame_map)


# ── Discovery ─────────────────────────────────────────────────────────────────

def discover_runs(
    hi4d_root: Path,
    frame_map: dict[tuple[str, str], set[int]],
) -> list[tuple[str, str, str]]:
    runs = []
    for (pair_name, seq_name) in sorted(frame_map.keys()):
        bev_test_root = hi4d_root / pair_name / seq_name / "BEV_test"
        if not bev_test_root.is_dir():
            print(f"[SKIP] No BEV_test dir for {pair_name}/{seq_name}", flush=True)
            continue
        for cam_dir in sorted(bev_test_root.iterdir()):
            if not cam_dir.is_dir():
                continue
            camera_id = cam_dir.name
            if ONLY_CAMERAS and camera_id not in ONLY_CAMERAS:
                continue
            bev_out = cam_dir / "bev_out"
            if not bev_out.is_dir() or not any(bev_out.glob("*.npz")):
                print(f"[SKIP] Empty bev_out: {bev_out}", flush=True)
                continue
            runs.append((pair_name, seq_name, camera_id))
    return runs


def get_paths(pair_name: str, seq_name: str, camera_id: str) -> dict[str, Path]:
    base = Path(HI4D_ROOT) / pair_name / seq_name / "BEV_test" / camera_id
    return {
        "bev_out":   base / "bev_out",
        "obj":       base / "obj",
        "smplx":     base / "smplx",
        "smplx_npz": base / "smplx_npz",
    }


# ── Stage 1: BEV NPZ → SMPL OBJ ──────────────────────────────────────────────

R_X180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)

def _process_one_npz(npz_path: str, out_dir: str) -> str | None:
    """Process a single NPZ file. Returns error string or None on success."""
    try:
        data = np.load(npz_path, allow_pickle=True)
        results = data["results"].item()

        os.makedirs(out_dir, exist_ok=True)
        frame_name = os.path.splitext(os.path.basename(npz_path))[0]

        verts_all = results["verts"] + results["cam_trans"][:, None, :]
        if hasattr(verts_all, "cpu"):
            verts_all = verts_all.cpu().numpy()
        verts_all = verts_all @ R_X180.T

        for i in range(len(verts_all)):
            mesh = trimesh.Trimesh(vertices=verts_all[i], faces=_smpl_faces, process=False)
            mesh.export(os.path.join(out_dir, f"{frame_name}_person{i}.obj"))
        return None
    except Exception as e:
        return f"{npz_path}: {e}"


def stage1_all_runs(runs: list[tuple[str, str, str]]):
    """Collect every NPZ→OBJ task across all runs and dispatch in parallel."""
    print("\n=== Stage 1: BEV NPZ → SMPL OBJ (all runs, parallel) ===")

    # Build the flat task list: (npz_path, obj_dir)
    tasks: list[tuple[str, str]] = []
    for pair_name, seq_name, camera_id in runs:
        paths = get_paths(pair_name, seq_name, camera_id)
        npz_files = sorted(glob.glob(
            os.path.join(str(paths["bev_out"]), "**", "*.npz"), recursive=True
        ))
        obj_dir = str(paths["obj"])
        for npz_path in npz_files:
            tasks.append((npz_path, obj_dir))

    print(f"Total NPZ files across all runs: {len(tasks)}")

    errors = []
    with ThreadPoolExecutor(max_workers=STAGE1_WORKERS) as pool:
        futures = {pool.submit(_process_one_npz, npz, obj_dir): npz
                   for npz, obj_dir in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="stage1"):
            err = fut.result()
            if err:
                errors.append(err)
                print(f"[WARN] Failed: {err}")

    print(f"Stage 1 done — {len(tasks) - len(errors)}/{len(tasks)} succeeded.")
    return errors


# ── Stage 2: SMPL OBJ → SMPLX PKL (via transfer_model) ──────────────────────

def _run_transfer_model(cfg_path: str, label: str) -> tuple[str, int]:
    """Run one transfer_model subprocess. Returns (label, returncode)."""
    result = subprocess.run(
        [PYTHON_EXE, "-m", "transfer_model", "--exp-cfg", cfg_path],
        cwd=REPO_ROOT,   # replaces the global os.chdir — safe for concurrent calls
    )
    return label, result.returncode


def _stage2_is_complete(obj_dir: Path, smplx_dir: Path) -> bool:
    """Done when smplx/ has at least as many PKLs as obj_dir has OBJs."""
    obj_count = len(list(obj_dir.glob("*.obj")))
    pkl_count = len(list(smplx_dir.glob("*.pkl")))
    return obj_count > 0 and pkl_count >= obj_count


def _merged_paths(pair_name: str, seq_name: str, camera_id: str) -> dict[str, Path]:
    """Paths for the merged job that covers all windows of a (pair, seq, camera)."""
    base = Path(HI4D_ROOT) / pair_name / seq_name / "BEV_test" / camera_id
    return {
        "merged_obj":   base / "obj_merged",
        "merged_smplx": base / "smplx_merged",
    }


def stage2_all_runs(runs: list[tuple[str, str, str]]):
    print("\n=== Stage 2: SMPL OBJ → SMPLX PKL (all runs, concurrent) ===")
    if STAGE2_SKIP_COMPLETED:
        print("[INFO] STAGE2_SKIP_COMPLETED=True — already-finished runs will be skipped.")
    if STAGE2_MERGE_WINDOWS:
        print("[INFO] STAGE2_MERGE_WINDOWS=True — windows merged per (pair/seq/cam) job.")

    with open(TEMPLATE_CFG, "r") as f:
        template_txt = f.read()

    if STAGE2_MERGE_WINDOWS:
        # Group runs by (pair, seq, camera) — each group becomes ONE transfer_model job.
        # Key: (pair_name, seq_name, camera_id) → list of per-window obj/ paths
        from itertools import groupby
        group_map: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
        for pair_name, seq_name, camera_id in runs:
            paths = get_paths(pair_name, seq_name, camera_id)
            group_map[(pair_name, seq_name, camera_id)].append(paths["obj"])

        job_list: list[tuple[str, str]] = []
        skipped_runs: list[str] = []

        for (pair_name, seq_name, camera_id), obj_dirs in sorted(group_map.items()):
            mp = _merged_paths(pair_name, seq_name, camera_id)
            merged_obj   = mp["merged_obj"]
            merged_smplx = mp["merged_smplx"]
            label = f"{pair_name}/{seq_name}/cam{camera_id}"

            merged_smplx.mkdir(parents=True, exist_ok=True)

            if STAGE2_SKIP_COMPLETED and _stage2_is_complete(merged_obj, merged_smplx):
                print(f"[SKIP] Already complete: {label}")
                skipped_runs.append(label)
                continue

            # Merge: symlink (or copy) all OBJs from every window into merged_obj/
            merged_obj.mkdir(parents=True, exist_ok=True)
            for obj_dir in obj_dirs:
                for obj_file in obj_dir.glob("*.obj"):
                    link = merged_obj / obj_file.name
                    if not link.exists():
                        try:
                            link.symlink_to(obj_file.resolve())
                        except OSError:
                            # Symlinks may require elevated perms on Windows;
                            # fall back to hard links then copy.
                            try:
                                os.link(obj_file, link)
                            except OSError:
                                import shutil
                                shutil.copy2(obj_file, link)

            obj_count = len(list(merged_obj.glob("*.obj")))
            print(f"[MERGE] {label}: {obj_count} OBJs from {len(obj_dirs)} window(s)")

            safe_name = f"{pair_name}_{seq_name}_cam{camera_id}_merged"
            cfg_path = os.path.join(REPO_ROOT, "config_files", f"smpl2smplx_{safe_name}.yaml")
            txt = template_txt
            txt = txt.replace("__DATA_FOLDER__",   str(merged_obj).replace("\\", "/"))
            txt = txt.replace("__OUTPUT_FOLDER__", str(merged_smplx).replace("\\", "/"))
            with open(cfg_path, "w") as f:
                f.write(txt)
            job_list.append((cfg_path, label))

    else:
        # Original per-window behaviour
        job_list = []
        skipped_runs = []
        for pair_name, seq_name, camera_id in runs:
            paths = get_paths(pair_name, seq_name, camera_id)
            os.makedirs(paths["smplx"], exist_ok=True)
            label = f"{pair_name}/{seq_name}/cam{camera_id}"

            if STAGE2_SKIP_COMPLETED and _stage2_is_complete(paths["obj"], paths["smplx"]):
                print(f"[SKIP] Already complete: {label}")
                skipped_runs.append(label)
                continue

            safe_name = f"{pair_name}_{seq_name}_cam{camera_id}"
            cfg_path = os.path.join(REPO_ROOT, "config_files", f"smpl2smplx_{safe_name}.yaml")
            txt = template_txt
            txt = txt.replace("__DATA_FOLDER__",   str(paths["obj"]).replace("\\", "/"))
            txt = txt.replace("__OUTPUT_FOLDER__", str(paths["smplx"]).replace("\\", "/"))
            with open(cfg_path, "w") as f:
                f.write(txt)
            job_list.append((cfg_path, label))

    print(f"Skipped (already done): {len(skipped_runs)}")
    print(f"Launching {len(job_list)} transfer_model job(s) "
          f"with up to {STAGE2_WORKERS} in parallel …")

    failures = []
    with ThreadPoolExecutor(max_workers=STAGE2_WORKERS) as pool:
        futures = {pool.submit(_run_transfer_model, cfg, lbl): lbl
                   for cfg, lbl in job_list}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="stage2"):
            label, code = fut.result()
            if code != 0:
                print(f"[ERROR] transfer_model failed (code {code}): {label}")
                failures.append(label)
            else:
                print(f"[DONE] {label}")

    print(f"Stage 2 done — {len(job_list) - len(failures)}/{len(job_list)} ran, "
          f"{len(skipped_runs)} skipped, {len(failures)} failed.")
    return failures


# ── Stage 3: SMPLX PKL → SMPLX NPZ ──────────────────────────────────────────

def to_numpy_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_smplx_pkl(fpath):
    try:
        with open(fpath, "rb") as f:
            d = pickle.load(f)
    except EOFError:
        print(f"[WARN] Corrupt or empty pkl, skipping: {fpath}")
        return None
    return {k: to_numpy_cpu(d[k]).astype(np.float32)
            for k in ("body_pose", "global_orient", "transl", "betas")}


def extract_person_from_data(data, idx=None):
    bp = data["body_pose"]
    if bp.ndim == 2:
        return bp, data["global_orient"].reshape(3), data["transl"].reshape(3), data["betas"].reshape(-1)
    if bp.ndim == 3:
        if idx is None:
            raise ValueError("Need batch index for batched PKL")
        return bp[idx], data["global_orient"][idx], data["transl"][idx], data["betas"][idx]
    raise ValueError(f"Unexpected body_pose shape: {bp.shape}")


def _stage3_one_run(pair_name: str, seq_name: str, camera_id: str) -> tuple[str, int, int]:
    paths = get_paths(pair_name, seq_name, camera_id)
    label = f"{pair_name}/{seq_name}/cam{camera_id}"
    out_dir = Path(paths["smplx_npz"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use merged smplx folder if merging was active
    if STAGE2_MERGE_WINDOWS:
        smplx_dir = _merged_paths(pair_name, seq_name, camera_id)["merged_smplx"]
    else:
        smplx_dir = paths["smplx"]

    pkls = sorted(smplx_dir.glob("*.pkl"))
    # ... rest unchanged
    if not pkls:
        return label, 0, 0

    loaded = [(p, load_smplx_pkl(p)) for p in pkls]
    loaded = [(p, d) for p, d in loaded if d is not None]
    if not loaded:
        return label, 0, 0

    batched_mode = (loaded[0][1]["body_pose"].ndim == 3)
    frame_map_local: dict[str, list] = defaultdict(list)

    if batched_mode:
        usable = min(loaded[0][1]["body_pose"].shape[0], len(loaded))
        for global_idx, (p, d) in enumerate(loaded[:usable]):
            parts = p.stem.rsplit("_person", 1)
            if len(parts) != 2:
                continue
            try:
                person_id = int(parts[1])
            except ValueError:
                continue
            bp, go, tr, be = extract_person_from_data(d, idx=global_idx)
            frame_map_local[parts[0]].append((person_id, bp, go, tr, be))
    else:
        for p, d in loaded:
            parts = p.stem.rsplit("_person", 1)
            if len(parts) != 2:
                continue
            try:
                person_id = int(parts[1])
            except ValueError:
                continue
            bp, go, tr, be = extract_person_from_data(d)
            frame_map_local[parts[0]].append((person_id, bp, go, tr, be))

    saved = skipped = 0
    for frame_name, people in sorted(frame_map_local.items()):
        people = sorted(people, key=lambda x: x[0])
        if len(people) < 2:
            skipped += 1
            continue
        np.savez_compressed(
            out_dir / f"{frame_name}.npz",
            body_pose=np.stack([x[1] for x in people]),
            global_orient=np.stack([x[2] for x in people]),
            transl=np.stack([x[3] for x in people]),
            betas=np.stack([x[4] for x in people]),
        )
        saved += 1

    return label, saved, skipped


def stage3_all_runs(runs: list[tuple[str, str, str]]):
    """Run PKL→NPZ for all runs in parallel."""
    print("\n=== Stage 3: SMPLX PKL → SMPLX NPZ (all runs, parallel) ===")

    total_saved = total_skipped = 0
    with ThreadPoolExecutor(max_workers=STAGE3_WORKERS) as pool:
        futures = {pool.submit(_stage3_one_run, p, s, c): (p, s, c)
                   for p, s, c in runs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="stage3"):
            label, saved, skipped = fut.result()
            print(f"  {label}: {saved} saved, {skipped} skipped")
            total_saved += saved
            total_skipped += skipped

    print(f"Stage 3 done — {total_saved} total frames saved, {total_skipped} skipped.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import argparse
    global ONLY_PAIRS, ONLY_SEQS, ONLY_CAMERAS

    # 1. Setup argument parsing to override configs from the command line
    parser = argparse.ArgumentParser(description="Process BEV to SMPLX.")
    parser.add_argument("--pairs", nargs="*", default=ONLY_PAIRS, help="Specific pairs to process (e.g. pair14 pair22)")
    parser.add_argument("--seqs", nargs="*", default=ONLY_SEQS, help="Specific sequences to process (e.g. dance2)")
    parser.add_argument("--cameras", nargs="*", default=ONLY_CAMERAS, help="Specific cameras to process (e.g. 4 40 64)")
    args = parser.parse_args()

    # Update global variables so discover_runs() uses the correct cameras

    ONLY_PAIRS = args.pairs
    ONLY_SEQS = args.seqs
    ONLY_CAMERAS = args.cameras

    hi4d_root = Path(HI4D_ROOT)
    if not hi4d_root.exists():
        print(f"[ERROR] HI4D_ROOT does not exist: {hi4d_root}")
        sys.exit(1)

    print("Building windowed test split …", flush=True)
    frame_map = get_test_frame_map(str(hi4d_root))
    if not frame_map:
        print("[ERROR] No test sequences found.")
        sys.exit(1)

    # 2. Filter the map to only include specified pairs and sequences
    filtered_map = {}
    for (pair, seq), frames in frame_map.items():
        if ONLY_PAIRS and pair not in ONLY_PAIRS:
            continue
        if ONLY_SEQS and seq not in ONLY_SEQS:
            continue
        filtered_map[(pair, seq)] = frames
    frame_map = filtered_map

    if not frame_map:
        print("[ERROR] No sequences matched the ONLY_PAIRS / ONLY_SEQS filters.")
        sys.exit(1)

    pairs_summary: dict[str, list[str]] = defaultdict(list)
    for (pair, seq), frames in sorted(frame_map.items()):
        pairs_summary[pair].append(f"{seq}: {len(frames)} frame(s)")
    print(f"\nTest sequences across {len(pairs_summary)} pair(s):")
    for pair, entries in sorted(pairs_summary.items()):
        print(f"  {pair}/")
        for entry in entries:
            print(f"    {entry}")

    # The discover_runs function already filters out ONLY_CAMERAS
    runs = discover_runs(hi4d_root, frame_map)
    if not runs:
        print("No BEV outputs found.")
        return
    print(f"\nDiscovered {len(runs)} run(s):")
    for pair_name, seq_name, camera_id in runs:
        print(f"  - {pair_name}/{seq_name} / camera {camera_id}")

    # Load SMPL once before any stage-1 work
    print("\nLoading SMPL model …")
    _init_smpl()

    # stage1_errors  = stage1_all_runs(runs)
    stage2_failures = stage2_all_runs(runs)
    stage3_all_runs(runs)

    print("\n=== Summary ===")
    # print(f"Stage 1: {len(stage1_errors)} NPZ error(s)")
    print(f"Stage 2: {len(stage2_failures)} subprocess failure(s)")
    if stage2_failures:
        for lbl in stage2_failures:
            print(f"  - {lbl}")


if __name__ == "__main__":
    main()