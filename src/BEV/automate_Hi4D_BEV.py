import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import defaultdict

# ── make evaluation.utils importable ─────────────────────────────────────────
PROJECT_ROOT = Path("E:/TUDelft/Thesis")   # adjust if your project root differs
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.utils import build_windowed_test_split

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these
# ──────────────────────────────────────────────────────────────────────────────

# Root directory that contains pair02/, pair03/, … (used by build_windowed_test_split)
HI4D_ROOT = "E:/TUDelft/Thesis/Hi4D"

# Camera IDs to include.  Set to [] to run on every camera found on disk.
ONLY_CAMERAS: list[str] = ["4", "40", "64"]

# BEV visualisation items
SHOW_ITEMS = "mesh,pj2d,j3d,mesh_bird_view,mesh_side_view,center_conf,rotate_mesh"

# ── Windowed test-split parameters (must match training-time settings) ────────
TEST_RATIO   = 0.1
VAL_RATIO    = 0.1
SPLIT_SEED   = 13
WINDOW_SIZE  = 30
INCLUDE_PATS = ("smplx*.npz",)

SKIP_COMPLETED: bool = True


def _bev_is_complete(output_dir: Path, expected_frame_count: int) -> bool:
    """Done when bev_out/ contains at least as many NPZ files as expected frames."""
    if not output_dir.is_dir():
        return False
    existing = len(list(output_dir.glob("*.npz")))
    return existing >= expected_frame_count

# ──────────────────────────────────────────────────────────────────────────────
# Step 1: extract {(pair_name, seq_name) -> set[frame_int]} from test split
# ──────────────────────────────────────────────────────────────────────────────

def get_test_frame_map(hi4d_root: str) -> dict[tuple[str, str], set[int]]:
    """Return {(pair_name, seq_name): {frame_number, ...}} for the entire
    windowed test split across all pairs.

    Frame numbers are integers (e.g. 42 for "000042.jpg").
    They are extracted from sample["frame_id"] which returns a string like
    "pair02/talk02/000042" — no reliance on internal dataset attributes.

    Tip: if loading samples proves slow (Hi4DMultiSequence reads large npz
    files), swap the inner loop for a direct attribute lookup such as
        frame_num = int(inner_ds.files[idx].stem)
    or  frame_num = inner_ds.frame_ids[idx]
    if those attributes exist on your Hi4DMultiSequence class.
    """
    test_ds = build_windowed_test_split(
        hi4d_root=hi4d_root,
        test_ratio=TEST_RATIO,
        val_ratio=VAL_RATIO,
        split_seed=SPLIT_SEED,
        window_size=WINDOW_SIZE,
        include_patterns=INCLUDE_PATS,
        exclude_patterns=(),
    )

    # Use defaultdict so we can safely union frames from multiple windows
    # that belong to the same (pair, sequence).
    frame_map: dict[tuple[str, str], set[int]] = defaultdict(set)

    # ConcatDataset.datasets is a list of Subset objects —
    # each Subset wraps one Hi4DMultiSequence (= one sequence).
    for subset in test_ds.datasets:
        inner_ds = subset.dataset   # Hi4DMultiSequence for one sequence

        # ── Identify pair / sequence from the first sampled frame_id ─────────
        first_sample = inner_ds[subset.indices[0]]
        frame_id: str = first_sample.frame_id   # e.g. "pair02/talk02/000042"
        parts = frame_id.split("/")
        s_pair, s_seq = parts[0], parts[1]
        key = (s_pair, s_seq)

        # ── Collect every test frame number from this window's indices ────────
        for idx in subset.indices:
            sample = inner_ds[idx]
            fid: str = sample.frame_id
            frame_map[key].add(int(fid.split("/")[-1]))

    return dict(frame_map)


# ──────────────────────────────────────────────────────────────────────────────
# Step 2: stage test frames and run BEV
# ──────────────────────────────────────────────────────────────────────────────

def run_bev_for_frames(
    hi4d_root: Path,
    pair_name: str,
    seq_name: str,
    camera_id: str,
    frame_numbers: set[int],
) -> int:
    """Copy only the test-split frames to a temporary directory, run BEV on
    that directory, write results to BEV_test/, then clean up the temp dir."""

    src_cam_dir = hi4d_root / pair_name / seq_name / "images" / camera_id
    if not src_cam_dir.is_dir():
        print(f"[SKIP] Source camera dir not found: {src_cam_dir}", flush=True)
        return 0

    output_dir = hi4d_root / pair_name / seq_name / "BEV_test" / camera_id / "bev_out"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stage only the relevant frames in a temporary directory.
    # TemporaryDirectory is cleaned up automatically on exit.
    with tempfile.TemporaryDirectory(prefix="bev_stage_") as tmp_str:
        tmp_dir = Path(tmp_str)

        copied = 0
        missing = []
        for frame_num in sorted(frame_numbers):
            fname = f"{frame_num:06d}.jpg"
            src = src_cam_dir / fname
            if src.exists():
                shutil.copy2(src, tmp_dir / fname)
                copied += 1
            else:
                missing.append(fname)

        if missing:
            print(
                f"[WARN] {len(missing)} frame(s) not found on disk for "
                f"{pair_name}/{seq_name}/{camera_id}  (e.g. {missing[0]})",
                flush=True,
            )

        if copied == 0:
            print(
                f"[SKIP] No matching frames found for "
                f"{pair_name}/{seq_name}/{camera_id}",
                flush=True,
            )
            return 0

        cmd = [
            "bev",
            "-m", "video",
            "-i", str(tmp_dir),
            "-o", str(output_dir),
            f"--show_items={SHOW_ITEMS}",
        ]

        print(f"\n{'='*60}", flush=True)
        print(
            f"[RUN]  pair={pair_name}  seq={seq_name}  "
            f"camera={camera_id}  frames={copied}",
            flush=True,
        )
        print(f"  staged input → {tmp_dir}", flush=True)
        print(f"  output       → {output_dir}", flush=True)
        print(f"  cmd          → {' '.join(cmd)}", flush=True)
        print(f"{'='*60}", flush=True)

        result = subprocess.run(cmd)

    # tmp_dir is deleted here (end of `with` block)

    if result.returncode != 0:
        print(
            f"[ERROR] BEV exited with code {result.returncode} "
            f"for {pair_name}/{seq_name}/{camera_id}",
            flush=True,
        )
    else:
        print(f"[DONE]  {pair_name}/{seq_name}/{camera_id}", flush=True)

    return result.returncode


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    hi4d_root = Path(HI4D_ROOT)

    if not hi4d_root.exists():
        print(f"[ERROR] HI4D_ROOT does not exist: {hi4d_root}")
        sys.exit(1)

    # ── Build the test-frame map ──────────────────────────────────────────────
    print("Building windowed test split …", flush=True)
    frame_map = get_test_frame_map(str(hi4d_root))

    if not frame_map:
        print(
            "[ERROR] No test sequences found.\n"
            "        Check that HI4D_ROOT is correct and that "
            "build_windowed_test_split() finds sequences."
        )
        sys.exit(1)

    # Group by pair for a readable summary
    pairs_summary: dict[str, list[str]] = defaultdict(list)
    for (pair, seq), frames in sorted(frame_map.items()):
        pairs_summary[pair].append(f"{seq}: {len(frames)} frame(s)")

    print(f"\nTest sequences across {len(pairs_summary)} pair(s):")
    for pair, entries in sorted(pairs_summary.items()):
        print(f"  {pair}/")
        for entry in entries:
            print(f"    {entry}")

    if ONLY_CAMERAS:
        print(f"\nRestricting to cameras: {ONLY_CAMERAS}")
    else:
        print("\nUsing all cameras found on disk.")

    # ── Run BEV per pair × sequence × camera ─────────────────────────────────
    failures: list[tuple[str, str, str]] = []
    total = 0

    for (pair_name, seq_name), frame_numbers in sorted(frame_map.items()):
        images_root = hi4d_root / pair_name / seq_name / "images"
        if not images_root.is_dir():
            print(
                f"[SKIP] No images/ dir for {pair_name}/{seq_name}",
                flush=True,
            )
            continue

        cam_dirs = sorted(d for d in images_root.iterdir() if d.is_dir())
        for cam_dir in cam_dirs:
            camera_id = cam_dir.name
            if ONLY_CAMERAS and camera_id not in ONLY_CAMERAS:
                continue

            output_dir = hi4d_root / pair_name / seq_name / "BEV_test" / camera_id / "bev_out"

            if SKIP_COMPLETED and _bev_is_complete(output_dir, len(frame_numbers)):
                print(
                    f"[SKIP] Already complete ({len(list(output_dir.glob('*.npz')))} NPZ): "
                    f"{pair_name}/{seq_name}/{camera_id}",
                    flush=True,
                )
                continue

            total += 1
            code = run_bev_for_frames(
                hi4d_root, pair_name, seq_name, camera_id, frame_numbers
            )
            if code != 0:
                failures.append((pair_name, seq_name, camera_id))

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Finished: {total - len(failures)}/{total} run(s) succeeded.")
    if failures:
        print("Failed runs:")
        for p, s, c in failures:
            print(f"  - {p}/{s} / camera {c}")
        sys.exit(1)


if __name__ == "__main__":
    main()
