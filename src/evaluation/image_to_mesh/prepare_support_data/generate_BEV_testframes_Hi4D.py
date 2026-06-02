import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import defaultdict
from src.evaluation.utils import build_windowed_test_split
from utils.config import load_config

SKIP_COMPLETED: bool = True


def _bev_is_complete(output_dir: Path, expected_frame_count: int) -> bool:
    """Done when bev_out/ contains at least as many NPZ files as expected frames."""
    if not output_dir.is_dir():
        return False
    existing = len(list(output_dir.glob("*.npz")))
    return existing >= expected_frame_count

# Step 1: Discover test frames across Hi4D
def get_test_frame_map(cfg: dict) -> dict[tuple[str, str], set[int]]:
    """Return {(pair_name, seq_name): {frame_number, ...}} for the entire
    windowed test split across all pairs.

    Frame numbers are integers (e.g. 42 for "000042.jpg").
    They are extracted from sample["frame_id"] which returns a string like: 
        "pair02/talk02/000042"

    """
    test_ds = build_windowed_test_split(
        hi4d_root=cfg.get("hi4d_root"),
        test_ratio=cfg.get("test_ratio"),
        val_ratio=cfg.get("val_ratio"),
        split_seed=cfg.get("split_seed"),
        window_size=cfg.get("window_size"),
        include_patterns=cfg.get("include_patterns"),
        exclude_patterns=(),
    )

    frame_map: dict[tuple[str, str], set[int]] = defaultdict(set)

    for subset in test_ds.datasets:
        inner_ds = subset.dataset
        first_sample = inner_ds[subset.indices[0]]
        frame_id: str = first_sample.frame_id   # e.g. "pair02/talk02/000042"
        parts = frame_id.split("/")
        s_pair, s_seq = parts[0], parts[1]
        key = (s_pair, s_seq)

        for idx in subset.indices:
            sample = inner_ds[idx]
            fid: str = sample.frame_id
            frame_map[key].add(int(fid.split("/")[-1]))

    return dict(frame_map)

def run_bev_for_frames(
    hi4d_root: Path,
    pair_name: str,
    seq_name: str,
    camera_id: str,
    frame_numbers: set[int],
    show_items: str = "bev_out,bev_vis",
) -> int:
    """Copy only the test-split frames to a temporary directory, run BEV on
    that directory, write results to BEV_test/, then clean up the temp dir."""

    src_cam_dir = hi4d_root / pair_name / seq_name / "images" / camera_id
    if not src_cam_dir.is_dir():
        print(f"[SKIP] Source camera dir not found: {src_cam_dir}", flush=True)
        return 0

    output_dir = hi4d_root / pair_name / seq_name / "BEV_test" / camera_id / "bev_out"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a temporary directory and copy only the test frames there (BEV requires a directory of images as input).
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
            f"--show_items={show_items}",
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


    if result.returncode != 0:
        print(
            f"[ERROR] BEV exited with code {result.returncode} "
            f"for {pair_name}/{seq_name}/{camera_id}",
            flush=True,
        )
    else:
        print(f"[DONE]  {pair_name}/{seq_name}/{camera_id}", flush=True)

    return result.returncode


def main() -> None:
    cfg = load_config()
    hi4d_root = Path(cfg.get("hi4d_root"))

    if not hi4d_root.exists():
        print(f"[ERROR] HI4D_ROOT does not exist: {hi4d_root}")
        sys.exit(1)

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

    if cfg.get("only_cameras"):
        print(f"\nRestricting to cameras: {cfg['only_cameras']}")
    else:
        print("\nUsing all cameras found on disk.")

    # Run BEV per pair × sequence × camera 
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
            if cfg.get("only_cameras") and camera_id not in cfg["only_cameras"]:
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

    # Summary 
    print(f"\n{'='*60}")
    print(f"Finished: {total - len(failures)}/{total} run(s) succeeded.")
    if failures:
        print("Failed runs:")
        for p, s, c in failures:
            print(f"  - {p}/{s} / camera {c}")
        sys.exit(1)


if __name__ == "__main__":
    main()
