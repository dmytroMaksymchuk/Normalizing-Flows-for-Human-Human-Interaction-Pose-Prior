import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from evaluation.utils import build_windowed_test_split
from utils.config import load_config

SKIP_COMPLETED: bool = True
WRITE_IMAGES: bool = True


def _json_frames_present(json_dir: Path) -> set[int]:
    """Collect frame IDs from OpenPose JSON files in one output directory."""
    if not json_dir.is_dir():
        return set()

    frame_ids: set[int] = set()
    for p in json_dir.glob("*.json"):
        stem = p.stem
        if stem.endswith("_keypoints"):
            stem = stem[: -len("_keypoints")]
        if stem.isdigit():
            frame_ids.add(int(stem))
    return frame_ids


def _openpose_is_complete(json_dir: Path, expected_frames: set[int]) -> bool:
    """Done when every expected frame has a matching OpenPose JSON file."""
    if not expected_frames:
        return False
    present = _json_frames_present(json_dir)
    return expected_frames.issubset(present)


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
        test_ratio=cfg.get("test"),
        val_ratio=cfg.get("val_ratio"),
        split_seed=cfg.get("split_seed"),
        window_size=cfg.get("window_size"),
        include_patterns=tuple(cfg.get("include_pats", ("*.npz",))),
        exclude_patterns=(),
    )

    frame_map: dict[tuple[str, str], set[int]] = defaultdict(set)

    for subset in test_ds.datasets:
        inner_ds = subset.dataset
        first_sample = inner_ds[subset.indices[0]]
        frame_id: str = first_sample.frame_id
        parts = frame_id.split("/")
        pair_name, seq_name = parts[0], parts[1]
        key = (pair_name, seq_name)

        for idx in subset.indices:
            sample = inner_ds[idx]
            fid: str = sample.frame_id
            frame_map[key].add(int(fid.split("/")[-1]))

    return dict(frame_map)


def run_openpose_for_frames(
    hi4d_root: Path,
    openpose_root: Path,
    openpose_exe: Path,
    pair_name: str,
    seq_name: str,
    camera_id: str,
    frame_numbers: set[int],
    write_images: bool,
) -> int:
    """Copy only test frames to a temporary directory and run OpenPose once."""
    src_cam_dir = hi4d_root / pair_name / seq_name / "images" / camera_id
    if not src_cam_dir.is_dir():
        print(f"[SKIP] Source camera dir not found: {src_cam_dir}", flush=True)
        return 0

    json_out_dir = hi4d_root / pair_name / seq_name / "openpose" / camera_id
    img_out_dir = json_out_dir / "images"
    json_out_dir.mkdir(parents=True, exist_ok=True)
    if write_images:
        img_out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="openpose_stage_") as tmp_str:
        tmp_dir = Path(tmp_str)

        copied = 0
        missing: list[str] = []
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
                f"{pair_name}/{seq_name}/{camera_id} (e.g. {missing[0]})",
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
            str(openpose_exe),
            "--image_dir",
            str(tmp_dir),
            "--write_json",
            str(json_out_dir),
            "--display",
            "0",
        ]

        if write_images:
            cmd.extend(["--write_images", str(img_out_dir)])

        print(f"\n{'=' * 60}", flush=True)
        print(
            f"[RUN]  pair={pair_name}  seq={seq_name}  "
            f"camera={camera_id}  frames={copied}",
            flush=True,
        )
        print(f"  staged input -> {tmp_dir}", flush=True)
        print(f"  output json  -> {json_out_dir}", flush=True)
        if write_images:
            print(f"  output image -> {img_out_dir}", flush=True)
        print(f"  cmd          -> {' '.join(cmd)}", flush=True)
        print(f"  cwd          -> {openpose_root}", flush=True)
        print(f"{'=' * 60}", flush=True)

        result = subprocess.run(cmd, cwd=openpose_root)

    if result.returncode != 0:
        print(
            f"[ERROR] OpenPose exited with code {result.returncode} "
            f"for {pair_name}/{seq_name}/{camera_id}",
            flush=True,
        )
    else:
        print(f"[DONE]  {pair_name}/{seq_name}/{camera_id}", flush=True)

    return result.returncode


def main() -> None:
    cfg = load_config()

    hi4d_root_raw = cfg.get("hi4d_root", "")
    if not hi4d_root_raw:
        print("[ERROR] Missing 'hi4d_root' in config/defaults.yaml or config/local.yaml")
        sys.exit(1)

    hi4d_root = Path(hi4d_root_raw)
    if not hi4d_root.exists():
        print(f"[ERROR] hi4d_root does not exist: {hi4d_root}")
        sys.exit(1)

    openpose_root = Path(cfg.get("openpose_root", "external/openpose"))
    openpose_exe = openpose_root / "bin" / "OpenPoseDemo.exe"

    if not openpose_root.exists():
        print(f"[ERROR] OpenPose root does not exist: {openpose_root}")
        print("        Set 'openpose_root' in config/local.yaml if needed.")
        sys.exit(1)

    if not openpose_exe.exists():
        print(f"[ERROR] OpenPose executable not found: {openpose_exe}")
        print("        Expected OpenPoseDemo.exe under <openpose_root>/bin")
        sys.exit(1)

    frame_map = get_test_frame_map(cfg)
    if not frame_map:
        print(
            "[ERROR] No test sequences found.\n"
            "        Check hi4d_root and build_windowed_test_split settings."
        )
        sys.exit(1)

    pairs_summary: dict[str, list[str]] = defaultdict(list)
    for (pair, seq), frames in sorted(frame_map.items()):
        pairs_summary[pair].append(f"{seq}: {len(frames)} frame(s)")

    print(f"\nTest sequences across {len(pairs_summary)} pair(s):")
    for pair, entries in sorted(pairs_summary.items()):
        print(f"  {pair}/")
        for entry in entries:
            print(f"    {entry}")

    only_cameras = cfg.get("only_cameras")
    if only_cameras:
        print(f"\nRestricting to cameras: {only_cameras}")
    else:
        print("\nUsing all cameras found on disk.")

    print(f"OpenPose root: {openpose_root}")
    print(f"Write rendered images: {WRITE_IMAGES}")

    failures: list[tuple[str, str, str]] = []
    total = 0

    for (pair_name, seq_name), frame_numbers in sorted(frame_map.items()):
        images_root = hi4d_root / pair_name / seq_name / "images"
        if not images_root.is_dir():
            print(f"[SKIP] No images/ dir for {pair_name}/{seq_name}", flush=True)
            continue

        cam_dirs = sorted(d for d in images_root.iterdir() if d.is_dir())
        for cam_dir in cam_dirs:
            camera_id = cam_dir.name
            if only_cameras and camera_id not in only_cameras:
                continue

            json_out_dir = hi4d_root / pair_name / seq_name / "openpose" / camera_id
            if SKIP_COMPLETED and _openpose_is_complete(json_out_dir, frame_numbers):
                present_n = len(_json_frames_present(json_out_dir))
                print(
                    f"[SKIP] Already complete ({present_n} JSON): "
                    f"{pair_name}/{seq_name}/{camera_id}",
                    flush=True,
                )
                continue

            total += 1
            code = run_openpose_for_frames(
                hi4d_root=hi4d_root,
                openpose_root=openpose_root,
                openpose_exe=openpose_exe,
                pair_name=pair_name,
                seq_name=seq_name,
                camera_id=camera_id,
                frame_numbers=frame_numbers,
                write_images=WRITE_IMAGES,
            )
            if code != 0:
                failures.append((pair_name, seq_name, camera_id))

    print(f"\n{'=' * 60}")
    print(f"Finished: {total - len(failures)}/{total} run(s) succeeded.")
    if failures:
        print("Failed runs:")
        for pair_name, seq_name, camera_id in failures:
            print(f"  - {pair_name}/{seq_name} / camera {camera_id}")
        sys.exit(1)


if __name__ == "__main__":
    main()
