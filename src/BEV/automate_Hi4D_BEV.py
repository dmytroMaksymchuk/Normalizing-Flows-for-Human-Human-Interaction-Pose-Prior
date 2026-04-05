"""
BEV batch runner for HI4D dataset.

Auto-discovers all categories and camera IDs under DATASET_ROOT.
Expected structure:
  {DATASET_ROOT}/{category}/images/{camera_id}/*.png

Output is written to:
  {DATASET_ROOT}/{category}/bev_test/bev_out/
"""

import subprocess
import sys
from pathlib import Path

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

DATASET_ROOT = "D:/Hi4D/pair00"

SHOW_ITEMS = "mesh,pj2d,j3d,mesh_bird_view,mesh_side_view,center_conf,rotate_mesh"

# Optional: restrict to specific categories or camera IDs.
# Leave as empty list [] to process everything found.
ONLY_CATEGORIES = ["hug00"]
ONLY_CAMERAS    = ["4"]   # e.g. ["0", "4"]

# ──────────────────────────────────────────────
# Discovery
# ──────────────────────────────────────────────

def discover_runs(root: Path) -> list[tuple[str, str]]:
    runs = []
    images_dirs = sorted(root.glob("*/images/*/"))
    for cam_dir in images_dirs:
        if not cam_dir.is_dir():
            continue
        camera_id = cam_dir.name
        category  = cam_dir.parent.parent.name

        # Only include dirs that actually contain image files
        has_images = any(cam_dir.glob("*.png")) or any(cam_dir.glob("*.jpg"))
        if not has_images:
            continue

        if ONLY_CATEGORIES and category not in ONLY_CATEGORIES:
            continue
        if ONLY_CAMERAS and camera_id not in ONLY_CAMERAS:
            continue

        runs.append((category, camera_id))
    return runs

# ──────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────

def run_bev(root: Path, category: str, camera_id: str) -> int:
    base       = root / category
    input_dir  = base / "images" / camera_id
    output_dir = base / "bev_test" / camera_id / "bev_out"

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "bev",
        "-m", "video",
        "-i", str(input_dir),
        "-o", str(output_dir),
        f"--show_items={SHOW_ITEMS}",
    ]

    print(f"\n{'='*60}", flush=True)
    print(f"[RUN]   category={category}  camera={camera_id}", flush=True)
    print(f"        input  → {input_dir}", flush=True)
    print(f"        output → {output_dir}", flush=True)
    print(f"        cmd    → {' '.join(cmd)}", flush=True)
    print(f"{'='*60}", flush=True)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] BEV exited with code {result.returncode} for {category}/{camera_id}", flush=True)
    else:
        print(f"[DONE]  {category}/{camera_id}", flush=True)

    return result.returncode


def main():
    root = Path(DATASET_ROOT)
    if not root.exists():
        print(f"[ERROR] DATASET_ROOT does not exist: {root}")
        sys.exit(1)

    runs = discover_runs(root)

    if not runs:
        print(f"No camera folders with images found under: {root}")
        print("Check that the structure is {category}/images/{camera_id}/*.png")
        sys.exit(1)

    print(f"Discovered {len(runs)} run(s):")
    for cat, cam in runs:
        print(f"  {cat} / camera {cam}")

    failures = []
    for category, camera_id in runs:
        code = run_bev(root, category, camera_id)
        if code != 0:
            failures.append((category, camera_id))

    print(f"\n{'='*60}")
    print(f"Finished: {len(runs) - len(failures)}/{len(runs)} succeeded.")
    if failures:
        print("Failed runs:")
        for cat, cam in failures:
            print(f"  - {cat} / camera {cam}")
        sys.exit(1)


if __name__ == "__main__":
    main()