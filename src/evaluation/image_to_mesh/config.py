from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BEVRefineConfig:

    # ── Fixed paths (don't change) ────────────────────────────────────────────
    vposer_dir: str = r"../../../external/vposer/V02_05"
    smplx_npz:  str = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    # ── Model ─────────────────────────────────────────────────────────────────
    cinn_ckpt_path: str = (
        r"../../train/output/trained_models/cinn_proxemics/"
        r"best-epoch=099-val/loss_total=-48.2332.ckpt"
    )
    num_betas: int = 16

    # ── Dataset root ──────────────────────────────────────────────────────────
    dataset_root: str = r"D:/Hi4D/pair00"

    # Camera ids to include. Leave empty to include all discovered cameras.
    cam_ids: tuple[int, ...] = (52, )

    # ── Frame filters ─────────────────────────────────────────────────────────
    # Include only these categories (subfolder names under dataset_root).
    # Leave empty to include all discovered categories.
    include_categories: tuple[str, ...] = ("hug00",)

    # Exclude these categories even if they were discovered.
    exclude_categories: tuple[str, ...] = ()

    # Include only these frame ids (stem of the .npz filename, e.g. "000114").
    # Leave empty to include all frames found in the category.
    include_frames: tuple[str, ...] = ()

    # Exclude these frame ids.
    exclude_frames: tuple[str, ...] = ()

    # ── Output ────────────────────────────────────────────────────────────────
    out_vis_dir: str = r"./output/BEV_refine_simultaneous"

    # ── Optimization parameters ───────────────────────────────────────────────
    lambda_data:   float = 1e-4
    lambda_priors: tuple = (1e-2,)
    steps:         int   = 100
    lr:            float = 1e-2
    lr_go:         float = 1e-3
    lr_tr:         float = 1e-3
    grad_clip:     float = 0.0
    verbose_every: int   = 10

    # ── Path helpers ──────────────────────────────────────────────────────────

    def _bev_npz_dir(self, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / category / "bev_test" / str(cam_id) / "smplx_npz"

    def _bev_camera_npz_dir(self, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / category / "bev_test" / str(cam_id) / "bev_out"

    def _gt_npz_dir(self, category: str) -> Path:
        return Path(self.dataset_root) / category / "smplx_npz"

    def _camera_npz_path(self, category: str) -> Path:
        return Path(self.dataset_root) / category / "cameras" / "rgb_cameras.npz"

    def _image_dir(self, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / category / "images" / str(cam_id)

    def bev_npz_path(self, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._bev_npz_dir(category, cam_id) / f"{frame_id}.npz")

    def bev_camera_npz_path(self, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._bev_camera_npz_dir(category, cam_id) / f"{frame_id}.npz")

    def gt_npz_path(self, category: str, frame_id: str) -> str:
        return str(self._gt_npz_dir(category) / f"{frame_id[:6]}.npz")

    def camera_npz_path(self, category: str) -> str:
        return str(self._camera_npz_path(category))

    def image_path(self, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._image_dir(category, cam_id) / f"{frame_id[:6]}.jpg")

    def frame_out_dir(self, category: str, cam_id: int, frame_id: str) -> str:
        return str(Path(self.out_vis_dir) / category / str(cam_id) / frame_id)

    # ── Discovery ─────────────────────────────────────────────────────────────

    def discover_runs(self) -> list[tuple[str, int, str]]:
        """
        Return [(category, cam_id, frame_id), ...] for every frame that has:
          - a BEV SMPLX NPZ  ({category}/bev_test/{cam_id}/smplx_npz/{frame_id}.npz)
          - a matching GT NPZ ({category}/smplx_npz/{frame_id}.npz)

        Filtered by:
          cam_ids              / (empty = all cameras)
          include_categories   / exclude_categories
          include_frames       / exclude_frames
        """
        root = Path(self.dataset_root)
        runs: list[tuple[str, int, str]] = []

        # Walk {category}/bev_test/{cam_id}/smplx_npz
        for bev_npz_dir in sorted(root.glob("*/bev_test/*/smplx_npz")):
            if not bev_npz_dir.is_dir():
                continue

            cam_id_str = bev_npz_dir.parent.name
            category   = bev_npz_dir.parts[-4]

            # Camera filter
            try:
                cam_id = int(cam_id_str)
            except ValueError:
                continue
            if self.cam_ids and cam_id not in self.cam_ids:
                continue

            # Category filters
            if self.include_categories and category not in self.include_categories:
                continue
            if category in self.exclude_categories:
                continue

            gt_npz_dir = self._gt_npz_dir(category)

            for bev_npz in sorted(bev_npz_dir.glob("*.npz")):
                frame_id = bev_npz.stem

                # Frame filters
                if self.include_frames and frame_id not in self.include_frames:
                    continue
                if frame_id in self.exclude_frames:
                    continue

                gt_frame_id = frame_id[:6]
                # Only include if a matching GT exists
                if not (gt_npz_dir / f"{gt_frame_id}.npz").exists():
                    continue

                runs.append((category, cam_id, frame_id))

        return runs
