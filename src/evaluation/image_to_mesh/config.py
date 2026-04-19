from dataclasses import dataclass, field
from pathlib import Path

from evaluation.utils import build_windowed_test_split


@dataclass
class BEVRefineConfig:

    # ── Fixed paths (don't change) ────────────────────────────────────────────
    vposer_dir: str = r"../../../external/vposer/V02_05"
    smplx_npz:  str = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    # ── Model ─────────────────────────────────────────────────────────────────
    # cinn_ckpt_path: str = (
    #     r"../../train/output/trained_models/cinn_proxemics/act-norm_perm_merge_ELU_64_6_window-30_cinn_proxemics/"
    #     r"best-epoch=067-val/loss_total=9.2877.ckpt"
    # )
    cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\src\train\output\trained_models\cinn_proxemics" \
        r"\tr_go_upweighted_64_6_window-30_cinn_proxemics" \
        r"\best-epoch=099-val/loss_total=-52.7389.ckpt"
    num_betas: int = 16
    cinn_n_layers: int = 6
    cinn_hidden_dim: int = 64

    # ── Dataset root ──────────────────────────────────────────────────────────
    dataset_root: str = r"E:\TUDelft\Thesis\Hi4D"

    # Camera ids to include. Leave empty to include all discovered cameras.
    cam_ids: tuple[int, ...] = (4, 40, 64)
    target_window_indices: tuple[int, ...] = (10, 20)

    include_pairs: tuple[str, ...] = ()
    exclude_pairs: tuple[str, ...] = ()

    include_categories: tuple[str, ...] = ()
    exclude_categories: tuple[str, ...] = ()

    include_frames: tuple[str, ...] = ()
    exclude_frames: tuple[str, ...] = ()

    path_to_bev = "*/*/bev_test/*/smplx_npz"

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

    def _bev_npz_dir(self, pair: str, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / pair / category / "bev_test" / str(cam_id) / "smplx_npz"

    def _bev_camera_npz_dir(self, pair: str, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / pair / category / "bev_test" / str(cam_id) / "bev_out"

    def _gt_npz_dir(self, pair: str, category: str) -> Path:
        return Path(self.dataset_root) / pair / category / "smplx_npz"

    def _camera_npz_path(self, pair: str, category: str) -> Path:
        return Path(self.dataset_root) / pair / category / "cameras" / "rgb_cameras.npz"

    def _image_dir(self, pair: str, category: str, cam_id: int) -> Path:
        return Path(self.dataset_root) / pair / category / "images" / str(cam_id)

    def bev_npz_path(self, pair: str, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._bev_npz_dir(pair, category, cam_id) / f"{frame_id}.npz")

    def bev_camera_npz_path(self, pair: str, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._bev_camera_npz_dir(pair, category, cam_id) / f"{frame_id}.npz")

    def gt_npz_path(self, pair: str, category: str, frame_id: str) -> str:
        return str(self._gt_npz_dir(pair, category) / f"{frame_id[:6]}.npz")

    def camera_npz_path(self, pair: str, category: str) -> str:
        return str(self._camera_npz_path(pair, category))

    def image_path(self, pair: str, category: str, frame_id: str, cam_id: int) -> str:
        return str(self._image_dir(pair, category, cam_id) / f"{frame_id[:6]}.jpg")

    def frame_out_dir(self, pair: str, category: str, cam_id: int, frame_id: str) -> str:
        return str(Path(self.out_vis_dir) / pair / category / str(cam_id) / frame_id)

    # ── Discovery ─────────────────────────────────────────────────────────────

    def discover_runs(self) -> list[tuple[str, str, int, str]]:
        """
        Return [(pair, category, cam_id, frame_id), ...] for every frame that has:
          - a BEV SMPLX NPZ  ({pair}/{category}/bev_test/{cam_id}/smplx_npz/{frame_id}.npz)
          - a matching GT NPZ ({pair}/{category}/smplx_npz/{frame_id}.npz)

        Filtered by:
            include_pairs        / exclude_pairs
            cam_ids              / (empty = all cameras)
            include_categories   / exclude_categories
            include_frames       / exclude_frames
        """
        root = Path(self.dataset_root)
        runs: list[tuple[str, str, int, str]] = []

        # Walk {pair}/{category}/bev_test/{cam_id}/smplx_npz
        for bev_npz_dir in sorted(root.glob(self.path_to_bev)):
            if not bev_npz_dir.is_dir():
                continue

            cam_id_str = bev_npz_dir.parts[-2]
            category   = bev_npz_dir.parts[-4]
            pair       = bev_npz_dir.parts[-5]

            # Camera filter
            try:
                cam_id = int(cam_id_str)
            except ValueError:
                continue
            if self.cam_ids and cam_id not in self.cam_ids:
                continue

            # Pair filters
            if self.include_pairs and pair not in self.include_pairs:
                continue
            if pair in self.exclude_pairs:
                continue

            # Category filters
            if self.include_categories and category not in self.include_categories:
                continue
            if category in self.exclude_categories:
                continue

            gt_npz_dir = self._gt_npz_dir(pair, category)

            for bev_npz in sorted(bev_npz_dir.glob("*.npz")):
                frame_id = bev_npz.stem
                gt_frame_id = frame_id[:6]

                # Frame filters
                if self.include_frames and gt_frame_id not in self.include_frames:
                    continue
                if gt_frame_id in self.exclude_frames:
                    continue

                if not (gt_npz_dir / f"{gt_frame_id}.npz").exists():
                    continue

                runs.append((pair, category, cam_id, frame_id))

        return runs

    def discover_runs_windowed(self) -> list[tuple[str, str, int, str]]:
        """
        Alternative discovery that reconstructs the 30-frame window split,
        selects specific frame indices from each window based on self.target_window_indices,
        and yields runs matching all filters.
        """
        import sys
        from pathlib import Path

        # Ensure evaluation.utils is importable based on dataset_root
        project_root = Path(self.dataset_root).parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        # --> Use the slow-but-correct ConcatDataset method
        from evaluation.utils import build_windowed_test_split

        # 1. Rebuild the exact test split
        test_ds = build_windowed_test_split(
            hi4d_root=self.dataset_root,
            test_ratio=0.1,
            val_ratio=0.1,
            split_seed=13,
            window_size=30,
            include_patterns=("smplx_npz/*.npz",),
            exclude_patterns=(),
        )

        # 2. Extract selected frames from each window using our config variable
        selected_frames = set()

        # --> FIX: Unpack subset correctly — subset.dataset and subset.indices
        for subset in test_ds.datasets:
            inner_ds = subset.dataset
            for offset in self.target_window_indices:
                if offset < len(subset.indices):
                    actual_idx = subset.indices[offset]
                    sample = inner_ds[actual_idx]

                    # sample.frame_id format: "pair02/talk02/000042"
                    parts = sample.frame_id.split("/")
                    s_pair, s_category, s_frame = parts[0], parts[1], parts[-1]

                    selected_frames.add((s_pair, s_category, s_frame))

        # 3. Discover runs and filter against the selected window frames
        root = Path(self.dataset_root)
        runs: list[tuple[str, str, int, str]] = []

        for bev_npz_dir in sorted(root.glob(self.path_to_bev)):
            if not bev_npz_dir.is_dir():
                continue

            cam_id_str = bev_npz_dir.parts[-2]
            category = bev_npz_dir.parts[-4]
            pair = bev_npz_dir.parts[-5]

            try:
                cam_id = int(cam_id_str)
            except ValueError:
                continue

            if self.cam_ids and cam_id not in self.cam_ids:
                continue
            if self.include_pairs and pair not in self.include_pairs:
                continue
            if pair in self.exclude_pairs:
                continue
            if self.include_categories and category not in self.include_categories:
                continue
            if category in self.exclude_categories:
                continue

            gt_npz_dir = self._gt_npz_dir(pair, category)

            for bev_npz in sorted(bev_npz_dir.glob("*.npz")):
                frame_id = bev_npz.stem
                gt_frame_id = frame_id[:6]

                if (pair, category, gt_frame_id) not in selected_frames:
                    continue

                if self.include_frames and gt_frame_id not in self.include_frames:
                    continue
                if gt_frame_id in self.exclude_frames:
                    continue

                if not (gt_npz_dir / f"{gt_frame_id}.npz").exists():
                    continue

                runs.append((pair, category, cam_id, frame_id))

        return runs