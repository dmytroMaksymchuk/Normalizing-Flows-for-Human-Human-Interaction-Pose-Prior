from dataclasses import dataclass, fields
import re
from pathlib import Path

import yaml


@dataclass
class BEVRefineConfig:

    # ── Fixed paths ────────────────────────────────────────────────
    vposer_dir: str = r"../../../external/vposer/V02_05"
    smplx_npz:  str = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    # ── Model ─────────────────────────────────────────────────────────────────
    #cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\aug_online_64_6_window-30_cinn_proxemics\best-epoch=080-val/loss_total=9.4367.ckpt"

    #Trained on Inter-x
    cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\output\trained_models\cinn_proxemics\interx_cond_128_8_window-30_cinn_proxemics\best-epoch=091-val/loss_total=-75.3491-v1.ckpt"

    
    # cinn_ckpt_path: str = (
    #     r"../../train/output/trained_models/cinn_proxemics/act-norm_perm_merge_ELU_64_6_window-30_cinn_proxemics/"
    #     r"best-epoch=067-val/loss_total=9.2877.ckpt"
    # )
    # cinn_ckpt_path: str = r"C:\TU_Delft\Thesis\dmytro-2025\src\train\output\trained_models\cinn_proxemics" \
    #     r"\tr_go_upweighted_64_6_window-30_cinn_proxemics" \
    #     r"\best-epoch=099-val/loss_total=-52.7389.ckpt"
    num_betas: int = 16
    cinn_n_layers: int = 8
    cinn_hidden_dim: int = 128
    use_cond_encoder: bool = True
    use_cond_base: str = "linear"  # Must match training: "linear" for Inter-X, "mlp" for older models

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
    out_vis_dir: str = r"./output/tpose/BEV_refine_simultaneous_augmented"
    run_name: str | None = "added_openpose"

    # ── Optimization parameters ───────────────────────────────────────────────
    lambda_data:   float = 0.01
    
    lambda_priors: tuple = (0.0,)
    lambda_vposer: float = 0.1 # 1e-1  
    lambda_betas:  float = 0.1 #1e-3  # Body shape regularization (toward mean shape)
    use_openpose_loss: bool = True
    openpose_loss_mode: str = "replace"  # "aux" | "replace"
    lambda_openpose: float = 1.0
    openpose_conf_threshold: float = 0.2
    openpose_use_confidence_weights: bool = True
    steps:         int   = 500
    lr:            float = 1e-3
    lr_go:         float = 1e-2
    lr_tr:         float = 1e-2
    lr_betas:      float = 1e-2  
    grad_clip:     float = 0.0
    verbose_every: int   = 10

    # ── Lambda Prior Scheduling ───────────────────────────────────────────────
    lambda_prior_schedule: str = "two_stage_cosine"  # "constant" | "cosine" | "two_stage_cosine"
    lambda_prior_final_ratio: float = 0.8   # final multiplier (1.0 at start, this at end)
    lambda_prior_plateau_steps: int = 400   # for two_stage_cosine: steps with no decay
    lambda_prior_min: float | None = None   # optional absolute minimum (None = no clamp)

    # OpenPose JSON discovery
    openpose_rel_patterns: tuple[str, ...] = (
        "{pair}/{category}/openpose/{cam_id}/{frame_short}_keypoints.json",
        "{pair}/{category}/openpose/{cam_id}/{frame_short}.json",
        "{pair}/{category}/images/{cam_id}/openpose_json/{frame_short}_keypoints.json",
        "{pair}/{category}/images/{cam_id}/json/{frame_short}_keypoints.json",
    )

    init_mode: str = "bev"  # "bev" | "tpose"
    

    def __post_init__(self):
        repo_root = Path(__file__).resolve().parents[3]
        config_dir = Path(__file__).resolve().parent
        self.vposer_dir = str(self._resolve_path(self.vposer_dir, repo_root, config_dir))
        self.smplx_npz = str(self._resolve_path(self.smplx_npz, repo_root, config_dir))
        self.cinn_ckpt_path = str(self._resolve_path(self.cinn_ckpt_path, repo_root, config_dir))
        self.dataset_root = str(self._resolve_path(self.dataset_root, repo_root, config_dir))

        base_out_dir = self._resolve_path(self.out_vis_dir, repo_root, config_dir)
        if not self.run_name:
            self.run_name = self._default_run_name()
        self.out_vis_dir = str(base_out_dir / self.run_name)

    @staticmethod
    def _slugify(value: str) -> str:
        value = value.strip().lower()
        value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value)
        value = re.sub(r"_+", "_", value).strip("_")
        return value or "run"

    @staticmethod
    def _fmt_float(value: float) -> str:
        return str(value).replace("-", "m").replace("+", "p").replace(".", "d")

    def _default_run_name(self) -> str:
        ckpt = Path(self.cinn_ckpt_path)
        model_tag = self._slugify(f"{ckpt.parent.name}_{ckpt.stem}")
        op_tag = self._slugify(self.openpose_loss_mode if self.use_openpose_loss else "openpose_off")
        ldata_tag = self._fmt_float(self.lambda_data)
        lprior_tag = "-".join(self._fmt_float(float(x)) for x in self.lambda_priors)

        return self._slugify(
            f"{model_tag}_op-{op_tag}_ld-{ldata_tag}_lp-{lprior_tag}"
        )

    @staticmethod
    def _resolve_path(path_value: str, repo_root: Path, config_dir: Path) -> Path:
        p = Path(path_value)
        if p.is_absolute():
            return p

        cand_cfg = (config_dir / p).resolve()
        if cand_cfg.exists():
            return cand_cfg

        cand_repo = (repo_root / p).resolve()
        if cand_repo.exists():
            return cand_repo

        return p

    @classmethod
    def from_yaml(cls, config_path: str | None = None, **overrides):
        """Build a config from YAML plus explicit overrides.

        Unknown keys are ignored so config files can carry extra notes without
        breaking the runtime.
        """
        payload: dict = {}
        if config_path:
            path = Path(config_path)
            if not path.is_file():
                raise FileNotFoundError(config_path)
            payload.update(yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {})

        payload.update(overrides)

        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in payload.items() if k in valid_fields}

        # Normalize common list-valued settings back to tuples.
        for key in ("cam_ids", "target_window_indices", "include_pairs", "exclude_pairs", "include_categories", "exclude_categories", "include_frames", "exclude_frames", "openpose_rel_patterns", "lambda_priors"):
            if key in filtered and isinstance(filtered[key], list):
                filtered[key] = tuple(filtered[key])
        

        return cls(**filtered)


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

    def openpose_json_candidates(self, pair: str, category: str, frame_id: str, cam_id: int) -> list[Path]:
        frame_short = frame_id[:6]
        out: list[Path] = []
        root = Path(self.dataset_root)
        for rel in self.openpose_rel_patterns:
            out.append(root / rel.format(
                pair=pair,
                category=category,
                cam_id=cam_id,
                frame_id=frame_id,
                frame_short=frame_short,
            ))
        return out

    def openpose_json_path(self, pair: str, category: str, frame_id: str, cam_id: int) -> str | None:
        for cand in self.openpose_json_candidates(pair, category, frame_id, cam_id):
            if cand.is_file():
                return str(cand)
        return None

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