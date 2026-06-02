from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, SRC_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction
from train.CINN.datamodule import smplx_interaction_collate_batch

from data_augmentation.utils import axis_angle_to_matrix, matrix_to_axis_angle, write_combined_obj

try:
    from pytorch3d.ops import knn_points
    _HAS_P3D = True
except Exception:
    knn_points = None
    _HAS_P3D = False


class DataAugmentor:
    """
    Offline augmentation of Hi4D two-person SMPL-X interaction data.

    Pipeline per frame (run  for A→B, then for B→A):
        Step 1: Jitter z_A (VPoser latent), trA (translation), goA (orientation)
                while keeping person B fixed.
        Step 2: Detect contact vertex pairs (A - B within contact_threshold) using SMPL-X vertices.
        [Step 3 — contact-preservation optimisation]
        [Step 4 — interpenetration rejection]

    Output: .npz files with the same fields as the input Hi4D data,
            saved to output_root/augmented_<frame_id>.npz
    """

    EXCLUDE_DEFAULT = (
        # "pair10/argue10/smplx_npz/*.npz",
        # "pair13/*/smplx_npz/*.npz",
        # "pair17/*/smplx_npz/*.npz",
        # "pair23/highfive23/smplx_npz/*.npz",
        # "pair23/leg23/smplx_npz/*.npz",
    )

    def __init__(
        self,
        hi4d_root: str,
        output_root: str,
        smplx_npz: str,
        vposer_dir: str,
        device: str = "cuda",
        contact_threshold: float = 0.04,   # 5 cm
        sigma_z: float = 0.1,             # VPoser latent jitter (unit-normal space)
        sigma_trans: float = 0.05,        # root translation jitter [m]
        sigma_rot: float = 0.05,          # root orientation jitter [rad]
        num_betas: int = 16,
        batch_size: int = 64,             # frames processed simultaneously
        exclude_patterns: tuple = (),
        include_patterns: tuple = ("*/*/smplx_npz/*.npz", "*/smplx_npz/*.npz"),
        debug: bool = False,
        save_obj: bool = True,            # whether to save OBJ mesh files
        skip_contact_preserve: bool = False,  # skip heavy optimization step
        use_amp: bool = False,               # use mixed precision (autocast + GradScaler)
        skip_existing: bool = False,         # skip frames whose outputs already exist
        knn_backend: str = "pytorch3d",      # knn backend: pytorch3d or cdist
        pen_vertex_sample: int = 0,          # 0 = full mesh, else sample count
        pen_every_n: int = 1,                # compute penetration loss every N steps
        timing: bool = False,                # print per-stage timing
    ):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.debug_root = self.output_root / "debug" if debug else None
        if self.debug_root:
            self.debug_root.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(device)
        self.contact_threshold = contact_threshold
        self.sigma_z = sigma_z
        self.sigma_trans = sigma_trans
        self.sigma_rot = sigma_rot
        self.batch_size = batch_size
        self.debug = debug
        self.save_obj = save_obj
        self.skip_contact_preserve = skip_contact_preserve
        self.use_amp = use_amp
        self.skip_existing = skip_existing
        self.knn_backend = knn_backend
        self.pen_vertex_sample = pen_vertex_sample
        self.pen_every_n = max(1, int(pen_every_n))
        self.timing = timing
        self._timing_stats = {}

        vp, _ = load_model(
            vposer_dir,
            model_code=VPoser,
            remove_words_in_model_weights="vp_model.",
            disable_grad=True,
        )
        self.vposer = vp.to(self.device).eval()

        self.body_model = BodyModel(
            bm_fname=smplx_npz,
            num_betas=num_betas,
        ).to(self.device).eval()

        exclude = exclude_patterns if exclude_patterns else self.EXCLUDE_DEFAULT
        self.dataset = Hi4DMultiSequence(
            hi4d_root=hi4d_root,
            include_patterns=include_patterns,
            exclude_patterns=exclude,
        )

    def run(self, augmentations_per_frame: int = 3) -> None:
        """
        Iterate over all frames, augment each one augmentations_per_frame times
        """
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=smplx_interaction_collate_batch,
        )

        total_saved = 0
        for batch in tqdm(loader, desc="Augmenting frames"):
            print(f"[DataAugmentor] Processing batch of size {batch.poseA.shape[0]}")
            saved = self._process_batch(batch, augmentations_per_frame, n_steps=100)
            total_saved += saved

        print(f"[DataAugmentor] Done. Saved {total_saved} augmented samples to {self.output_root}")

    def run_smoke_test(self, augmentations_per_frame: int = 5, smoke_steps: int = 10) -> None:
        """Run the offline augmenter on a single frame for a quick sanity check."""
        if len(self.dataset) == 0:
            raise RuntimeError("Smoke test dataset is empty")

        first_sample = self.dataset[0]
        smoke_dataset = [first_sample]

        print(
            f"[DataAugmentor] Smoke test: running on 1 frame ({first_sample.frame_id}) "
            f"with target {augmentations_per_frame} augmentations"
        )

        loader = DataLoader(
            smoke_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=smplx_interaction_collate_batch,
        )

        total_saved = 0
        for batch in tqdm(loader, desc="Smoke test"):
            print(f"[DataAugmentor] Smoke batch size {batch.poseA.shape[0]}")
            total_saved += self._process_batch(batch, augmentations_per_frame, n_steps=smoke_steps)

        print(f"[DataAugmentor] Smoke test complete. Saved {total_saved} augmented samples.")

    # ──────────────────────────────────────────────
    # Internal: process one batch of frames
    # ──────────────────────────────────────────────

    def _process_batch(self, batch: SMPLX_Interaction, n_aug: int, n_steps: int = 100) -> int:
        saved = 0

        frame_ids = batch.frame_id

        active_indices = []
        skipped_existing = 0
        for i, fid in enumerate(frame_ids):
            fid_str = fid if isinstance(fid, str) else str(fid)
            if self.skip_existing and self._frame_results_exist(fid_str, n_aug):
                skipped_existing += 1
                print(f"[DataAugmentor] Skipping {fid_str}: {n_aug} augmented results already exist")
                continue
            active_indices.append(i)

        if not active_indices:
            if skipped_existing:
                print(f"[DataAugmentor] Batch fully skipped: {skipped_existing} frame(s) already complete")
            return 0

        poseA = batch.poseA[active_indices].to(self.device)
        poseB = batch.poseB[active_indices].to(self.device)
        goA = batch.goA[active_indices].to(self.device)
        goB = batch.goB[active_indices].to(self.device)
        trA = batch.trA[active_indices].to(self.device)
        trB = batch.trB[active_indices].to(self.device)
        betasA = batch.betasA[active_indices].to(self.device)
        betasB = batch.betasB[active_indices].to(self.device)
        frame_ids = [frame_ids[i] if isinstance(frame_ids[i], str) else str(frame_ids[i]) for i in active_indices]
        B = poseA.shape[0]

        t0 = self._timeit("vposer_encode")
        with torch.no_grad():
            zA = self.vposer.encode(poseA).mean
            zB = self.vposer.encode(poseB).mean
        self._timeit_end("vposer_encode", t0)

        t0 = self._timeit("smplx_fwd_base")
        vA, vB = self._get_vertices_batch(poseA, goA, trA, betasA,
                          poseB, goB, trB, betasB)
        self._timeit_end("smplx_fwd_base", t0)

        t0 = self._timeit("contact_detect")
        contact_pairs = self._detect_contact_pairs(vA, vB)
        self._timeit_end("contact_detect", t0)

        # ── Save originals once per frame ───────────────────────────────
        for i in range(B):
            fid = frame_ids[i]
            self._save_original(vA[i], vB[i], fid, contact_pairs[i])

        # ── Augmented samples ────────────────────────────────────────────
        for i in range(B):
            fid = frame_ids[i]
            iA_i, iB_i = contact_pairs[i]

            print(f"[DataAugmentor] Frame {fid}: {len(iA_i)} contact pairs")

            aug_idx = 0
            attempts = 0
            max_attempts = max(n_aug * 8, n_aug + 1)
            sigma_scale = 1.0

            while aug_idx < n_aug and attempts < max_attempts:
                attempts += 1

                t0 = self._timeit("jitter")
                aug_batch = self._jitter_batch(
                    zA[i:i + 1], zB[i:i + 1], goA[i:i + 1], goB[i:i + 1],
                    trA[i:i + 1], trB[i:i + 1], betasA[i:i + 1], betasB[i:i + 1],
                    sigma_scale=sigma_scale,
                )
                self._timeit_end("jitter", t0)

                self._save_pre_optim_obj(aug_batch, 0, aug_idx, fid, (iA_i, iB_i))

                # Skip heavy optimisation if requested or if there are no contact pairs
                if self.skip_contact_preserve or len(iA_i) == 0:
                    final_loss = float("nan")
                else:
                    t0 = self._timeit("contact_preserve")
                    aug_batch, final_loss = self._contact_preserve_batch(
                        aug_batch,
                        [contact_pairs[i]],
                        n_steps=n_steps,
                        debug=self.debug,
                        use_amp=self.use_amp,
                    )
                    self._timeit_end("contact_preserve", t0)


                t0 = self._timeit("smplx_fwd_aug")
                vA_aug, vB_aug = self._get_vertices_batch(
                    aug_batch["poseA"], aug_batch["goA"],
                    aug_batch["trA"], aug_batch["betasA"],
                    aug_batch["poseB"], aug_batch["goB"],
                    aug_batch["trB"], aug_batch["betasB"],
                )
                self._timeit_end("smplx_fwd_aug", t0)

                t0 = self._timeit("interpenetration")
                nA = self._compute_vertex_normals(vA_aug[0])
                nB = self._compute_vertex_normals(vB_aug[0])
                interpenetration = self._has_interpenetration(vA_aug[0], vB_aug[0], nB, nA)
                self._timeit_end("interpenetration", t0)

                if interpenetration:
                    print(f"Sample {fid} aug{aug_idx} rejected due to interpenetration (final_loss={final_loss:.6f})")
                    if self.debug_root:
                        self._save_debug_rejected(aug_batch, 0, aug_idx, fid, (iA_i, iB_i), final_loss)
                    sigma_scale *= 0.9
                    continue

                self._save_sample(aug_batch, 0, aug_idx, fid, (iA_i, iB_i))
                saved += 1
                aug_idx += 1


            if aug_idx < n_aug:
                print(f"[DataAugmentor] Frame {fid}: accepted {aug_idx}/{n_aug} after {attempts} attempts")

        if self.timing and self._timing_stats:
            stats = ", ".join(f"{k}={v:.2f}s" for k, v in self._timing_stats.items())
            print(f"[Timing] {stats}")
            self._timing_stats = {}

        return saved

    def _frame_results_exist(self, frame_id: str, n_aug: int) -> bool:
        """Return True when all expected augmented NPZ files already exist for a frame."""
        fid = Path(frame_id)
        aug_dir = self.output_root / fid.parent / "augmented"
        return all((aug_dir / f"{fid.stem}_aug{aug_idx}.npz").exists() for aug_idx in range(n_aug))

    def _timeit(self, key: str) -> float:
        if not self.timing:
            return 0.0
        return time.perf_counter()

    def _timeit_end(self, key: str, start: float) -> None:
        if not self.timing:
            return
        elapsed = time.perf_counter() - start
        self._timing_stats[key] = self._timing_stats.get(key, 0.0) + elapsed

    def _knn_1(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (min_dist, nearest_idx) for each x against y.
        x: [Vx, 3], y: [Vy, 3]
        """
        if self.knn_backend == "pytorch3d" and _HAS_P3D:
            dists, idx, _ = knn_points(x.unsqueeze(0), y.unsqueeze(0), K=1, return_nn=False)
            d = dists[0, :, 0].sqrt()
            i = idx[0, :, 0]
            return d, i

        D = torch.cdist(x, y)
        min_dist, nearest_idx = D.min(dim=1)
        return min_dist, nearest_idx

    def _save_original(
            self,
            vA: torch.Tensor,  # [V, 3] — already computed in _process_batch
            vB: torch.Tensor,  # [V, 3]
            frame_id: str,
            contact_pairs: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Save the original (unperturbed) frame as a combined OBJ for visual reference.

            Output: <output_root>/pair01/talk01/originals/smplx_obj/0042.obj
        """
        if not self.save_obj:
            return

        fid = Path(frame_id)
        seq_dir = fid.parent  # pair01/talk01
        frame_stem = fid.stem  # 0042

        obj_dir = self.output_root / seq_dir / "originals" / "smplx_obj"
        obj_dir.mkdir(parents=True, exist_ok=True)

        iA, iB = contact_pairs
        write_combined_obj(
            obj_dir / f"{frame_stem}.obj",
            vA, vB, self.body_model.f,
            contact_iA=iA,
            contact_iB=iB,
        )


    # Step 2: SMPL-X forward pass (batched)

    @torch.no_grad()
    def _get_vertices_batch(
        self,
        poseA, goA, trA, betasA,
        poseB, goB, trB, betasB,
    ):
        """
        Run SMPL-X forward pass for both persons.
        Returns vA [B, V, 3], vB [B, V, 3] in world space.
        """
        def _fwd(pose, go, tr, betas):
            # pose: [B, 21, 3] axis-angle → flatten to [B, 63]
            body_pose = pose.reshape(pose.shape[0], -1)
            out = self.body_model(
                pose_body=body_pose,
                root_orient=go,
                trans=tr,
                betas=betas,
            )
            return out.v  # [B, V, 3]

        vA = _fwd(poseA, goA, trA, betasA)
        vB = _fwd(poseB, goB, trB, betasB)
        return vA, vB

    # ──────────────────────────────────────────────
    # Step 2: Contact pair detection
    # ──────────────────────────────────────────────

    @torch.no_grad()
    def _detect_contact_pairs(
        self,
        vA: torch.Tensor,  # [B, V, 3]
        vB: torch.Tensor,  # [B, V, 3]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        For each frame, find vertex pairs (i in A, j in B) with distance < contact_threshold.
        Strategy: for each vertex in A, find its nearest vertex in B.
        Keep pairs where that nearest distance < threshold.

        Returns list of (iA, iB) index tensors per frame.
        For frames with no contact, returns empty tensors.
        """
        B, V, _ = vA.shape
        contact_pairs = []

        for b in range(B):
            min_dist_per_vA, nearest_vB = self._knn_1(vA[b], vB[b])

            close_mask = min_dist_per_vA < self.contact_threshold
            iA = close_mask.nonzero(as_tuple=True)[0]
            iB = nearest_vB[close_mask]

            contact_pairs.append((iA, iB))

        n_contact = [len(p[0]) for p in contact_pairs]
        print(f"[Contact Detection] Avg contact vertices per frame: {np.mean(n_contact):.1f}")
        return contact_pairs

    def _save_pre_optim_obj(
            self,
            aug_batch: dict,
            idx: int,
            aug_idx: int,
            frame_id: str,
            contact_pairs: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Save the jittered-but-not-yet-optimised pose as an OBJ for visual comparison.

            Output: <output_root>/pair01/talk01/augmented/smplx_obj/0042_aug3_pre_optim.obj
        """
        if not self.save_obj:
            return

        fid = Path(frame_id)
        seq_dir = fid.parent  # pair01/talk01
        frame_stem = fid.stem  # 0042

        obj_dir = self.output_root / seq_dir / "augmented" / "smplx_obj"
        obj_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            vA, vB = self._get_vertices_batch(
                aug_batch["poseA"][idx:idx + 1], aug_batch["goA"][idx:idx + 1],
                aug_batch["trA"][idx:idx + 1], aug_batch["betasA"][idx:idx + 1],
                aug_batch["poseB"][idx:idx + 1], aug_batch["goB"][idx:idx + 1],
                aug_batch["trB"][idx:idx + 1], aug_batch["betasB"][idx:idx + 1],
            )

        iA, iB = contact_pairs
        write_combined_obj(
            obj_dir / f"{frame_stem}_aug{aug_idx}_pre_optim.obj",
            vA[0], vB[0], self.body_model.f,
            contact_iA=iA,
            contact_iB=iB,
        )

    # ──────────────────────────────────────────────
    # Step 1: Jitter (batched)
    # ──────────────────────────────────────────────

    def _jitter_batch(
            self,
            zA, zB, goA, goB, trA, trB, betasA, betasB,
            sigma_scale: float = 1.0,
    ) -> dict:
        """Jitter both person A and person B poses."""
        zA_aug = zA + torch.randn_like(zA) * (self.sigma_z * sigma_scale)
        trA_aug = self._perturb_translation(trA, sigma=self.sigma_trans * sigma_scale)
        goA_aug = self._perturb_orientation(goA, self.sigma_rot * sigma_scale)

        zB_aug = zB + torch.randn_like(zB) * (self.sigma_z * sigma_scale)
        trB_aug = self._perturb_translation(trB, sigma=self.sigma_trans * sigma_scale)
        goB_aug = self._perturb_orientation(goB, self.sigma_rot * sigma_scale)

        with torch.no_grad():
            poseA_aug = self.vposer.decode(zA_aug)["pose_body"]
            poseB_aug = self.vposer.decode(zB_aug)["pose_body"]

        return {
            "poseA": poseA_aug, "poseB": poseB_aug,
            "goA": goA_aug, "goB": goB_aug,
            "trA": trA_aug, "trB": trB_aug,
            "betasA": betasA, "betasB": betasB,
        }

    def _perturb_translation(self, tr: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
        """
        Jitter root translation [B, 3] in X and Z only — no vertical (Y) displacement.
        SMPL-X convention: Y is up, XZ is the ground plane.
        """
        sigma = self.sigma_trans if sigma is None else float(sigma)
        noise = torch.zeros_like(tr)
        noise[:, 0] = torch.randn(tr.shape[0], device=self.device) * sigma  # X
        # noise[:, 1] = 0  — Y (vertical) left unchanged
        noise[:, 2] = torch.randn(tr.shape[0], device=self.device) * sigma  # Z
        return tr + noise

    def _perturb_orientation(self, go: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        Perturb root orientation [B, 3] by a small random rotation around the Y-axis only
        (yaw — which way the person is facing).
        SMPL-X convention: Y is up, so Ry(angle) is a pure horizontal turn.

        R_aug = R_y(delta_angle) @ R_orig
        """
        B = go.shape[0]

        angle = torch.randn(B, device=self.device) * sigma  # [B]
        cos_a = angle.cos()
        sin_a = angle.sin()
        zeros = torch.zeros(B, device=self.device)
        ones = torch.ones(B, device=self.device)

        # Ry(angle):
        # [ cos  0  sin ]
        # [  0   1   0  ]
        # [-sin  0  cos ]
        R_y = torch.stack([
            cos_a, zeros, sin_a,
            zeros, ones, zeros,
            -sin_a, zeros, cos_a,
        ], dim=-1).reshape(B, 3, 3)

        R_orig = axis_angle_to_matrix(go)
        R_aug = torch.bmm(R_y, R_orig)
        return matrix_to_axis_angle(R_aug)

    # Step 3: Contact-preservation optimisation (per batch)
    def _contact_preserve_batch(
            self,
            aug_batch: dict,
            contact_pairs: list[tuple[torch.Tensor, torch.Tensor]],
            lr: float = 2e-2,
            n_steps: int = 100,  
            lambda_reg_rigid: float = 0.1,
            lambda_reg_z: float = 1.0,
            contact_margin: float = 0.005,
            lambda_contact: float = 300.0,
            lambda_pen: float = 7000.0,  # stronger than contact — penetration is harder to tolerate
            penetration_eps: float = 0.001,  # 5mm — ignore surface grazing
            early_stop_loss: float = 3.0,
            early_stop_patience: int = 5,
            debug: bool = False,
            use_amp: bool = False,
        ) -> tuple[dict, float]:
        """
        Optimize both person A and B jointly to preserve contact while avoiding interpenetration.
        """
        aug_batch = {k: v.clone() for k, v in aug_batch.items()}
        B = aug_batch["poseA"].shape[0]

        # Encode both persons to get latent codes
        z_base_A = self.vposer.encode(aug_batch["poseA"]).mean.detach().clone()
        z_base_B = self.vposer.encode(aug_batch["poseB"]).mean.detach().clone()

        # Create optimization variables for both persons
        delta_xz_A = torch.zeros(B, 2, device=self.device, requires_grad=True)
        delta_yaw_A = torch.zeros(B, device=self.device, requires_grad=True)
        delta_z_A = torch.zeros_like(z_base_A, requires_grad=True)

        delta_xz_B = torch.zeros(B, 2, device=self.device, requires_grad=True)
        delta_yaw_B = torch.zeros(B, device=self.device, requires_grad=True)
        delta_z_B = torch.zeros_like(z_base_B, requires_grad=True)

        optimizer = torch.optim.Adam(
            [delta_xz_A, delta_yaw_A, delta_z_A, delta_xz_B, delta_yaw_B, delta_z_B],
            lr=lr,
        )

        # AMP scaler (optional)
        scaler = None
        if use_amp and (self.device.type == "cuda"):
            scaler = torch.cuda.amp.GradScaler()

        # Store base poses and rotations for both persons
        tr_base_A = aug_batch["trA"].detach().clone()
        R_base_A = axis_angle_to_matrix(aug_batch["goA"].detach().clone())

        tr_base_B = aug_batch["trB"].detach().clone()
        R_base_B = axis_angle_to_matrix(aug_batch["goB"].detach().clone())

        # Fixed vertex samples for penetration loss (optional)
        sample_idx_A = None
        sample_idx_B = None

        low_loss_steps = 0
        for step in range(n_steps):
            optimizer.zero_grad()

            use_autocast = use_amp and (self.device.type == "cuda")

            # ── Correct person A ────────────────────────────────────────────
            if use_autocast:
                with torch.cuda.amp.autocast():
                    delta_tr_A = torch.zeros(B, 3, device=self.device)
                    delta_tr_A[:, 0] = delta_xz_A[:, 0]
                    delta_tr_A[:, 2] = delta_xz_A[:, 1]
                    tr_corr_A = tr_base_A + delta_tr_A

                    cos_a_A = delta_yaw_A.cos()
                    sin_a_A = delta_yaw_A.sin()
                    zeros = torch.zeros(B, device=self.device)
                    ones = torch.ones(B, device=self.device)
                    R_delta_A = torch.stack([
                        cos_a_A, zeros, sin_a_A,
                        zeros, ones, zeros,
                        -sin_a_A, zeros, cos_a_A,
                    ], dim=-1).reshape(B, 3, 3)
                    go_corr_A = matrix_to_axis_angle(torch.bmm(R_delta_A, R_base_A))

                    z_corr_A = z_base_A + delta_z_A
                    pose_corr_A = self.vposer.decode(z_corr_A)["pose_body"].reshape(B, -1)

                    # ── Correct person B ────────────────────────────────────────────
                    delta_tr_B = torch.zeros(B, 3, device=self.device)
                    delta_tr_B[:, 0] = delta_xz_B[:, 0]
                    delta_tr_B[:, 2] = delta_xz_B[:, 1]
                    tr_corr_B = tr_base_B + delta_tr_B

                    cos_a_B = delta_yaw_B.cos()
                    sin_a_B = delta_yaw_B.sin()
                    R_delta_B = torch.stack([
                        cos_a_B, zeros, sin_a_B,
                        zeros, ones, zeros,
                        -sin_a_B, zeros, cos_a_B,
                    ], dim=-1).reshape(B, 3, 3)
                    go_corr_B = matrix_to_axis_angle(torch.bmm(R_delta_B, R_base_B))

                    z_corr_B = z_base_B + delta_z_B
                    pose_corr_B = self.vposer.decode(z_corr_B)["pose_body"].reshape(B, -1)
            else:
                delta_tr_A = torch.zeros(B, 3, device=self.device)
                delta_tr_A[:, 0] = delta_xz_A[:, 0]
                delta_tr_A[:, 2] = delta_xz_A[:, 1]
                tr_corr_A = tr_base_A + delta_tr_A

                cos_a_A = delta_yaw_A.cos()
                sin_a_A = delta_yaw_A.sin()
                zeros = torch.zeros(B, device=self.device)
                ones = torch.ones(B, device=self.device)
                R_delta_A = torch.stack([
                    cos_a_A, zeros, sin_a_A,
                    zeros, ones, zeros,
                    -sin_a_A, zeros, cos_a_A,
                ], dim=-1).reshape(B, 3, 3)
                go_corr_A = matrix_to_axis_angle(torch.bmm(R_delta_A, R_base_A))

                z_corr_A = z_base_A + delta_z_A
                pose_corr_A = self.vposer.decode(z_corr_A)["pose_body"].reshape(B, -1)

                # ── Correct person B ────────────────────────────────────────────
                delta_tr_B = torch.zeros(B, 3, device=self.device)
                delta_tr_B[:, 0] = delta_xz_B[:, 0]
                delta_tr_B[:, 2] = delta_xz_B[:, 1]
                tr_corr_B = tr_base_B + delta_tr_B

                cos_a_B = delta_yaw_B.cos()
                sin_a_B = delta_yaw_B.sin()
                R_delta_B = torch.stack([
                    cos_a_B, zeros, sin_a_B,
                    zeros, ones, zeros,
                    -sin_a_B, zeros, cos_a_B,
                ], dim=-1).reshape(B, 3, 3)
                go_corr_B = matrix_to_axis_angle(torch.bmm(R_delta_B, R_base_B))

                z_corr_B = z_base_B + delta_z_B
                pose_corr_B = self.vposer.decode(z_corr_B)["pose_body"].reshape(B, -1)

            # ── SMPL-X forward for both ─────────────────────────────────────
            out_A = self.body_model(
                pose_body=pose_corr_A,
                root_orient=go_corr_A,
                trans=tr_corr_A,
                betas=aug_batch["betasA"],
            )
            v_A = out_A.v  # [B, V, 3]

            out_B = self.body_model(
                pose_body=pose_corr_B,
                root_orient=go_corr_B,
                trans=tr_corr_B,
                betas=aug_batch["betasB"],
            )
            v_B = out_B.v  # [B, V, 3]

            # ── Contact and penetration losses ──────────────────────────────
            contact_loss = torch.tensor(0.0, device=self.device)
            pen_loss = torch.tensor(0.0, device=self.device)
            n_contact_frames = 0

            compute_pen = (self.pen_every_n == 1) or (step % self.pen_every_n == 0)

            if self.pen_vertex_sample > 0 and sample_idx_A is None:
                V = v_A.shape[1]
                sample_count = min(self.pen_vertex_sample, V)
                sample_idx_A = torch.randperm(V, device=self.device)[:sample_count]
                sample_idx_B = torch.randperm(V, device=self.device)[:sample_count]

            for b in range(B):
                # Contact preservation: maintain specified contact vertex pairs
                iA, iB = contact_pairs[b]
                if len(iA) > 0:
                    dist = (v_A[b][iA] - v_B[b][iB]).norm(dim=-1)
                    contact_loss = contact_loss + torch.clamp(dist - contact_margin, min=0).mean()
                    n_contact_frames += 1

                if compute_pen:
                    # Penetration loss: A verts inside B mesh
                    normals_B = self._compute_vertex_normals(v_B[b])
                    vA_query = v_A[b] if sample_idx_A is None else v_A[b][sample_idx_A]
                    min_dist_A_in_B, nearest_idx_A_in_B = self._knn_1(vA_query, v_B[b])

                    close_mask_A_in_B = min_dist_A_in_B < self.contact_threshold * 3
                    if close_mask_A_in_B.any():
                        nearest_points_B = v_B[b][nearest_idx_A_in_B[close_mask_A_in_B]]
                        nearest_normals_B = normals_B[nearest_idx_A_in_B[close_mask_A_in_B]]

                        diff_A_in_B = vA_query[close_mask_A_in_B] - nearest_points_B
                        dot_A_in_B = (diff_A_in_B * nearest_normals_B).sum(dim=-1)
                        pen_loss = pen_loss + torch.relu(-dot_A_in_B - penetration_eps).mean()

                    # Penetration loss: B verts inside A mesh
                    normals_A = self._compute_vertex_normals(v_A[b])
                    vB_query = v_B[b] if sample_idx_B is None else v_B[b][sample_idx_B]
                    min_dist_B_in_A, nearest_idx_B_in_A = self._knn_1(vB_query, v_A[b])

                    close_mask_B_in_A = min_dist_B_in_A < self.contact_threshold * 3
                    if close_mask_B_in_A.any():
                        nearest_points_A = v_A[b][nearest_idx_B_in_A[close_mask_B_in_A]]
                        nearest_normals_A = normals_A[nearest_idx_B_in_A[close_mask_B_in_A]]

                        diff_B_in_A = vB_query[close_mask_B_in_A] - nearest_points_A
                        dot_B_in_A = (diff_B_in_A * nearest_normals_A).sum(dim=-1)
                        pen_loss = pen_loss + torch.relu(-dot_B_in_A - penetration_eps).mean()

            if n_contact_frames > 0:
                contact_loss = contact_loss / n_contact_frames

            # Normalize penetration loss by batch size (only if computed)
            if compute_pen:
                pen_loss = pen_loss / B

            # Regularization on both persons
            reg_loss = (
                    lambda_reg_rigid * (delta_xz_A.pow(2).mean() + delta_yaw_A.pow(2).mean() +
                                        delta_xz_B.pow(2).mean() + delta_yaw_B.pow(2).mean())
                    + lambda_reg_z * (delta_z_A.pow(2).mean() + delta_z_B.pow(2).mean())
            )

            loss = contact_loss * lambda_contact + lambda_pen * pen_loss + reg_loss

            # Early stop
            if loss.item() <= early_stop_loss:
                low_loss_steps += 1
                if low_loss_steps >= early_stop_patience:
                    if debug:
                        print(f"Early stop at step {step}: loss {loss.item():.6f} <= {early_stop_loss}")
                    break
            else:
                low_loss_steps = 0

            if debug and (step % 10 == 0 or step == n_steps - 1):
                print(f"  Step {step}: contact={contact_loss.item():.6f} pen={pen_loss.item():.6f} reg={reg_loss.item():.6f} total={loss.item():.6f}")

            # Backprop and step (support AMP)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        final_loss = loss.item()

        # ── Write corrections back for both persons ──────────────────────────
        with torch.no_grad():
            # Person A
            delta_tr_A_final = torch.zeros(B, 3, device=self.device)
            delta_tr_A_final[:, 0] = delta_xz_A[:, 0]
            delta_tr_A_final[:, 2] = delta_xz_A[:, 1]
            aug_batch["trA"] = tr_base_A + delta_tr_A_final

            cos_a_A = delta_yaw_A.cos()
            sin_a_A = delta_yaw_A.sin()
            zeros = torch.zeros(B, device=self.device)
            ones = torch.ones(B, device=self.device)
            R_delta_A = torch.stack([
                cos_a_A, zeros, sin_a_A,
                zeros, ones, zeros,
                -sin_a_A, zeros, cos_a_A,
            ], dim=-1).reshape(B, 3, 3)
            aug_batch["goA"] = matrix_to_axis_angle(torch.bmm(R_delta_A, R_base_A))
            aug_batch["poseA"] = self.vposer.decode(z_base_A + delta_z_A)["pose_body"]

            # Person B
            delta_tr_B_final = torch.zeros(B, 3, device=self.device)
            delta_tr_B_final[:, 0] = delta_xz_B[:, 0]
            delta_tr_B_final[:, 2] = delta_xz_B[:, 1]
            aug_batch["trB"] = tr_base_B + delta_tr_B_final

            cos_a_B = delta_yaw_B.cos()
            sin_a_B = delta_yaw_B.sin()
            R_delta_B = torch.stack([
                cos_a_B, zeros, sin_a_B,
                zeros, ones, zeros,
                -sin_a_B, zeros, cos_a_B,
            ], dim=-1).reshape(B, 3, 3)
            aug_batch["goB"] = matrix_to_axis_angle(torch.bmm(R_delta_B, R_base_B))
            aug_batch["poseB"] = self.vposer.decode(z_base_B + delta_z_B)["pose_body"]

        return aug_batch, final_loss

    # ──────────────────────────────────────────────
    # Step 4: Interpenetration rejection
    # ──────────────────────────────────────────────

    @torch.no_grad()
    def _has_interpenetration(
            self,
            vA: torch.Tensor,  # [V, 3]
            vB: torch.Tensor,  # [V, 3]
            normals_B: torch.Tensor,  # [V, 3] — outward vertex normals of B
            normals_A: torch.Tensor,  # [V, 3] — outward vertex normals of A
            max_penetration_verts: int = 150,
            penetration_depth: float = 0.02,
    ) -> bool:
        """
        Returns True if the two meshes interpenetrate beyond tolerance.

        For each vertex of A: find nearest vertex on B.
        If (vA - nearest_vB) points opposite to the B surface normal there,
        the vertex is inside B — flag as penetrating.
        Same check in reverse (B verts inside A).
        """

        def _count_penetrating(v_query, v_surface, normals_surface):
            D = torch.cdist(v_query, v_surface)
            min_dist, nearest_idx = D.min(dim=1)
            close_mask = min_dist < self.contact_threshold * 3

            nearest_points = v_surface[nearest_idx]
            nearest_normals = normals_surface[nearest_idx]

            diff = v_query - nearest_points
            dot = (diff * nearest_normals).sum(dim=-1)
            penetrating = close_mask & (dot < -penetration_depth)
            return penetrating.sum().item()

        n_AB = _count_penetrating(vA, vB, normals_B)
        n_BA = _count_penetrating(vB, vA, normals_A)

        print("Number of penetrating vertices: A in B =", n_AB, ", B in A =", n_BA)
        return (n_AB + n_BA) > max_penetration_verts

    def _compute_vertex_normals(
            self,
            v: torch.Tensor,  # [V, 3]
    ) -> torch.Tensor:  # [V, 3]
        faces = torch.as_tensor(self.body_model.f, dtype=torch.long, device=v.device)  

        v0 = v[faces[:, 0]]
        v1 = v[faces[:, 1]]
        v2 = v[faces[:, 2]]

        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)  # [F, 3]

        vertex_normals = torch.zeros_like(v)
        for i in range(3):
            vertex_normals.scatter_add_(
                0,
                faces[:, i].unsqueeze(-1).expand(-1, 3),
                face_normals,
            )

        return torch.nn.functional.normalize(vertex_normals, dim=-1)

    def _save_debug_rejected(
            self,
            aug_batch: dict,
            idx: int,
            aug_idx: int,
            frame_id: str,
            contact_pairs: tuple[torch.Tensor, torch.Tensor],
            final_loss: float,
    ) -> None:
        """Save a rejected sample to debug folder with loss info."""
        if not self.save_obj or not self.debug_root:
            return

        fid = Path(frame_id)
        seq_dir = fid.parent
        frame_stem = fid.stem

        debug_dir = self.debug_root / seq_dir / "augmented" / "smplx_obj"
        debug_dir.mkdir(parents=True, exist_ok=True)

        stem = f"{frame_stem}_aug{aug_idx}_loss{final_loss:.4f}"

        with torch.no_grad():
            vA, vB = self._get_vertices_batch(
                aug_batch["poseA"][idx:idx + 1], aug_batch["goA"][idx:idx + 1],
                aug_batch["trA"][idx:idx + 1], aug_batch["betasA"][idx:idx + 1],
                aug_batch["poseB"][idx:idx + 1], aug_batch["goB"][idx:idx + 1],
                aug_batch["trB"][idx:idx + 1], aug_batch["betasB"][idx:idx + 1],
            )

        iA, iB = contact_pairs
        write_combined_obj(
            debug_dir / f"{stem}.obj",
            vA[0], vB[0], self.body_model.f,
            contact_iA=iA,
            contact_iB=iB,
        )

    def _save_sample(
            self,
            aug_batch: dict,
            idx: int,
            aug_idx: int,
            frame_id: str,
            contact_pairs: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Save augmented frame mirroring the original Hi4D folder structure.

            Original:   <hi4d_root>/pair01/talk01/smplx_npz/0042.npz
            Augmented:  <output_root>/pair01/talk01/augmented/0042_aug3.npz
            OBJ:        .../augmented/smplx_obj/0042_aug3.obj
        """

        def _cpu(t):
            return t[idx].detach().cpu().numpy()

        def _flatten_pose(t: torch.Tensor) -> np.ndarray:
            return _cpu(t).reshape(-1)

        fid = Path(frame_id)  # pair01/talk01/smplx_npz/0042
        seq_dir = fid.parent  # pair01/talk01/
        frame_stem = fid.stem  # 0042

        aug_dir = self.output_root / seq_dir / "augmented"
        aug_dir.mkdir(parents=True, exist_ok=True)

        stem = f"{frame_stem}_aug{aug_idx}"  # e.g. 0042_aug3

        # ── .npz ────────────────────────────────────────────────────────
        iA, iB = contact_pairs
        body_pose = np.zeros((2, 69), dtype=np.float32)
        body_pose[0, :63] = _flatten_pose(aug_batch["poseA"])
        body_pose[1, :63] = _flatten_pose(aug_batch["poseB"])
        np.savez(
            aug_dir / f"{stem}.npz",
            body_pose=body_pose,
            global_orient=np.stack([
                _cpu(aug_batch["goA"]).reshape(-1),
                _cpu(aug_batch["goB"]).reshape(-1),
            ], axis=0).astype(np.float32),
            transl=np.stack([
                _cpu(aug_batch["trA"]).reshape(-1),
                _cpu(aug_batch["trB"]).reshape(-1),
            ], axis=0).astype(np.float32),
            betas=np.stack([
                _cpu(aug_batch["betasA"]).reshape(-1),
                _cpu(aug_batch["betasB"]).reshape(-1),
            ], axis=0).astype(np.float32),
            contact_iA=iA.cpu().numpy(),
            contact_iB=iB.cpu().numpy(),
        )

        # ── OBJ ─────────────────────────────────────────────────────────
        if self.save_obj:
            obj_dir = aug_dir / "smplx_obj"
            obj_dir.mkdir(exist_ok=True)

            with torch.no_grad():
                vA, vB = self._get_vertices_batch(
                    aug_batch["poseA"][idx:idx + 1], aug_batch["goA"][idx:idx + 1],
                    aug_batch["trA"][idx:idx + 1], aug_batch["betasA"][idx:idx + 1],
                    aug_batch["poseB"][idx:idx + 1], aug_batch["goB"][idx:idx + 1],
                    aug_batch["trB"][idx:idx + 1], aug_batch["betasB"][idx:idx + 1],
                )

            faces = self.body_model.f
            iA, iB = contact_pairs

            write_combined_obj(
                obj_dir / f"{stem}.obj",
                vA[0], vB[0], faces,
                contact_iA=iA,
                contact_iB=iB,
            )

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline Hi4D SMPL-X data augmentation")
    parser.add_argument("--hi4d-root", required=True, help="Root directory of the Hi4D dataset")
    parser.add_argument("--output-root", required=True, help="Directory where augmented samples will be written")
    parser.add_argument("--smplx-npz", required=True, help="Path to SMPL-X model npz")
    parser.add_argument("--vposer-dir", required=True, help="Path to VPoser directory")
    parser.add_argument("--device", default="cuda", help="Torch device to use")
    parser.add_argument("--augmentations-per-frame", type=int, default=5, help="Accepted augmented samples to write per frame")
    parser.add_argument("--batch-size", type=int, default=1, help="Frames processed in one batch")
    parser.add_argument("--sigma-z", type=float, default=0.1, help="VPoser latent jitter std")
    parser.add_argument("--sigma-trans", type=float, default=0.03, help="Root translation jitter std")
    parser.add_argument("--sigma-rot", type=float, default=0.04, help="Root yaw jitter std")
    parser.add_argument("--contact-threshold", type=float, default=0.02, help="Contact distance threshold in meters")
    parser.add_argument("--num-betas", type=int, default=16, help="Number of SMPL-X shape coefficients")
    parser.add_argument("--smoke-test-steps", type=int, default=10, help="Optimization steps per augmented sample in smoke-test mode")
    parser.add_argument("--skip-contact-preserve", action="store_true", help="Skip contact-preservation optimisation (much faster)")
    parser.add_argument("--use-amp", action="store_false", help="Use mixed precision (autocast + GradScaler) on CUDA")
    parser.add_argument("--skip-existing", action="store_false", help="Skip frames whose augmented NPZ outputs already exist")
    parser.add_argument("--knn-backend", default="pytorch3d", choices=["pytorch3d", "cdist"], help="Nearest-neighbor backend")
    parser.add_argument("--pen-vertex-sample", type=int, default=500, help="Penetration loss vertex sample size (0 = full mesh)")
    parser.add_argument("--pen-every-n", type=int, default=3, help="Compute penetration loss every N steps")
    parser.add_argument("--timing", action="store_false", help="Print per-stage timing stats")
    parser.add_argument("--save-obj", type=bool, default=False, help="Save OBJ mesh files (default: True)")
    parser.add_argument(
        "--sequence",
        help="Restrict to a single sequence, e.g. pair00/hug00",
    )
    parser.add_argument(
        "--pair",
        action="append",
        dest="pairs",
        help="Restrict to one or more pairs, e.g. pair00. Can be repeated.",
    )
    parser.add_argument(
        "--frame",
        help="Restrict to a single frame, e.g. pair00/hug00/000098",
    )
    parser.add_argument(
        "--include-pattern",
        action="append",
        dest="include_patterns",
        help="Relative Hi4D glob pattern to include. Can be repeated.",
    )
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        dest="exclude_patterns",
        help="Relative Hi4D glob pattern to exclude. Can be repeated.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Process only the first matching frame")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode: save rejected samples and print losses")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.frame:
        frame_path = Path(args.frame)
        frame_stem = frame_path.name  # e.g. "000098"
        seq_dir = frame_path.parent  # e.g. "pair00/hug00"
        include_patterns = (f"{seq_dir}/smplx_npz/{frame_stem}.npz",)
    elif args.sequence:
        seq = str(Path(args.sequence).as_posix()).strip("/")
        include_patterns = (f"{seq}/smplx_npz/*.npz",)
    elif args.pairs:
        include_patterns = tuple(
            f"{str(Path(pair).as_posix()).strip('/') }/*/smplx_npz/*.npz"
            for pair in args.pairs
        )
    else:
        include_patterns = tuple(args.include_patterns) if args.include_patterns else ("*/*/smplx_npz/*.npz", "*/smplx_npz/*.npz")
    exclude_patterns = tuple(args.exclude_patterns) if args.exclude_patterns else ()
    
    print("skip contact preserve:", args.skip_contact_preserve)
    print("skip existing:", args.skip_existing)
    print("use amp:", args.use_amp)

    augmentor = DataAugmentor(
        hi4d_root=args.hi4d_root,
        output_root=args.output_root,
        smplx_npz=args.smplx_npz,
        vposer_dir=args.vposer_dir,
        device=args.device,
        contact_threshold=args.contact_threshold,
        sigma_z=args.sigma_z,
        sigma_trans=args.sigma_trans,
        sigma_rot=args.sigma_rot,
        num_betas=args.num_betas,
        batch_size=args.batch_size,
        exclude_patterns=exclude_patterns,
        include_patterns=include_patterns,
        debug=args.debug,
        skip_contact_preserve=args.skip_contact_preserve,
        use_amp=args.use_amp,
        skip_existing=args.skip_existing,
        knn_backend=args.knn_backend,
        pen_vertex_sample=args.pen_vertex_sample,
        pen_every_n=args.pen_every_n,
        timing=args.timing,
        save_obj=args.save_obj,
    )

    if args.smoke_test:
        augmentor.run_smoke_test(
            augmentations_per_frame=args.augmentations_per_frame,
            smoke_steps=args.smoke_test_steps,
        )
    else:
        augmentor.run(augmentations_per_frame=args.augmentations_per_frame)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
