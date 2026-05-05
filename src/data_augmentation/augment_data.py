from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.body_model.body_model import BodyModel

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction
from train.CINN.datamodule import smplx_interaction_collate_batch

from utils import random_small_rotation, axis_angle_to_matrix, matrix_to_axis_angle, write_obj, write_combined_obj


class DataAugmentor:
    """
    Offline augmentation of Hi4D two-person SMPL-X interaction data.

    Pipeline per frame (run  for A→B, then for B→A):
        Step 1: Jitter z_A (VPoser latent), trA (translation), goA (orientation)
                while keeping person B fixed.
        Step 2: Detect contact vertex pairs (A - B within contact_threshold) using SMPL-X vertices.
        [Step 3 — TODO: contact-preservation optimisation]
        [Step 4 — TODO: interpenetration rejection]

    Output: .npz files with the same fields as the input Hi4D data,
            saved to output_root/augmented_<frame_id>.npz
    """

    EXCLUDE_DEFAULT = (
        "pair10/argue10/smplx_npz/*.npz",
        "pair13/*/smplx_npz/*.npz",
        "pair17/*/smplx_npz/*.npz",
        "pair23/highfive23/smplx_npz/*.npz",
        "pair23/leg23/smplx_npz/*.npz",
    )

    def __init__(
        self,
        hi4d_root: str,
        output_root: str,
        smplx_npz: str,
        vposer_dir: str,
        device: str = "cuda",
        contact_threshold: float = 0.02,   # 5 cm
        sigma_z: float = 0.4,             # VPoser latent jitter (unit-normal space)
        sigma_trans: float = 0.03,        # root translation jitter [m]
        sigma_rot: float = 0.04,          # root orientation jitter [rad]
        num_betas: int = 16,
        batch_size: int = 64,             # frames processed simultaneously
        exclude_patterns: tuple = (),
        include_patterns: tuple = ("*/*/smplx_npz/*.npz", "*/smplx_npz/*.npz"),
    ):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(device)
        self.contact_threshold = contact_threshold
        self.sigma_z = sigma_z
        self.sigma_trans = sigma_trans
        self.sigma_rot = sigma_rot
        self.batch_size = batch_size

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

    def run(self, augmentations_per_frame: int = 5) -> None:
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
            saved = self._process_batch(batch, augmentations_per_frame)
            total_saved += saved

        print(f"[DataAugmentor] Done. Saved {total_saved} augmented samples to {self.output_root}")

    # ──────────────────────────────────────────────
    # Internal: process one batch of frames
    # ──────────────────────────────────────────────

    def _process_batch(self, batch: SMPLX_Interaction, n_aug: int) -> int:
        saved = 0

        poseA = batch.poseA.to(self.device)
        poseB = batch.poseB.to(self.device)
        goA = batch.goA.to(self.device)
        goB = batch.goB.to(self.device)
        trA = batch.trA.to(self.device)
        trB = batch.trB.to(self.device)
        betasA = batch.betasA.to(self.device)
        betasB = batch.betasB.to(self.device)
        frame_ids = batch.frame_id
        B = poseA.shape[0]

        with torch.no_grad():
            zA = self.vposer.encode(poseA).mean
            zB = self.vposer.encode(poseB).mean

        vA, vB = self._get_vertices_batch(poseA, goA, trA, betasA,
                                          poseB, goB, trB, betasB)
        contact_pairs = self._detect_contact_pairs(vA, vB)

        # ── Save originals once per frame ───────────────────────────────
        for i in range(B):
            fid = frame_ids[i] if isinstance(frame_ids[i], str) else str(frame_ids[i])
            self._save_original(vA[i], vB[i], fid, contact_pairs[i])

        # ── Augmented samples ────────────────────────────────────────────
        for aug_idx in range(n_aug):
            for perturb_A in (True, False):
                aug_batch = self._jitter_batch(
                    zA, zB, goA, goB, trA, trB, betasA, betasB,
                    perturb_A=perturb_A,
                )

                for i in range(B):
                    fid = frame_ids[i] if isinstance(frame_ids[i], str) else str(frame_ids[i])
                    self._save_pre_optim_obj(aug_batch, i, aug_idx, fid, contact_pairs[i], perturb_A)

                # Step 3: Contact-preservation optimisation (TODO)
                aug_batch = self._contact_preserve_batch(aug_batch, contact_pairs, perturb_A)


                for i in range(B):
                    fid = frame_ids[i] if isinstance(frame_ids[i], str) else str(frame_ids[i])

                    # Compute augmented vertices for this frame
                    vA_aug, vB_aug = self._get_vertices_batch(
                        aug_batch["poseA"][i:i + 1], aug_batch["goA"][i:i + 1],
                        aug_batch["trA"][i:i + 1], aug_batch["betasA"][i:i + 1],
                        aug_batch["poseB"][i:i + 1], aug_batch["goB"][i:i + 1],
                        aug_batch["trB"][i:i + 1], aug_batch["betasB"][i:i + 1],
                    )

                    # Step 4: reject if interpenetrating
                    nA = self._compute_vertex_normals(vA_aug[0])
                    nB = self._compute_vertex_normals(vB_aug[0])
                    if self._has_interpenetration(vA_aug[0], vB_aug[0], nB, nA):
                        print(f"Sample {fid} aug{aug_idx} {'A' if perturb_A else 'B'} rejected due to interpenetration")
                        continue  # ← discard this sample

                    self._save_sample(aug_batch, i, aug_idx, fid, contact_pairs[i], perturb_A)
                    saved += 1
                print("Saved in total:", saved)





        return saved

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
            D = torch.cdist(vA[b], vB[b])  # [V, V]

            min_dist_per_vA, nearest_vB = D.min(dim=1)  # [V_A], [V_A]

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
            perturb_A: bool,
    ) -> None:
        """
        Save the jittered-but-not-yet-optimised pose as an OBJ for visual comparison.

            Output: <output_root>/pair01/talk01/augA/0042/smplx_obj/0042_aug3_pre_optim.obj
        """
        fid = Path(frame_id)
        seq_dir = fid.parent  # pair01/talk01
        frame_stem = fid.stem  # 0042

        aug_folder = "augA" if perturb_A else "augB"
        obj_dir = self.output_root / seq_dir / aug_folder / frame_stem / "smplx_obj"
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
            perturb_A: bool,
    ) -> dict:
        if perturb_A:
            zA_aug = zA + torch.randn_like(zA) * self.sigma_z
            trA_aug = self._perturb_translation(trA)
            goA_aug = self._perturb_orientation(goA, self.sigma_rot)
            zB_aug, trB_aug, goB_aug = zB.clone(), trB.clone(), goB.clone()
        else:
            zB_aug = zB + torch.randn_like(zB) * self.sigma_z
            trB_aug = self._perturb_translation(trB)
            goB_aug = self._perturb_orientation(goB, self.sigma_rot)
            zA_aug, trA_aug, goA_aug = zA.clone(), trA.clone(), goA.clone()

        with torch.no_grad():
            poseA_aug = self.vposer.decode(zA_aug)["pose_body"]
            poseB_aug = self.vposer.decode(zB_aug)["pose_body"]

        return {
            "poseA": poseA_aug, "poseB": poseB_aug,
            "goA": goA_aug, "goB": goB_aug,
            "trA": trA_aug, "trB": trB_aug,
            "betasA": betasA, "betasB": betasB,
        }

    def _perturb_translation(self, tr: torch.Tensor) -> torch.Tensor:
        """
        Jitter root translation [B, 3] in X and Z only — no vertical (Y) displacement.
        SMPL-X convention: Y is up, XZ is the ground plane.
        """
        noise = torch.zeros_like(tr)
        noise[:, 0] = torch.randn(tr.shape[0], device=self.device) * self.sigma_trans  # X
        # noise[:, 1] = 0  — Y (vertical) left unchanged
        noise[:, 2] = torch.randn(tr.shape[0], device=self.device) * self.sigma_trans  # Z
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
            perturb_A: bool,
            lr: float = 1e-2,
            n_steps: int = 100,  # slightly more steps now
            lambda_reg_rigid: float = 0.1,
            lambda_reg_z: float = 1.0,
            contact_margin: float = 0.005,
            lambda_contact: float = 20.0,
            lambda_pen: float = 100.0,  # stronger than contact — penetration is harder to tolerate
            penetration_eps: float = 0.005,  # 5mm — ignore surface grazing
    ) -> dict:
        aug_batch = {k: v.clone() for k, v in aug_batch.items()}
        B = aug_batch["poseA"].shape[0]

        if perturb_A:
            tr_key, go_key, pose_key, betas_key = "trA", "goA", "poseA", "betasA"
            tr_fixed_key, go_fixed_key, pose_fixed_key, betas_fixed_key = "trB", "goB", "poseB", "betasB"
            z_base = self.vposer.encode(aug_batch["poseA"]).mean.detach().clone()
        else:
            tr_key, go_key, pose_key, betas_key = "trB", "goB", "poseB", "betasB"
            tr_fixed_key, go_fixed_key, pose_fixed_key, betas_fixed_key = "trA", "goA", "poseA", "betasA"
            z_base = self.vposer.encode(aug_batch["poseB"]).mean.detach().clone()

        delta_xz = torch.zeros(B, 2, device=self.device, requires_grad=True)
        delta_yaw = torch.zeros(B, device=self.device, requires_grad=True)
        delta_z = torch.zeros_like(z_base, requires_grad=True)

        optimizer = torch.optim.Adam([delta_xz, delta_yaw, delta_z], lr=lr)

        # Fixed person vertices — computed once
        with torch.no_grad():
            out_fixed = self.body_model(
                pose_body=aug_batch[pose_fixed_key].reshape(B, -1),
                root_orient=aug_batch[go_fixed_key],
                trans=aug_batch[tr_fixed_key],
                betas=aug_batch[betas_fixed_key],
            )
            v_fixed = out_fixed.v  # [B, V, 3]

            # Vertex normals of fixed person — also computed once
            normals_fixed = torch.stack([
                self._compute_vertex_normals(v_fixed[b]) for b in range(B)
            ])  # [B, V, 3]

        tr_base = aug_batch[tr_key].detach().clone()
        R_base = axis_angle_to_matrix(aug_batch[go_key].detach().clone())

        for step in range(n_steps):
            optimizer.zero_grad()

            # ── Corrected translation ──────────────────────────────────────
            delta_tr = torch.zeros(B, 3, device=self.device)
            delta_tr[:, 0] = delta_xz[:, 0]
            delta_tr[:, 2] = delta_xz[:, 1]
            tr_corr = tr_base + delta_tr

            # ── Corrected yaw ──────────────────────────────────────────────
            cos_a = delta_yaw.cos()
            sin_a = delta_yaw.sin()
            zeros = torch.zeros(B, device=self.device)
            ones = torch.ones(B, device=self.device)
            R_delta = torch.stack([
                cos_a, zeros, sin_a,
                zeros, ones, zeros,
                -sin_a, zeros, cos_a,
            ], dim=-1).reshape(B, 3, 3)
            go_corr = matrix_to_axis_angle(torch.bmm(R_delta, R_base))

            # ── Corrected pose ─────────────────────────────────────────────
            z_corr = z_base + delta_z
            pose_corr = self.vposer.decode(z_corr)["pose_body"].reshape(B, -1)

            # ── SMPL-X forward ─────────────────────────────────────────────
            out_mov = self.body_model(
                pose_body=pose_corr,
                root_orient=go_corr,
                trans=tr_corr,
                betas=aug_batch[betas_key],
            )
            v_mov = out_mov.v  # [B, V, 3]

            # ── Contact loss ───────────────────────────────────────────────
            contact_loss = torch.tensor(0.0, device=self.device)
            pen_loss = torch.tensor(0.0, device=self.device)
            n_contact_frames = 0

            for b in range(B):
                # Contact preservation
                iA, iB = contact_pairs[b]
                if len(iA) > 0:
                    i_mov = iA if perturb_A else iB
                    i_fix = iB if perturb_A else iA
                    dist = (v_mov[b][i_mov] - v_fixed[b][i_fix]).norm(dim=-1)
                    contact_loss = contact_loss + torch.clamp(dist - contact_margin, min=0).mean()
                    n_contact_frames += 1

                # Penetration loss — moving person verts inside fixed person mesh
                D = torch.cdist(v_mov[b], v_fixed[b])  # [V, V]
                min_dist, nearest_idx = D.min(dim=1)  # [V]

                close_mask = min_dist < self.contact_threshold * 3
                if close_mask.any():
                    nearest_points = v_fixed[b][nearest_idx[close_mask]]  # [K, 3]
                    nearest_normals = normals_fixed[b][nearest_idx[close_mask]]

                    diff = v_mov[b][close_mask] - nearest_points  # [K, 3]
                    dot = (diff * nearest_normals).sum(dim=-1)  # [K]

                    # Penalize vertices inside the mesh (dot < -eps)
                    pen_loss = pen_loss + torch.relu(-dot - penetration_eps).mean()

            if n_contact_frames > 0:
                contact_loss = contact_loss / n_contact_frames

            reg_loss = (
                    lambda_reg_rigid * (delta_xz.pow(2).mean() + delta_yaw.pow(2).mean())
                    + lambda_reg_z * delta_z.pow(2).mean()
            )

            loss = contact_loss * lambda_contact + lambda_pen * pen_loss + reg_loss
            if step % 10 == 0 or step == n_steps - 1:
                print(f"Step {step}/{n_steps} — Loss: {loss.item():.4f}, Contact: {contact_loss.item() * lambda_contact:.4f}, Pen: {pen_loss.item() * lambda_pen:.4f}, Reg: {reg_loss.item():.4f}")

            loss.backward()
            optimizer.step()

        # ── Write corrections back ─────────────────────────────────────────
        with torch.no_grad():
            delta_tr_final = torch.zeros(B, 3, device=self.device)
            delta_tr_final[:, 0] = delta_xz[:, 0]
            delta_tr_final[:, 2] = delta_xz[:, 1]
            aug_batch[tr_key] = tr_base + delta_tr_final

            cos_a = delta_yaw.cos()
            sin_a = delta_yaw.sin()
            zeros = torch.zeros(B, device=self.device)
            ones = torch.ones(B, device=self.device)
            R_delta = torch.stack([
                cos_a, zeros, sin_a,
                zeros, ones, zeros,
                -sin_a, zeros, cos_a,
            ], dim=-1).reshape(B, 3, 3)
            aug_batch[go_key] = matrix_to_axis_angle(torch.bmm(R_delta, R_base))
            aug_batch[pose_key] = self.vposer.decode(z_base + delta_z)["pose_body"]

        return aug_batch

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
            max_penetration_verts: int = 100,
            penetration_depth: float = 0.01,
    ) -> bool:
        """
        Returns True if the two meshes interpenetrate beyond tolerance.

        For each vertex of A: find nearest vertex on B.
        If (vA - nearest_vB) points opposite to the B surface normal there,
        the vertex is inside B — flag as penetrating.
        Same check in reverse (B verts inside A).
        """

        def _count_penetrating(v_query, v_surface, normals_surface):
            # [V_q, V_s] pairwise distances
            D = torch.cdist(v_query, v_surface)  # [V_q, V_s]
            min_dist, nearest_idx = D.min(dim=1)  # [V_q]

            # Only consider vertices that are actually close to the surface
            close_mask = min_dist < self.contact_threshold * 3

            nearest_points = v_surface[nearest_idx]  # [V_q, 3]
            nearest_normals = normals_surface[nearest_idx]

            # Vector from surface point → query vertex
            diff = v_query - nearest_points  # [V_q, 3]
            # Dot with outward normal: negative → inside mesh
            dot = (diff * nearest_normals).sum(dim=-1)  # [V_q]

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
        faces = torch.as_tensor(self.body_model.f, dtype=torch.long, device=v.device)  # ← cast to int64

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

    def _save_sample(
            self,
            aug_batch: dict,
            idx: int,
            aug_idx: int,
            frame_id: str,
            contact_pairs: tuple[torch.Tensor, torch.Tensor],
            perturb_A: bool,  # ← new
    ) -> None:
        """
        Save augmented frame mirroring the original Hi4D folder structure.

            Original:  <hi4d_root>/pair01/talk01/smplx_npz/0042.npz
            augA:      <output_root>/pair01/talk01/augA/0042/0042_aug3.npz
            augB:      <output_root>/pair01/talk01/augB/0042/0042_aug3.npz
            OBJ:       .../augA/0042/smplx_obj/0042_aug3_A.obj
        """

        def _cpu(t): return t[idx].detach().cpu().numpy()

        fid = Path(frame_id)  # pair01/talk01/smplx_npz/0042
        seq_dir = fid.parent  # pair01/talk01/
        frame_stem = fid.stem  # 0042

        aug_folder = "augA" if perturb_A else "augB"
        aug_dir = self.output_root / seq_dir / aug_folder / frame_stem
        aug_dir.mkdir(parents=True, exist_ok=True)

        stem = f"{frame_stem}_aug{aug_idx}"  # e.g. 0042_aug3

        # ── .npz ────────────────────────────────────────────────────────
        iA, iB = contact_pairs
        np.savez(
            aug_dir / f"{stem}.npz",
            poseA=_cpu(aug_batch["poseA"]),
            poseB=_cpu(aug_batch["poseB"]),
            goA=_cpu(aug_batch["goA"]),
            goB=_cpu(aug_batch["goB"]),
            trA=_cpu(aug_batch["trA"]),
            trB=_cpu(aug_batch["trB"]),
            betasA=_cpu(aug_batch["betasA"]),
            betasB=_cpu(aug_batch["betasB"]),
            contact_iA=iA.cpu().numpy(),
            contact_iB=iB.cpu().numpy(),
        )

        # ── OBJ ─────────────────────────────────────────────────────────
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

# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    augmentor = DataAugmentor(
        hi4d_root    = r"D:/Hi4D_fixed",
        output_root   = r"D:/Hi4D_fixed",
        include_patterns=("pair00/hug00/data_augment_test/*.npz",),
        smplx_npz    = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz",
        vposer_dir   = r"../../vposer/V02_05",
        device       = "cuda",
        sigma_z      = 0.4, #0.3
        sigma_trans  = 0.1, #0.05
        sigma_rot    = 0.1, #0.1
        batch_size   = 64,
    )
    augmentor.run(augmentations_per_frame=15)
