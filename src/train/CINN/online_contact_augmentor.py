from __future__ import annotations

from dataclasses import dataclass

import torch

from data_loader.Hi4D_Dataloader import SMPLX_Interaction
from data_augmentation.utils import axis_angle_to_matrix, matrix_to_axis_angle


@dataclass
class AugmentStats:
    applied: float = 0.0
    contact_opt_applied: float = 0.0
    perturb_A: float = 0.0
    mean_contact_vertices: float = 0.0
    opt_steps: float = 0.0


class OnlineContactAugmentor:
    """
    Train-time augmentation for proxemics training with lightweight
    contact-preservation optimization.

    The heavy contact optimization from offline augmentation is retained in
    reduced form (fewer steps + scheduling) so contact is preserved without
    blowing up training time.
    """

    def __init__(
        self,
        vposer,
        body_model,
        sigma_z: float = 0.20,
        sigma_trans: float = 0.03,
        sigma_rot: float = 0.04,
        apply_prob: float = 0.6,
        contact_opt_prob: float = 0.5,
        contact_opt_every_n_steps: int = 1,
        contact_threshold: float = 0.02,
        contact_margin: float = 0.005,
        penetration_eps: float = 0.005,
        max_pen_depth_weight: float = 80.0,
        max_contact_weight: float = 20.0,
        reg_rigid_weight: float = 0.1,
        reg_latent_weight: float = 1.0,
        contact_opt_lr: float = 1e-2,
        contact_opt_steps: int = 12,
        early_stop_tol: float = 1e-4,
        early_stop_patience: int = 3,
    ):
        self.vposer = vposer
        self.body_model = body_model

        self.sigma_z = float(sigma_z)
        self.sigma_trans = float(sigma_trans)
        self.sigma_rot = float(sigma_rot)

        self.apply_prob = float(apply_prob)
        self.contact_opt_prob = float(contact_opt_prob)
        self.contact_opt_every_n_steps = int(contact_opt_every_n_steps)

        self.contact_threshold = float(contact_threshold)
        self.contact_margin = float(contact_margin)
        self.penetration_eps = float(penetration_eps)

        self.max_pen_depth_weight = float(max_pen_depth_weight)
        self.max_contact_weight = float(max_contact_weight)
        self.reg_rigid_weight = float(reg_rigid_weight)
        self.reg_latent_weight = float(reg_latent_weight)

        self.contact_opt_lr = float(contact_opt_lr)
        self.contact_opt_steps = int(contact_opt_steps)
        self.early_stop_tol = float(early_stop_tol)
        self.early_stop_patience = int(early_stop_patience)

    def __call__(self, batch: SMPLX_Interaction, global_step: int) -> tuple[SMPLX_Interaction, dict]:
        device = batch.poseA.device
        stats = AugmentStats()

        if torch.rand(1, device=device).item() > self.apply_prob:
            return batch, vars(stats)

        perturb_A = bool(torch.rand(1, device=device).item() < 0.5)
        stats.applied = 1.0
        stats.perturb_A = 1.0 if perturb_A else 0.0

        aug_batch = self._jitter_batch(batch, perturb_A=perturb_A)

        with torch.no_grad():
            vA, vB = self._get_vertices_batch(
                aug_batch["poseA"], aug_batch["goA"], aug_batch["trA"], aug_batch["betasA"],
                aug_batch["poseB"], aug_batch["goB"], aug_batch["trB"], aug_batch["betasB"],
            )
            contact_pairs = self._detect_contact_pairs(vA, vB)
            if contact_pairs:
                stats.mean_contact_vertices = float(sum(len(p[0]) for p in contact_pairs)) / float(len(contact_pairs))

        contact_due = (global_step % max(self.contact_opt_every_n_steps, 1)) == 0
        contact_lucky = torch.rand(1, device=device).item() < self.contact_opt_prob
        has_contact = any(len(iA) > 0 for iA, _ in contact_pairs)

        if contact_due and contact_lucky and has_contact:
            aug_batch, used_steps = self._contact_preserve_batch_light(
                aug_batch=aug_batch,
                contact_pairs=contact_pairs,
                perturb_A=perturb_A,
            )
            stats.contact_opt_applied = 1.0
            stats.opt_steps = float(used_steps)

        out = SMPLX_Interaction(
            poseA=aug_batch["poseA"],
            poseB=aug_batch["poseB"],
            goA=aug_batch["goA"],
            goB=aug_batch["goB"],
            trA=aug_batch["trA"],
            trB=aug_batch["trB"],
            betasA=aug_batch["betasA"],
            betasB=aug_batch["betasB"],
            frame_id=batch.frame_id,
        )

        return out, vars(stats)

    def _jitter_batch(self, batch: SMPLX_Interaction, perturb_A: bool) -> dict:
        with torch.no_grad():
            zA = self.vposer.encode(batch.poseA).mean
            zB = self.vposer.encode(batch.poseB).mean

        if perturb_A:
            zA_aug = zA + torch.randn_like(zA) * self.sigma_z
            trA_aug = self._perturb_translation(batch.trA)
            goA_aug = self._perturb_orientation(batch.goA, self.sigma_rot)
            zB_aug, trB_aug, goB_aug = zB.clone(), batch.trB.clone(), batch.goB.clone()
        else:
            zB_aug = zB + torch.randn_like(zB) * self.sigma_z
            trB_aug = self._perturb_translation(batch.trB)
            goB_aug = self._perturb_orientation(batch.goB, self.sigma_rot)
            zA_aug, trA_aug, goA_aug = zA.clone(), batch.trA.clone(), batch.goA.clone()

        with torch.no_grad():
            poseA_aug = self.vposer.decode(zA_aug)["pose_body"]
            poseB_aug = self.vposer.decode(zB_aug)["pose_body"]

        return {
            "poseA": poseA_aug,
            "poseB": poseB_aug,
            "goA": goA_aug,
            "goB": goB_aug,
            "trA": trA_aug,
            "trB": trB_aug,
            "betasA": batch.betasA,
            "betasB": batch.betasB,
        }

    def _perturb_translation(self, tr: torch.Tensor) -> torch.Tensor:
        noise = torch.zeros_like(tr)
        noise[:, 0] = torch.randn(tr.shape[0], device=tr.device) * self.sigma_trans
        noise[:, 2] = torch.randn(tr.shape[0], device=tr.device) * self.sigma_trans
        return tr + noise

    def _perturb_orientation(self, go: torch.Tensor, sigma: float) -> torch.Tensor:
        bsz = go.shape[0]
        angle = torch.randn(bsz, device=go.device, dtype=go.dtype) * sigma
        cos_a = angle.cos()
        sin_a = angle.sin()
        zeros = torch.zeros(bsz, device=go.device, dtype=go.dtype)
        ones = torch.ones(bsz, device=go.device, dtype=go.dtype)

        rot_y = torch.stack([
            cos_a, zeros, sin_a,
            zeros, ones, zeros,
            -sin_a, zeros, cos_a,
        ], dim=-1).reshape(bsz, 3, 3)

        rot_orig = axis_angle_to_matrix(go)
        rot_aug = torch.bmm(rot_y, rot_orig)
        return matrix_to_axis_angle(rot_aug)

    @torch.no_grad()
    def _get_vertices_batch(self, poseA, goA, trA, betasA, poseB, goB, trB, betasB):
        def _fwd(pose, go, tr, betas):
            body_pose = pose.reshape(pose.shape[0], -1)
            out = self.body_model(
                pose_body=body_pose,
                root_orient=go,
                trans=tr,
                betas=betas,
            )
            return out.v

        vA = _fwd(poseA, goA, trA, betasA)
        vB = _fwd(poseB, goB, trB, betasB)
        return vA, vB

    @torch.no_grad()
    def _detect_contact_pairs(self, vA: torch.Tensor, vB: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz = vA.shape[0]
        pairs = []
        for b in range(bsz):
            dist = torch.cdist(vA[b], vB[b])
            min_dist_per_vA, nearest_vB = dist.min(dim=1)
            close_mask = min_dist_per_vA < self.contact_threshold
            iA = close_mask.nonzero(as_tuple=True)[0]
            iB = nearest_vB[close_mask]
            pairs.append((iA, iB))
        return pairs

    def _contact_preserve_batch_light(
        self,
        aug_batch: dict,
        contact_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        perturb_A: bool,
    ) -> tuple[dict, int]:
        aug_batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in aug_batch.items()}
        bsz = aug_batch["poseA"].shape[0] # batch size
        device = aug_batch["poseA"].device

        if perturb_A:
            tr_key, go_key, pose_key, betas_key = "trA", "goA", "poseA", "betasA"
            tr_fixed_key, go_fixed_key, pose_fixed_key, betas_fixed_key = "trB", "goB", "poseB", "betasB"
        else:
            tr_key, go_key, pose_key, betas_key = "trB", "goB", "poseB", "betasB"
            tr_fixed_key, go_fixed_key, pose_fixed_key, betas_fixed_key = "trA", "goA", "poseA", "betasA"

        contact_mask = torch.tensor(
            [len(iA) > 0 for iA, _ in contact_pairs],
            device=device,
            dtype=torch.bool,
        )
        if not bool(contact_mask.any().item()):
            return aug_batch, 0

        with torch.no_grad():
            z_base = self.vposer.encode(aug_batch[pose_key]).mean.detach().clone()
            out_fixed = self.body_model(
                pose_body=aug_batch[pose_fixed_key].reshape(bsz, -1),
                root_orient=aug_batch[go_fixed_key],
                trans=aug_batch[tr_fixed_key],
                betas=aug_batch[betas_fixed_key],
            )
            v_fixed = out_fixed.v
            normals_fixed = torch.stack([self._compute_vertex_normals(v_fixed[b]) for b in range(bsz)])

        tr_base = aug_batch[tr_key].detach().clone()
        rot_base = axis_angle_to_matrix(aug_batch[go_key].detach().clone())

        delta_xz = torch.zeros(bsz, 2, device=device, requires_grad=True)
        delta_yaw = torch.zeros(bsz, device=device, requires_grad=True)
        delta_z = torch.zeros_like(z_base, requires_grad=True)

        opt = torch.optim.Adam([delta_xz, delta_yaw, delta_z], lr=self.contact_opt_lr)

        best_loss = float("inf")
        stale_steps = 0
        used_steps = 0

        for step in range(self.contact_opt_steps):
            opt.zero_grad()

            delta_tr = torch.zeros(bsz, 3, device=device)
            delta_tr[:, 0] = delta_xz[:, 0]
            delta_tr[:, 2] = delta_xz[:, 1]
            tr_corr = tr_base + delta_tr

            cos_a = delta_yaw.cos()
            sin_a = delta_yaw.sin()
            zeros = torch.zeros(bsz, device=device)
            ones = torch.ones(bsz, device=device)
            rot_delta = torch.stack([
                cos_a, zeros, sin_a,
                zeros, ones, zeros,
                -sin_a, zeros, cos_a,
            ], dim=-1).reshape(bsz, 3, 3)
            go_corr = matrix_to_axis_angle(torch.bmm(rot_delta, rot_base))

            z_corr = z_base + delta_z
            pose_corr = self.vposer.decode(z_corr)["pose_body"].reshape(bsz, -1)

            out_mov = self.body_model(
                pose_body=pose_corr,
                root_orient=go_corr,
                trans=tr_corr,
                betas=aug_batch[betas_key],
            )
            v_mov = out_mov.v

            contact_loss = torch.tensor(0.0, device=device)
            pen_loss = torch.tensor(0.0, device=device)
            n_contact_frames = 0

            for b in range(bsz):
                if not bool(contact_mask[b].item()):
                    continue

                iA, iB = contact_pairs[b]
                if len(iA) > 0:
                    i_mov = iA if perturb_A else iB
                    i_fix = iB if perturb_A else iA
                    dist = (v_mov[b][i_mov] - v_fixed[b][i_fix]).norm(dim=-1)
                    contact_loss = contact_loss + torch.clamp(dist - self.contact_margin, min=0).mean()
                    n_contact_frames += 1

                dist_all = torch.cdist(v_mov[b], v_fixed[b])
                min_dist, nearest_idx = dist_all.min(dim=1)
                close_mask = min_dist < self.contact_threshold * 3.0
                if bool(close_mask.any().item()):
                    nearest_points = v_fixed[b][nearest_idx[close_mask]]
                    nearest_normals = normals_fixed[b][nearest_idx[close_mask]]
                    diff = v_mov[b][close_mask] - nearest_points
                    dot = (diff * nearest_normals).sum(dim=-1)
                    pen_loss = pen_loss + torch.relu(-dot - self.penetration_eps).mean()

            if n_contact_frames > 0:
                contact_loss = contact_loss / n_contact_frames

            reg_loss = (
                self.reg_rigid_weight * (delta_xz.pow(2).mean() + delta_yaw.pow(2).mean())
                + self.reg_latent_weight * delta_z.pow(2).mean()
            )

            loss = self.max_contact_weight * contact_loss + self.max_pen_depth_weight * pen_loss + reg_loss
            loss.backward()
            opt.step()

            used_steps = step + 1
            loss_val = float(loss.detach().item())
            if best_loss - loss_val > self.early_stop_tol:
                best_loss = loss_val
                stale_steps = 0
            else:
                stale_steps += 1
                if stale_steps >= self.early_stop_patience:
                    break

        with torch.no_grad():
            delta_tr = torch.zeros(bsz, 3, device=device)
            delta_tr[:, 0] = delta_xz[:, 0]
            delta_tr[:, 2] = delta_xz[:, 1]
            aug_batch[tr_key] = tr_base + delta_tr

            cos_a = delta_yaw.cos()
            sin_a = delta_yaw.sin()
            zeros = torch.zeros(bsz, device=device)
            ones = torch.ones(bsz, device=device)
            rot_delta = torch.stack([
                cos_a, zeros, sin_a,
                zeros, ones, zeros,
                -sin_a, zeros, cos_a,
            ], dim=-1).reshape(bsz, 3, 3)
            aug_batch[go_key] = matrix_to_axis_angle(torch.bmm(rot_delta, rot_base))
            aug_batch[pose_key] = self.vposer.decode(z_base + delta_z)["pose_body"]

        return aug_batch, used_steps

    def _compute_vertex_normals(self, v: torch.Tensor) -> torch.Tensor:
        faces = torch.as_tensor(self.body_model.f, dtype=torch.long, device=v.device)
        v0 = v[faces[:, 0]]
        v1 = v[faces[:, 1]]
        v2 = v[faces[:, 2]]

        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)

        vertex_normals = torch.zeros_like(v)
        for i in range(3):
            vertex_normals.scatter_add_(
                0,
                faces[:, i].unsqueeze(-1).expand(-1, 3),
                face_normals,
            )

        return torch.nn.functional.normalize(vertex_normals, dim=-1, eps=1e-8)
