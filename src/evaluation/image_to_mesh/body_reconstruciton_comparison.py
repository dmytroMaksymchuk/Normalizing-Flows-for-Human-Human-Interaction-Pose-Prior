import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from evaluation.image_to_mesh.config import BEVRefineConfig
from evaluation.image_to_mesh.project_bev_image import hi4d_world_to_bev_camera, project_points_perspective
from evaluation.image_to_mesh.utils import load_hi4d_camera, load_npz_as_dict, to_np
from evaluation.image_to_mesh.visualize_utils import visualize_points_on_image
from external.human_body_prior.body_model.body_model import BodyModel

from metrics import eval_two_person

DEFAULT_NUM_JOINTS = 22
DEFAULT_FOV_DEG = 60.0
DEFAULT_ROOT_IDX = 0
MM_PER_M = 1000.0


@dataclass(frozen=True)
class PersonSMPLXParams:
    pose_body: torch.Tensor
    global_orient: torch.Tensor
    transl: torch.Tensor
    betas: torch.Tensor
    label: str


@dataclass(frozen=True)
class ReconstructionSource:
    source_type: str
    label: str
    joints_bev_m: np.ndarray
    verts_bev_m: Optional[np.ndarray] = None
    joints_img_px: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    camera_translation_m: Optional[np.ndarray] = None

    @property
    def joints_mm(self) -> np.ndarray:
        return self.joints_bev_m * MM_PER_M


# ---------------------------------------------------------------------------
# Mesh rasteriser
# ---------------------------------------------------------------------------

def _normalize_projected_points(pts2d: np.ndarray) -> np.ndarray:
    pts2d = np.asarray(pts2d, dtype=np.float32)
    if pts2d.ndim == 3:
        if pts2d.shape[0] == 1 and pts2d.shape[-1] == 2:
            pts2d = pts2d[0]
        elif pts2d.shape[1] == 1 and pts2d.shape[-1] == 2:
            pts2d = pts2d[:, 0, :]
        else:
            raise ValueError(f"Unsupported projected-point shape: {pts2d.shape}")
    if pts2d.ndim != 2 or pts2d.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) after normalisation, got {pts2d.shape}")
    return pts2d


def render_mesh_overlay(
    image: np.ndarray,
    verts_3d: np.ndarray,
    faces: np.ndarray,
    trans_3d: Optional[np.ndarray] = None,
    color: tuple = (0, 255, 0),
    alpha: float = 1.0,
    fov_deg: float = 60.0,
    z_clip: float = 1e-4,
    backface_cull: bool = True,
    shading: str = "normal",
) -> np.ndarray:
    H, W = image.shape[:2]

    if trans_3d is not None:
        verts_cam = verts_3d + trans_3d[None, :]
    else:
        verts_cam = verts_3d.copy()

    cam_trans_arg = trans_3d if trans_3d is not None else np.zeros(3, dtype=np.float32)
    raw_2d = project_points_perspective(verts_3d, cam_trans_arg, H, W, fov_deg=fov_deg)
    verts_2d = _normalize_projected_points(raw_2d)

    valid_z = verts_cam[:, 2] > z_clip
    overlay = image.copy()
    tri_data = []

    light_dir = np.array([-0.2, 0, -0.2], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    dot_products = []
    for f in faces:
        i, j, k = map(int, f)
        if i >= len(valid_z) or j >= len(valid_z) or k >= len(valid_z):
            continue
        if not (valid_z[i] and valid_z[j] and valid_z[k]):
            continue

        tri_3d = verts_cam[[i, j, k]]
        tri_2d = verts_2d[[i, j, k]]

        if np.any(~np.isfinite(tri_2d)):
            continue

        pts = np.round(tri_2d).astype(np.int32)

        if backface_cull:
            v1 = pts[1] - pts[0]
            v2 = pts[2] - pts[0]
            cross = int(v1[0]) * int(v2[1]) - int(v1[1]) * int(v2[0])
            if cross >= 0:
                continue

        if shading == "normal":
            e1 = tri_3d[1] - tri_3d[0]
            e2 = tri_3d[2] - tri_3d[0]
            normal = np.cross(e1, e2).astype(np.float32)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue
            normal /= norm_len
            dot_products.append(np.dot(normal, light_dir))
            intensity = float(max(0.1, np.dot(normal, light_dir)))
        elif shading == "depth":
            z_mean = float(tri_3d[:, 2].mean())
            intensity = float(max(0.1, 1.0 - z_mean * 0.003))
        else:
            intensity = 1.0

        shaded_color = tuple(int(c * intensity) for c in color)
        tri_data.append((tri_3d[:, 2].mean(), pts, shaded_color))

    tri_data.sort(key=lambda x: x[0], reverse=True)

    for _, pts, shaded_color in tri_data:
        cv2.fillConvexPoly(overlay, pts.reshape(-1, 1, 2), shaded_color)

    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)


# ---------------------------------------------------------------------------
# SMPLXAdapter
# ---------------------------------------------------------------------------

class SMPLXAdapter:
    def __init__(self, model_path: str, num_betas: int):
        self.body_model = BodyModel(model_path, num_betas=num_betas).to("cpu")
        self.faces = self.body_model.f.detach().cpu().numpy()

    def forward(self, params: PersonSMPLXParams):
        with torch.no_grad():
            return self.body_model(
                pose_body=params.pose_body.reshape(1, -1).cpu(),
                root_orient=params.global_orient.reshape(1, 3).cpu(),
                trans=params.transl.reshape(1, 3).cpu(),
                betas=params.betas.cpu(),
            )


# ---------------------------------------------------------------------------
# BodyReconstructionComparator
# ---------------------------------------------------------------------------

class BodyReconstructionComparator:
    def __init__(self, cfg: BEVRefineConfig, body_model_smplx: Optional[BodyModel] = None):
        self.cfg = cfg
        if body_model_smplx is not None:
            self.bm_smplx = body_model_smplx.to("cpu")
            self.faces_smplx = self.bm_smplx.f.detach().cpu().numpy()
            self.adapter = None
        else:
            self.adapter = SMPLXAdapter(cfg.smplx_npz, cfg.num_betas)
            self.bm_smplx = self.adapter.body_model
            self.faces_smplx = self.adapter.faces

    # ── internal helpers ──────────────────────────────────────────────────────

    def _image_hw(self, image_path: str) -> tuple[int, int]:
        """Return (H, W) of the given image. image_path is now required."""
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return image.shape[:2]

    def _project_bev_points(self, points_local_m: np.ndarray, cam_trans_m: np.ndarray,
                             image_path: str) -> np.ndarray:
        h, w = self._image_hw(image_path)
        return project_points_perspective(points_local_m, cam_trans_m, h, w, fov_deg=DEFAULT_FOV_DEG)

    def _load_person_params(self, npz_path: str, suffix: str) -> PersonSMPLXParams:
        data = load_npz_as_dict(npz_path, num_betas=self.cfg.num_betas)
        return PersonSMPLXParams(
            pose_body=data[f"pose{suffix}"].unsqueeze(0),
            global_orient=data[f"go{suffix}"],
            transl=data[f"tr{suffix}"],
            betas=data[f"betas{suffix}"],
            label=f"person_{suffix.lower()}",
        )

    def _run_body_model(self, params: PersonSMPLXParams):
        if self.adapter:
            return self.adapter.forward(params)
        return self.bm_smplx(
            pose_body=params.pose_body.view(1, -1).cpu(),
            root_orient=params.global_orient,
            trans=params.transl,
            betas=params.betas,
        )

    # ── loaders ───────────────────────────────────────────────────────────────

    def load_bev(self, bev_camera_npz_path: str, label: str = "BEV") -> ReconstructionSource:
        """
        Args:
            bev_camera_npz_path: cfg.bev_camera_npz_path(category, frame_id, cam_id)
        """
        data = np.load(bev_camera_npz_path, allow_pickle=True)
        results = data["results"].item() if "results" in data else dict(data)

        joints_local_m = to_np(results["joints"])[0, :DEFAULT_NUM_JOINTS, :]
        cam_trans_m    = to_np(results["cam_trans"])[0]
        joints_bev_m   = joints_local_m + cam_trans_m[None, :]
        verts_local_m  = to_np(results["verts"])[0]
        verts_bev_m    = verts_local_m + cam_trans_m[None, :]

        return ReconstructionSource(
            source_type="bev",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            camera_translation_m=cam_trans_m,
        )

    def load_smplx_fit(self, bev_npz_path: str, label: str = "SMPL-X") -> ReconstructionSource:
        """
        Args:
            bev_npz_path: cfg.bev_npz_path(category, frame_id, cam_id)
        """
        params_a = self._load_person_params(bev_npz_path, "A")
        params_b = self._load_person_params(bev_npz_path, "B")

        body_a = self._run_body_model(params_a)
        body_b = self._run_body_model(params_b)

        joints_a_m = body_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_b_m = body_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        verts_a_m  = body_a.v.detach().cpu().numpy()[0]
        verts_b_m  = body_b.v.detach().cpu().numpy()[0]

        joints_world_m = np.concatenate([joints_a_m, joints_b_m], axis=0)
        verts_world_m  = np.concatenate([verts_a_m,  verts_b_m],  axis=0)

        r_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        joints_bev_m = (r_x180 @ joints_world_m.T).T
        verts_bev_m  = (r_x180 @ verts_world_m.T).T

        faces_a    = self.faces_smplx.copy()
        faces_b    = self.faces_smplx.copy() + verts_a_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        return ReconstructionSource(
            source_type="smplx_fit",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            faces=faces_pair,
        )

    def load_hi4d_gt(
        self,
        gt_npz_path: str,
        camera_npz_path: str,
        cam_id: int,
        image_path: str,
        label: str = "Hi4D",
    ) -> ReconstructionSource:
        """
        Args:
            gt_npz_path     : cfg.gt_npz_path(category, frame_id)
            camera_npz_path : cfg.camera_npz_path(category)
            cam_id          : the integer camera id for this frame
            image_path      : cfg.image_path(category, frame_id, cam_id)
        """
        params_a = self._load_person_params(gt_npz_path, "A")
        params_b = self._load_person_params(gt_npz_path, "B")

        body_a = self._run_body_model(params_a)
        body_b = self._run_body_model(params_b)

        joints_a_world_m = body_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_b_world_m = body_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        verts_a_world_m  = body_a.v.detach().cpu().numpy()[0]
        verts_b_world_m  = body_b.v.detach().cpu().numpy()[0]

        k_real, r_real, t_real = load_hi4d_camera(camera_npz_path, cam_id)
        h, w = self._image_hw(image_path)

        joints_bev_m_a, _, joints_img_px_a = hi4d_world_to_bev_camera(
            joints_world=joints_a_world_m, K_real=k_real, R_real=r_real,
            t_real=t_real.flatten(), img_h=h, img_w=w,
            fov_deg=DEFAULT_FOV_DEG, dist_coeffs=None,
        )
        joints_bev_m_b, _, joints_img_px_b = hi4d_world_to_bev_camera(
            joints_world=joints_b_world_m, K_real=k_real, R_real=r_real,
            t_real=t_real.flatten(), img_h=h, img_w=w,
            fov_deg=DEFAULT_FOV_DEG, dist_coeffs=None,
        )
        joints_bev_m  = np.concatenate([joints_bev_m_a,  joints_bev_m_b],  axis=0)
        joints_img_px = np.concatenate([joints_img_px_a, joints_img_px_b], axis=0)

        verts_bev_m_a, _, _ = hi4d_world_to_bev_camera(
            verts_a_world_m, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )
        verts_bev_m_b, _, _ = hi4d_world_to_bev_camera(
            verts_b_world_m, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )
        verts_bev_m = np.concatenate([verts_bev_m_a, verts_bev_m_b], axis=0)

        faces_a    = self.faces_smplx.copy()
        faces_b    = self.faces_smplx.copy() + verts_a_world_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        return ReconstructionSource(
            source_type="hi4d_gt",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            joints_img_px=joints_img_px,
            faces=faces_pair,
        )

    # ── export / refine ───────────────────────────────────────────────────────

    def export_sources_as_objs(
        self,
        sources: dict[str, ReconstructionSource],
        output_dir: str,
        scale_to_mm: bool = False,
    ):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, source in sources.items():
            if source.verts_bev_m is None or source.faces is None:
                print(f"[WARN] Skipping {name}: missing verts or faces")
                continue

            verts = np.asarray(source.verts_bev_m, dtype=np.float32)
            faces = np.asarray(source.faces, dtype=np.int32)

            if scale_to_mm:
                verts = verts * 1000.0

            safe_name = name.replace(" ", "_").replace("/", "_")
            obj_path  = output_dir / f"{safe_name}_bev.obj"

            with open(obj_path, "w", encoding="utf-8") as f:
                f.write(f"# {name} exported in BEV space\n")
                for v in verts:
                    f.write(f"v {v[0]} {v[1]} {v[2]}\n")
                for face in faces:
                    f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

            print(f"[INFO] Exported {name} -> {obj_path}")

    def get_refined_source(
        self,
        poseA, poseB, goA, goB, trA, trB, betasA, betasB,
        label: str = "Refined",
        flip: bool = True,
        num_joints: int = DEFAULT_NUM_JOINTS,
    ) -> ReconstructionSource:
        bm = self.bm_smplx.to("cpu")

        def _to_torch(x, shape=None):
            t = torch.as_tensor(x, dtype=torch.float32, device="cpu")
            if shape is not None:
                t = t.view(*shape)
            return t

        with torch.no_grad():
            body_a = bm(
                pose_body=_to_torch(poseA, (1, -1)),
                root_orient=_to_torch(goA, (1, 3)),
                trans=_to_torch(trA, (1, 3)),
                betas=_to_torch(betasA),
            )
            body_b = bm(
                pose_body=_to_torch(poseB, (1, -1)),
                root_orient=_to_torch(goB, (1, 3)),
                trans=_to_torch(trB, (1, 3)),
                betas=_to_torch(betasB),
            )

        joints_a_m = body_a.Jtr.detach().cpu().numpy()[0, :num_joints, :]
        joints_b_m = body_b.Jtr.detach().cpu().numpy()[0, :num_joints, :]
        verts_a_m  = body_a.v.detach().cpu().numpy()[0]
        verts_b_m  = body_b.v.detach().cpu().numpy()[0]

        joints_bev_m = np.concatenate([joints_a_m, joints_b_m], axis=0)
        verts_bev_m  = np.concatenate([verts_a_m,  verts_b_m],  axis=0)

        faces_a    = self.faces_smplx.copy()
        faces_b    = self.faces_smplx.copy() + verts_a_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        if flip:
            r_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
            joints_bev_m = (r_x180 @ joints_bev_m.T).T
            verts_bev_m  = (r_x180 @ verts_bev_m.T).T

        return ReconstructionSource(
            source_type="refined",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            faces=faces_pair,
        )

    # ── metrics ───────────────────────────────────────────────────────────────

    def _ensure_points2d(self, pts2d: np.ndarray) -> np.ndarray:
        return _normalize_projected_points(pts2d)

    def compute_reconstruction_metrics(
            self,
            gt_npz_path: str,
            camera_npz_path: str,
            cam_id: int,
            image_path: str,
            poseA_pred, poseB_pred,
            go_A_pred, go_B_pred,
            tr_A_pred, tr_B_pred,
            betasA, betasB,
            root_idx: int = 0,
    ) -> dict[str, float]:
        from metrics import eval_two_person

        # ── 1. Run body model on predicted (BEV/refined) params ──────────────────
        def _mk_params(pose, go, tr, betas, label):
            return PersonSMPLXParams(
                pose_body=torch.as_tensor(pose, dtype=torch.float32).cpu(),
                global_orient=go, transl=tr, betas=betas, label=label,
            )

        pred_a = _mk_params(poseA_pred, go_A_pred, tr_A_pred, betasA, "pred_a")
        pred_b = _mk_params(poseB_pred, go_B_pred, tr_B_pred, betasB, "pred_b")

        body_pred_a = self._run_body_model(pred_a)
        body_pred_b = self._run_body_model(pred_b)

        joints_pred_a = body_pred_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_pred_b = body_pred_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]

        # Apply r_x180 to bring predicted joints into BEV camera space
        r_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        joints_pred_a_bev = (r_x180 @ joints_pred_a.T).T
        joints_pred_b_bev = (r_x180 @ joints_pred_b.T).T

        # ── 2. Run body model on GT params, then project into BEV camera space ───
        gt_data = load_npz_as_dict(gt_npz_path, num_betas=self.cfg.num_betas)

        gt_a = _mk_params(
            gt_data["poseA"].unsqueeze(0), gt_data["goA"], gt_data["trA"], gt_data["betasA"], "gt_a"
        )
        gt_b = _mk_params(
            gt_data["poseB"].unsqueeze(0), gt_data["goB"], gt_data["trB"], gt_data["betasB"], "gt_b"
        )

        body_gt_a = self._run_body_model(gt_a)
        body_gt_b = self._run_body_model(gt_b)

        joints_gt_a_world = body_gt_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_gt_b_world = body_gt_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]

        k_real, r_real, t_real = load_hi4d_camera(camera_npz_path, cam_id)
        h, w = self._image_hw(image_path)

        joints_gt_a_bev, _, _ = hi4d_world_to_bev_camera(
            joints_gt_a_world, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )
        joints_gt_b_bev, _, _ = hi4d_world_to_bev_camera(
            joints_gt_b_world, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )

        # Check if swap is needed
        dist_aa = np.linalg.norm(joints_pred_a_bev - joints_gt_a_bev)
        dist_ab = np.linalg.norm(joints_pred_a_bev - joints_gt_b_bev)
        dist_bb = np.linalg.norm(joints_pred_b_bev - joints_gt_b_bev)
        dist_ba = np.linalg.norm(joints_pred_b_bev - joints_gt_a_bev)
        if dist_ab + dist_ba < dist_aa + dist_bb:
            joints_gt_a_bev, joints_gt_b_bev = joints_gt_b_bev, joints_gt_a_bev
            print(f"[INFO] Swapped GT persons to match prediction, original - {dist_aa:.2f}+{dist_bb:.2f}, swapped - {dist_ab:.2f}+{dist_ba:.2f}")

        # ── 3. Evaluate in BEV camera space (metres → mm) ────────────────────────
        result = eval_two_person(
            pred_a=joints_pred_a_bev[None] * MM_PER_M,
            gt_a=joints_gt_a_bev[None] * MM_PER_M,
            pred_b=joints_pred_b_bev[None] * MM_PER_M,
            gt_b=joints_gt_b_bev[None] * MM_PER_M,
            root_idx=root_idx,
        )

        return {
            "mpjpe_A": result.mpjpe_a,
            "pa_mpjpe_A": result.pa_mpjpe_a,
            "mpjpe_B": result.mpjpe_b,
            "pa_mpjpe_B": result.pa_mpjpe_b,
            "mpjpe_mean": result.mpjpe_mean,
            "pa_mpjpe_mean": result.pa_mpjpe_mean,
            "joint_pa_mpjpe": result.joint_pa_mpjpe,
        }

    def evaluate_pair(
        self,
        pred_a: ReconstructionSource,
        gt_a:   ReconstructionSource,
        pred_b: ReconstructionSource,
        gt_b:   ReconstructionSource,
        mask: Optional[np.ndarray] = None,
        root_idx: int = DEFAULT_ROOT_IDX,
    ) -> dict[str, float]:
        result = eval_two_person(
            pred_a=pred_a.joints_mm[None, ...],
            gt_a=gt_a.joints_mm[None, ...],
            pred_b=pred_b.joints_mm[None, ...],
            gt_b=gt_b.joints_mm[None, ...],
            mask=mask,
            root_idx=root_idx,
        )
        return result.as_dict()

    # ── visualisation ─────────────────────────────────────────────────────────

    def visualize_joints(
        self,
        sources: dict[str, ReconstructionSource],
        image_path: str,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        pts2d_list, labels = [], []

        for name, source in sources.items():
            if source.joints_img_px is not None:
                pts2d = source.joints_img_px
            elif source.camera_translation_m is not None:
                points_local = source.joints_bev_m - source.camera_translation_m[None, :]
                pts2d = self._project_bev_points(points_local, source.camera_translation_m, image_path)
            else:
                pts2d = self._project_bev_points(source.joints_bev_m, np.zeros(3, dtype=np.float32), image_path)

            pts2d_list.append(self._ensure_points2d(pts2d))
            labels.append(name)

        visualize_points_on_image(image_path, pts2d_list, labels_list=labels, output_path=output_path, **kwargs)

    def visualize_verts(
        self,
        sources: dict[str, ReconstructionSource],
        image_path: str,
        output_path: Optional[str] = None,
        stride: int = 15,
        **kwargs,
    ):
        pts2d_list, labels = [], []

        for name, source in sources.items():
            if source.verts_bev_m is None:
                continue

            if source.camera_translation_m is not None:
                verts_local = source.verts_bev_m - source.camera_translation_m[None, :]
                pts2d = self._project_bev_points(verts_local, source.camera_translation_m, image_path)
            else:
                pts2d = self._project_bev_points(source.verts_bev_m, np.zeros(3, dtype=np.float32), image_path)

            pts2d_list.append(self._ensure_points2d(pts2d)[::stride])
            labels.append(f"{name} verts")

        visualize_points_on_image(image_path, pts2d_list, labels_list=labels,
                                  output_path=output_path, radius=1, **kwargs)

    # ── mesh rendering ────────────────────────────────────────────────────────

    _SOURCE_COLORS: dict[str, tuple] = {
        "bev":       (0,   0,   255),
        "smplx_fit": (204, 204,   0),
        "hi4d_gt":   (0,   255,   0),
        "refined":   (0,   165, 255),
    }
    _DEFAULT_COLOR = (128, 128, 128)

    def render_meshes(
        self,
        sources: dict[str, ReconstructionSource],
        image_path: str,
        output_path: Optional[str] = None,
        shading: str = "normal",
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)

        if output_path is None:
            base = os.path.splitext(image_path)[0]
            output_path = f"{base}_meshes.jpg"
        base, ext = os.path.splitext(output_path)
        if not ext:
            ext = ".jpg"

        def _decompose(source: ReconstructionSource):
            if source.camera_translation_m is not None:
                return source.verts_bev_m - source.camera_translation_m[None, :], source.camera_translation_m
            return source.verts_bev_m, None

        per_source: dict[str, np.ndarray] = {}

        for name, source in sources.items():
            if source.verts_bev_m is None or source.faces is None:
                continue
            verts_local, trans = _decompose(source)
            color = self._SOURCE_COLORS.get(source.source_type, self._DEFAULT_COLOR)
            single = render_mesh_overlay(
                img.copy(), verts_local, source.faces,
                trans_3d=trans, color=color, alpha=1.0, shading=shading,
            )
            per_source[name] = single
            safe_name = name.replace(" ", "_").replace("/", "_")
            per_path  = f"{base}_{safe_name}{ext}"
            cv2.imwrite(per_path, single)
            print(f"[INFO] Saved individual mesh render: {per_path}")

        combined = img.copy()
        for name, source in sources.items():
            if source.verts_bev_m is None or source.faces is None:
                continue
            verts_local, trans = _decompose(source)
            color = self._SOURCE_COLORS.get(source.source_type, self._DEFAULT_COLOR)
            combined = render_mesh_overlay(
                combined, verts_local, source.faces,
                trans_3d=trans, color=color, alpha=0.3, shading=shading,
            )

        cv2.imwrite(output_path, combined)
        print(f"[INFO] Saved combined mesh render: {output_path}")

        return combined, per_source


# ---------------------------------------------------------------------------
# Stand-alone entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    cfg = BEVRefineConfig()

    # discover_runs() returns [(category, cam_id, frame_id), ...]
    runs = cfg.discover_runs()
    if not runs:
        raise RuntimeError("No runs discovered. Check dataset_root / filters in BEVRefineConfig.")

    # Use the first discovered run as a quick stand-alone test
    category, cam_id, frame_id = runs[0]
    print(f"Stand-alone test: {category} / cam {cam_id} / frame {frame_id}")

    bev_camera_npz = cfg.bev_camera_npz_path(category, frame_id, cam_id)
    bev_npz        = cfg.bev_npz_path(category, frame_id, cam_id)
    gt_npz         = cfg.gt_npz_path(category, frame_id)
    camera_npz     = cfg.camera_npz_path(category)
    img_path       = cfg.image_path(category, frame_id, cam_id)

    comparator = BodyReconstructionComparator(cfg)

    bev_source   = comparator.load_bev(bev_camera_npz)
    smplx_source = comparator.load_smplx_fit(bev_npz)
    hi4d_source  = comparator.load_hi4d_gt(gt_npz, camera_npz, cam_id, img_path)

    sources = {
        bev_source.label:   bev_source,
        smplx_source.label: smplx_source,
        hi4d_source.label:  hi4d_source,
    }

    metrics = comparator.evaluate_pair(
        pred_a=bev_source,  gt_a=hi4d_source,
        pred_b=smplx_source, gt_b=hi4d_source,
        root_idx=DEFAULT_ROOT_IDX,
    )
    print("Evaluation metrics comparing BEV and SMPL-X fit against Hi4D GT:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.2f} mm")

    comparator.visualize_joints(sources, image_path=img_path, output_path="joints_overlay.jpg", draw_idx=True)
    comparator.visualize_verts(sources,  image_path=img_path, output_path="verts_overlay.jpg",  stride=10)
    comparator.render_meshes(sources,    image_path=img_path, output_path="mesh_overlay.jpg",   shading="normal")
