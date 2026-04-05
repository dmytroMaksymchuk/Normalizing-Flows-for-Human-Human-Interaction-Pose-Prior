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
    """
    Ensure projected-point array has shape (N, 2).

    project_points_perspective (and cv2.projectPoints) can return either
    (N, 2) or (N, 1, 2) / (1, N, 2).  Every caller that indexes individual
    points expects the flat (N, 2) layout.
    """
    pts2d = np.asarray(pts2d, dtype=np.float32)
    if pts2d.ndim == 3:
        if pts2d.shape[0] == 1 and pts2d.shape[-1] == 2:
            pts2d = pts2d[0]          # (1, N, 2) -> (N, 2)
        elif pts2d.shape[1] == 1 and pts2d.shape[-1] == 2:
            pts2d = pts2d[:, 0, :]    # (N, 1, 2) -> (N, 2)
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
    shading: str = "normal",   # "none" | "depth" | "normal"
) -> np.ndarray:
    """
    Rasterise a triangle mesh onto *image* and return the blended result.

    Parameters
    ----------
    image      : H x W x 3 BGR image (not modified in-place).
    verts_3d   : (V, 3) vertices in LOCAL camera space.
    faces      : (F, 3) triangle face indices.
    trans_3d   : (3,) camera translation so that world = verts_3d + trans_3d.
                 Pass None / zeros when verts are already in camera/world space
                 with no additional offset.
    color      : BGR base colour for the mesh.
    alpha      : opacity of the mesh layer (0 = invisible, 1 = opaque).
    fov_deg    : horizontal field-of-view used by project_points_perspective.
    z_clip     : minimum positive Z threshold (metres) – vertices closer than
                 this to the camera are treated as behind it.
    backface_cull : discard triangles whose screen-space winding is CW
                    (back-facing in Y-down image space).
    shading    : "normal" – Lambertian shading from a fixed light direction.
                 "depth"  – intensity proportional to 1 / depth.
                 "none"   – flat colour, no shading.
    """
    H, W = image.shape[:2]

    # Camera-space vertices (used for z-clipping and shading normals).
    if trans_3d is not None:
        verts_cam = verts_3d + trans_3d[None, :]
    else:
        verts_cam = verts_3d.copy()

    # Project all vertices to 2-D image coordinates.
    # project_points_perspective may return (N, 2) or (N, 1, 2); normalise.
    cam_trans_arg = trans_3d if trans_3d is not None else np.zeros(3, dtype=np.float32)
    raw_2d = project_points_perspective(verts_3d, cam_trans_arg, H, W, fov_deg=fov_deg)
    verts_2d = _normalize_projected_points(raw_2d)   # guaranteed (N, 2)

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

        tri_3d = verts_cam[[i, j, k]]          # (3, 3) – camera-space
        tri_2d = verts_2d[[i, j, k]]           # (3, 2) – image-space

        if np.any(~np.isfinite(tri_2d)):
            continue

        # Round to integer pixel coordinates; keep as (3, 2) for backface test.
        pts = np.round(tri_2d).astype(np.int32)   # shape (3, 2)

        if backface_cull:
            # 2-D cross product in Y-down image space.
            # Front-facing tris (outward normals visible) are CW in Y-down,
            # i.e. cross < 0.  Cull when cross >= 0.
            v1 = pts[1] - pts[0]   # shape (2,)  [dx, dy]
            v2 = pts[2] - pts[0]   # shape (2,)
            cross = int(v1[0]) * int(v2[1]) - int(v1[1]) * int(v2[0])
            if cross >= 0:
                continue
        # Compute shading intensity.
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

    # Painter's algorithm: draw back-to-front (largest Z first).
    tri_data.sort(key=lambda x: x[0], reverse=True)

    for _, pts, shaded_color in tri_data:
        # cv2.fillConvexPoly requires shape (N, 1, 2) with dtype int32.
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

    def _image_hw(self, image_path: str | None = None):
        path = image_path or self.cfg.image_path  # old single-path fallback kept
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return image.shape[:2]  # (H, W)

    def _project_bev_points(self, points_local_m: np.ndarray, cam_trans_m: np.ndarray,
                             image_path: Optional[str] = None) -> np.ndarray:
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

    def load_bev(self, bev_npz_path: Optional[str] = None, label: str = "BEV") -> ReconstructionSource:
        path = bev_npz_path or self.cfg.bev_camera_npz_path
        data = np.load(path, allow_pickle=True)
        results = data["results"].item() if "results" in data else dict(data)

        joints_local_m = to_np(results["joints"])[0, :DEFAULT_NUM_JOINTS, :]
        cam_trans_m = to_np(results["cam_trans"])[0]
        joints_bev_m = joints_local_m + cam_trans_m[None, :]
        verts_local_m = to_np(results["verts"])[0]
        verts_bev_m = verts_local_m + cam_trans_m[None, :]

        return ReconstructionSource(
            source_type="bev",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            camera_translation_m=cam_trans_m,
        )

    def load_smplx_fit(self, smplx_npz_path: Optional[str] = None, label: str = "SMPL-X") -> ReconstructionSource:
        path = smplx_npz_path or self.cfg.bev_npz_path
        params_a = self._load_person_params(path, "A")
        params_b = self._load_person_params(path, "B")

        body_a = self.adapter.forward(params_a) if self.adapter else self.bm_smplx(
            pose_body=params_a.pose_body.view(1, -1).cpu(),
            root_orient=params_a.global_orient,
            trans=params_a.transl,
            betas=params_a.betas,
        )
        body_b = self.adapter.forward(params_b) if self.adapter else self.bm_smplx(
            pose_body=params_b.pose_body.view(1, -1).cpu(),
            root_orient=params_b.global_orient,
            trans=params_b.transl,
            betas=params_b.betas,
        )

        joints_a_m = body_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_b_m = body_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        verts_a_m = body_a.v.detach().cpu().numpy()[0]
        verts_b_m = body_b.v.detach().cpu().numpy()[0]

        joints_world_m = np.concatenate([joints_a_m, joints_b_m], axis=0)
        verts_world_m = np.concatenate([verts_a_m, verts_b_m], axis=0)

        r_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        joints_bev_m = (r_x180 @ joints_world_m.T).T
        verts_bev_m = (r_x180 @ verts_world_m.T).T

        faces_a = self.faces_smplx.copy()
        faces_b = self.faces_smplx.copy() + verts_a_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        return ReconstructionSource(
            source_type="smplx_fit",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            faces=faces_pair,
        )

    def load_hi4d_gt(self, gt_npz_path: Optional[str] = None, label: str = "Hi4D") -> ReconstructionSource:
        gt_path = gt_npz_path or self.cfg.gt_npz_path
        params_a = self._load_person_params(gt_path, "A")
        params_b = self._load_person_params(gt_path, "B")

        body_a = self.adapter.forward(params_a) if self.adapter else self.bm_smplx(
            pose_body=params_a.pose_body.view(1, -1).cpu(),
            root_orient=params_a.global_orient,
            trans=params_a.transl,
            betas=params_a.betas,
        )
        body_b = self.adapter.forward(params_b) if self.adapter else self.bm_smplx(
            pose_body=params_b.pose_body.view(1, -1).cpu(),
            root_orient=params_b.global_orient,
            trans=params_b.transl,
            betas=params_b.betas,
        )

        joints_a_world_m = body_a.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        joints_b_world_m = body_b.Jtr.detach().cpu().numpy()[0, :DEFAULT_NUM_JOINTS, :]
        verts_a_world_m = body_a.v.detach().cpu().numpy()[0]
        verts_b_world_m = body_b.v.detach().cpu().numpy()[0]

        k_real, r_real, t_real = load_hi4d_camera(self.cfg.camera_npz_path, self.cfg.cam_id)
        h, w = self._image_hw()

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
        joints_bev_m = np.concatenate([joints_bev_m_a, joints_bev_m_b], axis=0)
        joints_img_px = np.concatenate([joints_img_px_a, joints_img_px_b], axis=0)

        verts_bev_m_a, _, _ = hi4d_world_to_bev_camera(
            verts_a_world_m, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )
        verts_bev_m_b, _, _ = hi4d_world_to_bev_camera(
            verts_b_world_m, k_real, r_real, t_real.flatten(), h, w, fov_deg=DEFAULT_FOV_DEG,
        )
        verts_bev_m = np.concatenate([verts_bev_m_a, verts_bev_m_b], axis=0)

        faces_a = self.faces_smplx.copy()
        faces_b = self.faces_smplx.copy() + verts_a_world_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        return ReconstructionSource(
            source_type="hi4d_gt",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            joints_img_px=joints_img_px,
            faces=faces_pair,
        )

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
            obj_path = output_dir / f"{safe_name}_bev.obj"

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
        verts_a_m = body_a.v.detach().cpu().numpy()[0]
        verts_b_m = body_b.v.detach().cpu().numpy()[0]

        joints_bev_m = np.concatenate([joints_a_m, joints_b_m], axis=0)
        verts_bev_m = np.concatenate([verts_a_m, verts_b_m], axis=0)

        faces_a = self.faces_smplx.copy()
        faces_b = self.faces_smplx.copy() + verts_a_m.shape[0]
        faces_pair = np.concatenate([faces_a, faces_b], axis=0)

        if flip:
            r_x180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
            joints_bev_m = (r_x180 @ joints_bev_m.T).T
            verts_bev_m = (r_x180 @ verts_bev_m.T).T

        return ReconstructionSource(
            source_type="refined",
            label=label,
            joints_bev_m=joints_bev_m,
            verts_bev_m=verts_bev_m,
            faces=faces_pair,
        )

    def _ensure_points2d(self, pts2d: np.ndarray) -> np.ndarray:
        return _normalize_projected_points(pts2d)

    def compute_reconstruction_metrics(
        self,
        pair_gt,
        poseA_refined, poseB_refined,
        go_A_ref, go_B_ref,
        tr_A_ref, tr_B_ref,
        root_idx: int = 0,
    ) -> dict[str, float]:
        from metrics import eval_two_person

        bev_a_params = PersonSMPLXParams(
            pose_body=pair_gt["poseA"].unsqueeze(0),
            global_orient=pair_gt["goA"],
            transl=pair_gt["trA"],
            betas=pair_gt["betasA"],
            label="bev_a",
        )
        bev_b_params = PersonSMPLXParams(
            pose_body=pair_gt["poseB"].unsqueeze(0),
            global_orient=pair_gt["goB"],
            transl=pair_gt["trB"],
            betas=pair_gt["betasB"],
            label="bev_b",
        )

        body_a = self.adapter.forward(bev_a_params) if self.adapter else self.bm_smplx(
            pose_body=bev_a_params.pose_body.view(1, -1).cpu(),
            root_orient=bev_a_params.global_orient,
            trans=bev_a_params.transl,
            betas=bev_a_params.betas,
        )
        body_b = self.adapter.forward(bev_b_params) if self.adapter else self.bm_smplx(
            pose_body=bev_b_params.pose_body.view(1, -1).cpu(),
            root_orient=bev_b_params.global_orient,
            trans=bev_b_params.transl,
            betas=bev_b_params.betas,
        )

        joints_bev_a_mm = body_a.Jtr.cpu().numpy() * 1000.0
        joints_bev_b_mm = body_b.Jtr.cpu().numpy() * 1000.0

        ref_a_params = PersonSMPLXParams(
            pose_body=poseA_refined.cpu(),
            global_orient=go_A_ref,
            transl=tr_A_ref,
            betas=pair_gt["betasA"],
            label="ref_a",
        )
        ref_b_params = PersonSMPLXParams(
            pose_body=poseB_refined.cpu(),
            global_orient=go_B_ref,
            transl=tr_B_ref,
            betas=pair_gt["betasB"],
            label="ref_b",
        )

        body_ref_a = self.adapter.forward(ref_a_params) if self.adapter else self.bm_smplx(
            pose_body=ref_a_params.pose_body.view(1, -1).cpu(),
            root_orient=ref_a_params.global_orient,
            transl=ref_a_params.transl,
            betas=ref_a_params.betas,
        )
        body_ref_b = self.adapter.forward(ref_b_params) if self.adapter else self.bm_smplx(
            pose_body=ref_b_params.pose_body.view(1, -1).cpu(),
            root_orient=ref_b_params.global_orient,
            transl=ref_b_params.transl,
            betas=ref_b_params.betas,
        )

        joints_ref_a_mm = body_ref_a.Jtr.cpu().numpy() * 1000.0
        joints_ref_b_mm = body_ref_b.Jtr.cpu().numpy() * 1000.0

        result = eval_two_person(
            pred_a=joints_ref_a_mm, gt_a=joints_bev_a_mm,
            pred_b=joints_ref_b_mm, gt_b=joints_bev_b_mm,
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
        gt_a: ReconstructionSource,
        pred_b: ReconstructionSource,
        gt_b: ReconstructionSource,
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

    def visualize_joints(self, sources: dict[str, ReconstructionSource],
                         image_path: Optional[str] = None,
                         output_path: Optional[str] = None, **kwargs):
        img_path = image_path or self.cfg.image_path
        pts2d_list, labels = [], []

        for name, source in sources.items():
            if source.joints_img_px is not None:
                pts2d = source.joints_img_px
            elif source.camera_translation_m is not None:
                points_local = source.joints_bev_m - source.camera_translation_m[None, :]
                pts2d = self._project_bev_points(points_local, source.camera_translation_m, img_path)
            else:
                pts2d = self._project_bev_points(source.joints_bev_m, np.zeros(3, dtype=np.float32), img_path)

            pts2d = self._ensure_points2d(pts2d)
            pts2d_list.append(pts2d)
            labels.append(name)

        visualize_points_on_image(img_path, pts2d_list, labels_list=labels, output_path=output_path, **kwargs)

    def visualize_verts(self, sources: dict[str, ReconstructionSource],
                        image_path: Optional[str] = None,
                        output_path: Optional[str] = None,
                        stride: int = 15, **kwargs):
        img_path = image_path or self.cfg.image_path
        pts2d_list, labels = [], []

        for name, source in sources.items():
            if source.verts_bev_m is None:
                continue

            if source.camera_translation_m is not None:
                verts_local = source.verts_bev_m - source.camera_translation_m[None, :]
                pts2d = self._project_bev_points(verts_local, source.camera_translation_m, img_path)
            else:
                pts2d = self._project_bev_points(source.verts_bev_m, np.zeros(3, dtype=np.float32), img_path)

            pts2d = self._ensure_points2d(pts2d)[::stride]
            pts2d_list.append(pts2d)
            labels.append(f"{name} verts")

        visualize_points_on_image(img_path, pts2d_list, labels_list=labels,
                                  output_path=output_path, radius=1, **kwargs)

    # -----------------------------------------------------------------------
    # Mesh rendering
    # -----------------------------------------------------------------------

    # Per-source colour map (BGR).  Add entries here for new source types.
    _SOURCE_COLORS: dict[str, tuple] = {
        "bev":       (0,   0,   255),   # red
        "smplx_fit": (204, 204,   0  ),   # blue
        "hi4d_gt":   (0,   255, 0  ),   # green
        "refined":   (0,   165, 255),   # orange
    }
    _DEFAULT_COLOR = (128, 128, 128)

    def render_meshes(
        self,
        sources: dict[str, ReconstructionSource],
        image_path: Optional[str] = None,
        output_path: Optional[str] = None,
        shading: str = "normal",
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Rasterise meshes from *sources* onto the reference image.

        Produces:
        - One COMBINED render with all sources overlaid (alpha 0.3 each).
        - One SEPARATE render per source (alpha 0.5) written next to the
          combined file, suffixed with the sanitised source name.

        Returns
        -------
        combined : np.ndarray
            The all-sources overlay image.
        per_source : dict[str, np.ndarray]
            Mapping from source name to its individual overlay image.
        """
        img_path = image_path or self.cfg.image_path
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(img_path)

        # Determine output paths.
        if output_path is None:
            base = os.path.splitext(img_path)[0]
            output_path = f"{base}_meshes.jpg"
        base, ext = os.path.splitext(output_path)
        if not ext:
            ext = ".jpg"

        def _decompose(source: ReconstructionSource):
            """Return (verts_local, trans_3d) for render_mesh_overlay."""
            if source.camera_translation_m is not None:
                verts_local = source.verts_bev_m - source.camera_translation_m[None, :]
                return verts_local, source.camera_translation_m
            return source.verts_bev_m, None

        per_source: dict[str, np.ndarray] = {}

        # --- Individual renders -------------------------------------------
        for name, source in sources.items():
            if source.verts_bev_m is None or source.faces is None:
                continue

            verts_local, trans = _decompose(source)
            color = self._SOURCE_COLORS.get(source.source_type, self._DEFAULT_COLOR)

            single = render_mesh_overlay(
                img.copy(),          # always start from the clean original
                verts_local,
                source.faces,
                trans_3d=trans,
                color=color,
                alpha=1.0,           # higher opacity for solo renders
                shading=shading,
            )
            per_source[name] = single

            safe_name = name.replace(" ", "_").replace("/", "_")
            per_path = f"{base}_{safe_name}{ext}"
            cv2.imwrite(per_path, single)
            print(f"[INFO] Saved individual mesh render: {per_path}")

        # --- Combined render -----------------------------------------------
        combined = img.copy()
        for name, source in sources.items():
            if source.verts_bev_m is None or source.faces is None:
                continue

            verts_local, trans = _decompose(source)
            color = self._SOURCE_COLORS.get(source.source_type, self._DEFAULT_COLOR)

            combined = render_mesh_overlay(
                combined,
                verts_local,
                source.faces,
                trans_3d=trans,
                color=color,
                alpha=0.3,
                shading=shading,
            )

        cv2.imwrite(output_path, combined)
        print(f"[INFO] Saved combined mesh render: {output_path}")

        return combined, per_source


# ---------------------------------------------------------------------------
# Stand-alone entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    cfg = BEVRefineConfig()
    comparator = BodyReconstructionComparator(cfg)

    bev_source   = comparator.load_bev()
    smplx_source = comparator.load_smplx_fit()
    hi4d_source  = comparator.load_hi4d_gt()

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

    comparator.visualize_joints(sources, output_path="joints_overlay.jpg", draw_idx=True)
    comparator.visualize_verts(sources,  output_path="verts_overlay.jpg",  stride=10)
    comparator.render_meshes(sources,    output_path="mesh_overlay.jpg",   shading="normal")