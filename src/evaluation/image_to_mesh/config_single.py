from dataclasses import dataclass

@dataclass
class BEVRefineConfig:

    # Frame
    frame_id : str = "000114"

    # Don't change:
    vposer_dir: str = r"../../../external/vposer/V02_05"
    smplx_npz: str = r"../../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"

    # Model
    cinn_ckpt_path: str = r"../../train/output/trained_models/cinn_proxemics/best-epoch=099-val/loss_total=-48.2332.ckpt"
    num_betas: int = 16

    # Evaluation data
    bev_npz_path:           str = f"D:/Hi4D/pair00/hug00/bev_test/smplx_npz/{frame_id}__2_0.08.npz"
    bev_camera_npz_path:    str = f"D:/Hi4D/pair00/hug00/bev_test/bev_out/{frame_id}__2_0.08.npz"
    gt_npz_path:            str = f"D:/Hi4D/pair00/hug00/smplx_npz/{frame_id}.npz"
    camera_npz_path:        str = f"D:/Hi4D/pair00/hug00/cameras/rgb_cameras.npz"
    image_path:             str = f"D:/Hi4D/pair00/hug00/bev_test/images/{frame_id}.jpg"
    cam_id: int = 4

    # Output
    out_vis_dir: str = r"./output/BEV_refine_simultaneous/000074__2_0.08"

    # Optimization parameters
    lambda_data: float = 1e-3
    lambda_priors: tuple = (1e-2,)
    steps: int = 100
    lr: float = 1e-2
    lr_go: float = 1e-3
    lr_tr: float = 1e-3
    grad_clip: float = 0.0
    verbose_every: int = 10


