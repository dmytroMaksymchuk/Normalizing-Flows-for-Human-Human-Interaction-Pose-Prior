"""
T-pose and BEV initialization utilities for the refinement pipeline.
"""
import numpy as np
import torch
from pathlib import Path
from evaluation.image_to_mesh.lib.io import load_npz_as_dict


def compute_avg_param_from_dataset(dataset_root: str, num_betas: int = 16, max_samples: int = None) -> tuple:
    """
    Compute average parameters from training dataset:
    - body shape (betas)
    - translation (trA, trB) in Hi4D WORLD SPACE
    - orientation (goA, goB) in Hi4D WORLD SPACE
    
    Args:
        dataset_root: Root directory of the Hi4D dataset
        num_betas: Number of shape parameters (default 16)
        max_samples: Maximum number of samples to process (None = all)
    
    Returns:
        Tuple of (avg_betas, avg_transl_hi4d, avg_go_hi4d)
        - avg_betas: shape (num_betas,) - coordinate-independent
        - avg_transl_hi4d: shape (3,) - IN Hi4D WORLD SPACE
        - avg_go_hi4d: shape (3,) - IN Hi4D WORLD SPACE
    """
    dataset_root = Path(dataset_root)
    all_betas = []
    all_tr = []
    all_go = []
    sample_count = 0
    
    # Scan all bev npz files in the dataset
    for bev_path in sorted(dataset_root.glob("*/*/bev_test/*/smplx_npz/*.npz")):
        try:
            data = load_npz_as_dict(str(bev_path), num_betas=num_betas)
            # Collect betas from both people
            all_betas.append(data["betasA"].numpy().squeeze())
            all_betas.append(data["betasB"].numpy().squeeze())
            all_tr.append(data["trA"].numpy().squeeze())
            all_tr.append(data["trB"].numpy().squeeze())
            all_go.append(data["goA"].numpy().squeeze())
            all_go.append(data["goB"].numpy().squeeze())
            sample_count += 2
            
            if max_samples and sample_count >= max_samples:
                break
        except Exception as e:
            print(f"Warning: Could not load {bev_path}: {e}")
            continue
    
    if not all_betas or not all_tr or not all_go:
        raise ValueError("No valid samples found in dataset. Check dataset path and format.")    
    
    avg_betas = np.mean(all_betas, axis=0)
    avg_tr = np.mean(all_tr, axis=0)
    avg_go = np.mean(all_go, axis=0)
    print(f"Computed average betas from {len(all_betas)} samples: {avg_betas}")
    print(f"Computed average translation from {len(all_tr)} samples: {avg_tr}")
    print(f"Computed average global orientation from {len(all_go)} samples: {avg_go}")
    
    return avg_betas.astype(np.float32), np.float32(avg_tr), np.float32(avg_go)


def create_tpose_dict(
    num_betas: int = 16,
    avg_betas: np.ndarray | None = None,
    avg_transl: np.ndarray | None = None,
    avg_go: np.ndarray | None = None,
) -> dict:
    """
    Create a t-pose initialization dict similar to load_npz_as_dict output.
    T-pose: zero body_pose, zero global_orient, zero translations.
    Uses average training dataset betas for realistic shapes.
    """
    if avg_transl is None:
        avg_transl = np.zeros(3, dtype=np.float32)
    if avg_go is None:
        avg_go = np.zeros(3, dtype=np.float32)

    poseA = torch.zeros(21, 3, dtype=torch.float32)
    poseB = torch.zeros(21, 3, dtype=torch.float32)

    goA = torch.zeros(1, 3, dtype=torch.float32)
    goB = torch.zeros(1, 3, dtype=torch.float32)

    trA = torch.tensor(avg_transl, dtype=torch.float32).unsqueeze(0)
    trB = torch.tensor(avg_transl, dtype=torch.float32).unsqueeze(0)

    if avg_betas is not None:
        betas_val = torch.tensor(avg_betas, dtype=torch.float32).unsqueeze(0)
    else:
        betas_val = torch.zeros(1, num_betas, dtype=torch.float32)
    
    betas_a = betas_val.clone()
    betas_b = betas_val.clone()

    return {
        "poseA": poseA,
        "poseB": poseB,
        "goA": goA,
        "goB": goB,
        "trA": trA,
        "trB": trB,
        "betasA": betas_a,
        "betasB": betas_b,
        "frame_id": "tpose_init",
    }
