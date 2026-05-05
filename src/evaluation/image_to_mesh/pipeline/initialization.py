"""
T-pose and initialization utilities for the refinement pipeline.
"""
import numpy as np
import torch
from pathlib import Path


def compute_avg_betas_from_dataset(dataset_root: str, num_betas: int = 16, max_samples: int = None) -> np.ndarray:
    """
    Compute average body shape (betas) from training dataset.
    
    Args:
        dataset_root: Root directory of the Hi4D dataset
        num_betas: Number of shape parameters (default 16)
        max_samples: Maximum number of samples to process (None = all)
    
    Returns:
        Average betas as numpy array of shape (num_betas,)
    """
    from evaluation.image_to_mesh.utils import load_npz_as_dict
    
    dataset_root = Path(dataset_root)
    all_betas = []
    sample_count = 0
    
    # Scan all bev npz files in the dataset
    for bev_path in sorted(dataset_root.glob("*/*/bev_test/*/smplx_npz/*.npz")):
        try:
            data = load_npz_as_dict(str(bev_path), num_betas=num_betas)
            # Collect betas from both people
            all_betas.append(data["betasA"].numpy().squeeze())
            all_betas.append(data["betasB"].numpy().squeeze())
            sample_count += 2
            
            if max_samples and sample_count >= max_samples:
                break
        except Exception as e:
            print(f"Warning: Could not load {bev_path}: {e}")
            continue
    
    if not all_betas:
        print("Warning: No betas found in dataset, using zeros")
        return np.zeros(num_betas)
    
    avg_betas = np.mean(all_betas, axis=0)
    print(f"Computed average betas from {sample_count} samples: {avg_betas}")
    return avg_betas.astype(np.float32)


def create_tpose_dict(
    num_betas: int = 16,
    center_transl: tuple[float, float, float] | None = None,
    avg_betas: np.ndarray | None = None,
) -> dict:
    """
    Create a t-pose initialization dict similar to load_npz_as_dict output.

    T-pose is defined as zero body_pose, zero global_orient, and
    zero translations centered around the specified center point.
    Uses average training dataset betas for realistic shapes.

    Args:
        num_betas: Number of shape parameters.
        center_transl: Center point (x, y, z) for translation. If None, uses (0, 0, 1.5).
        avg_betas: Average betas from training dataset [num_betas]. If None, uses zeros.

    Returns:
        dict with keys: poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id
    """
    if center_transl is None:
        center_transl = (0.0, 0.0, 1.5)

    # T-pose: zero pose and orientation
    poseA = torch.zeros(21, 3, dtype=torch.float32)
    poseB = torch.zeros(21, 3, dtype=torch.float32)

    # Zero global orientation (no perturbations)
    goA = torch.zeros(1, 3, dtype=torch.float32)
    goB = torch.zeros(1, 3, dtype=torch.float32)

    # Centered translations (no perturbations)
    center = np.array(center_transl, dtype=np.float32)
    trA = torch.tensor(center, dtype=torch.float32).unsqueeze(0)
    trB = torch.tensor(center, dtype=torch.float32).unsqueeze(0)

    # Betas: use average from training data or zeros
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
