# kid_utils.py
import numpy as np
import torch


def poly_kernel(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    d = X.shape[1]
    return (X @ Y.T / d + 1.0) ** 3


def mmd2_unbiased(X, Y, kernel_fn):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    assert Y.shape[0] == n  # simplest: same size

    K_XX = kernel_fn(X, X)
    K_YY = kernel_fn(Y, Y)
    K_XY = kernel_fn(X, Y)

    # Remove diagonal terms for unbiased estimator
    np.fill_diagonal(K_XX, 0.0)
    np.fill_diagonal(K_YY, 0.0)

    term_xx = K_XX.sum() / (n * (n - 1))
    term_yy = K_YY.sum() / (n * (n - 1))
    term_xy = K_XY.sum() / (n * n)

    return term_xx + term_yy - 2.0 * term_xy


def pose_kid(real, gen, kernel_fn=poly_kernel, block_size=512, n_blocks=50):
    """
    real, gen: numpy arrays (N, D) with same N
    returns: mean KID, std KID over blocks
    """
    n = real.shape[0]
    assert gen.shape[0] == n

    kids = []
    for _ in range(n_blocks):
        idx = np.random.choice(n, size=min(block_size, n), replace=False)
        Xb = real[idx]
        Yb = gen[idx]
        kids.append(mmd2_unbiased(Xb, Yb, kernel_fn))
    kids = np.array(kids)
    return kids.mean(), kids.std()


def build_interaction_vector(
    poseA: torch.Tensor,      # [21, 3]
    poseB: torch.Tensor,      # [21, 3]
    rel_pos: torch.Tensor,    # [3]
    rel_rot6d: torch.Tensor,  # [6]
) -> torch.Tensor:
    v = torch.cat([
        poseA.reshape(-1),     # 63
        poseB.reshape(-1),     # 63
        rel_pos.reshape(-1),   # 3
        rel_rot6d.reshape(-1), # 6
    ], dim=0)
    if v.shape[0] != 135:
        raise ValueError(f"Expected interaction vector of length 135, got {v.shape[0]}")
    return v
