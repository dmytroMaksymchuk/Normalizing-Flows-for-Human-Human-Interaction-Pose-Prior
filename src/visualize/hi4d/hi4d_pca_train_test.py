#!/usr/bin/env python3
"""
Minimal train vs test PCA + t-SNE visualization.

Sampling:
- Test: uses positions 10 and 20 from each test window
- Train: uses 5 random samples from each training window

Plots:
- Left: PCA (2D)
- Right: t-SNE (2D), run on PCA-reduced features
"""

import sys
from pathlib import Path
import random
import glob
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src root and project root to path
_src_root = Path(__file__).resolve().parents[2]
_project_root = _src_root.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_src_root) not in sys.path:
    sys.path.insert(0, str(_src_root))

from evaluation.utils import build_windowed_test_split
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence

# Config
HI4D_ROOT = r"E:\TUDelft\Thesis\Hi4D"
SPLIT_SEED = 13
WINDOW_SIZE = 30
TRAIN_SAMPLES_PER_WINDOW = 5
TSNE_PRE_PCA_DIM = 50
TSNE_PERPLEXITY = 10
TSNE_MAX_ITER = 1000
OUTPUT_PNG = Path(__file__).resolve().parent.parent.parent / "output" / "hi4d_pca_tsne_train_test.png"


def extract_features(sample_or_batch):
    """Flatten pose + global_orient + translation into a feature vector."""
    poseA = np.asarray(sample_or_batch.poseA).flatten()
    poseB = np.asarray(sample_or_batch.poseB).flatten()
    goA = np.asarray(sample_or_batch.goA).flatten()
    goB = np.asarray(sample_or_batch.goB).flatten()
    trA = np.asarray(sample_or_batch.trA).flatten()
    trB = np.asarray(sample_or_batch.trB).flatten()
    return np.concatenate([poseA, poseB, goA, goB, trA, trB])


def build_windowed_train_split_from_test_dataset(test_ds):
    """
    Reconstruct train windows by excluding windows that contain test frames.
    """
    train_windows = []

    test_frame_ids = set()
    for window_subset in test_ds.datasets:
        for i in range(len(window_subset)):
            try:
                test_frame_ids.add(window_subset[i].frame_id)
            except Exception:
                pass

    seq_dirs = sorted(glob.glob(str(Path(HI4D_ROOT) / "*" / "*")))
    seq_dirs = [d for d in seq_dirs if Path(d).is_dir()]

    for seq_dir in seq_dirs:
        try:
            ds = Hi4DMultiSequence(
                hi4d_root=seq_dir,
                include_patterns=("smplx_npz/*.npz",),
                exclude_patterns=(),
            )

            if len(ds) < WINDOW_SIZE:
                continue

            for start in range(0, len(ds) - WINDOW_SIZE + 1, WINDOW_SIZE):
                window_samples = []
                has_test_frame = False

                for i in range(start, start + WINDOW_SIZE):
                    sample = ds[i]
                    if sample.frame_id in test_frame_ids:
                        has_test_frame = True
                        break
                    window_samples.append(sample)

                if not has_test_frame and len(window_samples) == WINDOW_SIZE:
                    train_windows.append(window_samples)

        except Exception:
            continue

    return train_windows


def main():
    output_png_parent = Path(OUTPUT_PNG).parent
    output_png_parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SPLIT_SEED)

    print("[Viz] Loading test split...")
    test_ds = build_windowed_test_split(
        hi4d_root=HI4D_ROOT,
        test_ratio=0.1,
        val_ratio=0.1,
        split_seed=SPLIT_SEED,
        window_size=WINDOW_SIZE,
        include_patterns=("smplx_npz/*.npz",),
        exclude_patterns=(),
    )

    print("[Viz] Sampling test frames (10th and 20th from each window)...")
    test_features = []
    for window_subset in test_ds.datasets:
        for pos in [9, 19]:
            if pos < len(window_subset):
                sample = window_subset[pos]
                test_features.append(extract_features(sample))
    test_features = np.array(test_features)
    print(f"[Viz] Extracted {len(test_features)} test frames")

    print("[Viz] Building train windows...")
    train_windows = build_windowed_train_split_from_test_dataset(test_ds)
    print(f"[Viz] Found {len(train_windows)} eligible train windows")

    print(f"[Viz] Sampling up to {TRAIN_SAMPLES_PER_WINDOW} random frames from each train window...")
    train_features = []
    for window_samples in train_windows:
        n_pick = min(TRAIN_SAMPLES_PER_WINDOW, len(window_samples))
        sampled = rng.sample(window_samples, n_pick)
        for sample in sampled:
            train_features.append(extract_features(sample))
    train_features = np.array(train_features)

    print(f"[Viz] Train features shape: {train_features.shape}")
    print(f"[Viz] Test features shape: {test_features.shape}")

    print("[Viz] Standardizing features...")
    scaler = StandardScaler()
    train_features_std = scaler.fit_transform(train_features)
    test_features_std = scaler.transform(test_features)

    print("[Viz] Running PCA (2D) ...")
    pca_2d = PCA(n_components=2, random_state=SPLIT_SEED)
    train_proj_pca = pca_2d.fit_transform(train_features_std)
    test_proj_pca = pca_2d.transform(test_features_std)
    print(f"[Viz] PCA explained variance: {pca_2d.explained_variance_ratio_}")

    print("[Viz] Preparing t-SNE with PCA pre-reduction...")
    all_features_std = np.vstack([train_features_std, test_features_std])
    n_train = len(train_features_std)
    n_all = len(all_features_std)

    pre_pca_dim = min(TSNE_PRE_PCA_DIM, all_features_std.shape[1], n_all)
    pca_pre = PCA(n_components=pre_pca_dim, random_state=SPLIT_SEED)
    all_features_pca = pca_pre.fit_transform(all_features_std)

    perplexity = min(TSNE_PERPLEXITY, max(5, (n_all - 1) // 3))
    print(f"[Viz] Running t-SNE (perplexity={perplexity}, pre-PCA={pre_pca_dim}D)...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=TSNE_MAX_ITER,
        random_state=SPLIT_SEED,
        verbose=1,
    )
    all_proj_tsne = tsne.fit_transform(all_features_pca)

    train_proj_tsne = all_proj_tsne[:n_train]
    test_proj_tsne = all_proj_tsne[n_train:]

    print(f"[Viz] Plotting to {OUTPUT_PNG}...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    ax.scatter(train_proj_pca[:, 0], train_proj_pca[:, 1], c='blue', label='train', alpha=0.6, s=30)
    ax.scatter(test_proj_pca[:, 0], test_proj_pca[:, 1], c='red', label='test', alpha=0.6, s=30)
    ax.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.2%})')
    ax.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.2%})')
    ax.set_title('Hi4D Train vs Test PCA (2D)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.scatter(train_proj_tsne[:, 0], train_proj_tsne[:, 1], c='blue', label='train', alpha=0.6, s=30)
    ax.scatter(test_proj_tsne[:, 0], test_proj_tsne[:, 1], c='red', label='test', alpha=0.6, s=30)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title(f'Hi4D Train vs Test t-SNE (2D, perplexity={perplexity})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches='tight')
    print(f"[Viz] Saved to {OUTPUT_PNG}")


if __name__ == "__main__":
    main()