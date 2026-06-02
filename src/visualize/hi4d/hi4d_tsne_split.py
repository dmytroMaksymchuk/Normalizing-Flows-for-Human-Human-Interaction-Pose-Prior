from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, SRC_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence, SMPLX_Interaction


@dataclass(frozen=True)
class SplitSample:
    sample: SMPLX_Interaction
    source: str


def discover_sequence_dirs(hi4d_root: Path) -> list[Path]:
    seq_dirs = sorted(p for p in hi4d_root.glob("*/*") if p.is_dir())
    if not seq_dirs:
        raise FileNotFoundError(f"No sequence directories found under {hi4d_root}")
    return seq_dirs


def make_windows(seq_ds, window_size: int):
    windows = []
    for start in range(0, len(seq_ds) - window_size + 1, window_size):
        windows.append(list(range(start, start + window_size)))
    return windows


def split_original_windows(
    hi4d_root: Path,
    window_size: int,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    exclude_patterns: tuple[str, ...],
):
    all_windows = []
    for seq_dir in discover_sequence_dirs(hi4d_root):
        ds = Hi4DMultiSequence(
            hi4d_root=str(seq_dir),
            include_patterns=("smplx_npz/*.npz",),
            exclude_patterns=exclude_patterns,
            verbose=False,
        )
        if len(ds) < window_size:
            continue
        for window_indices in make_windows(ds, window_size):
            all_windows.append((ds, window_indices))

    rng = random.Random(seed)
    rng.shuffle(all_windows)

    n = len(all_windows)
    n_test = max(1, round(test_ratio * n))
    n_val = max(1, round(val_ratio * n))
    n_train = n - n_test - n_val
    if n_train <= 0:
        raise ValueError(f"Too few windows ({n}) for the requested split ratios")

    train_windows = all_windows[:n_train]
    val_windows = all_windows[n_train:n_train + n_val]
    test_windows = all_windows[n_train + n_val:]
    return train_windows, val_windows, test_windows


def collect_split_samples(windows) -> list[SplitSample]:
    samples: list[SplitSample] = []
    for ds, indices in windows:
        for idx in indices:
            samples.append(SplitSample(sample=ds[idx], source="original"))
    return samples


def collect_augmented_train_samples(train_windows) -> list[SplitSample]:
    aug_samples: list[SplitSample] = []
    seen_paths: set[str] = set()

    for ds, indices in train_windows:
        for idx in indices:
            orig_path = Path(ds.files[idx])
            seq_root = orig_path.parent.parent
            stem = orig_path.stem
            for aug_folder in ("augA", "augB"):
                aug_dir = seq_root / aug_folder
                if not aug_dir.exists():
                    continue
                for aug_path in sorted(aug_dir.glob(f"{stem}_aug*.npz")):
                    aug_path_str = str(aug_path)
                    if aug_path_str in seen_paths:
                        continue
                    seen_paths.add(aug_path_str)
                    aug_samples.append(
                        SplitSample(
                            sample=Hi4DMultiSequence.load_sample(aug_path_str),
                            source="augmented",
                        )
                    )
    return aug_samples


def sample_group(samples: list[SplitSample], max_samples: int, seed: int) -> list[SplitSample]:
    if max_samples <= 0 or len(samples) <= max_samples:
        return samples
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    chosen = sorted(indices[:max_samples])
    return [samples[i] for i in chosen]


def flatten_features(sample: SMPLX_Interaction) -> np.ndarray:
    parts = [
        sample.poseA.reshape(-1).cpu().numpy(),
        sample.poseB.reshape(-1).cpu().numpy(),
        sample.goA.reshape(-1).cpu().numpy(),
        sample.goB.reshape(-1).cpu().numpy(),
        sample.trA.reshape(-1).cpu().numpy(),
        sample.trB.reshape(-1).cpu().numpy(),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def build_feature_matrix(samples: list[SplitSample]) -> tuple[np.ndarray, list[str]]:
    features = []
    labels = []
    for item in samples:
        features.append(flatten_features(item.sample))
        labels.append(item.source)
    if not features:
        raise ValueError("No samples available for t-SNE")
    return np.stack(features, axis=0), labels


def reduce_for_tsne(features: np.ndarray, pca_dim: int | None) -> np.ndarray:
    if pca_dim is None or pca_dim <= 0 or features.shape[1] <= pca_dim:
        return features
    n_components = min(pca_dim, max(1, features.shape[0] - 1), features.shape[1])
    if n_components < 2:
        return features
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(features)


def standardize(features: np.ndarray) -> np.ndarray:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (features - mean) / std


def run_tsne(features: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    if features.shape[0] < 3:
        raise ValueError("Need at least 3 samples for t-SNE")
    max_perplexity = max(1.0, min(perplexity, (features.shape[0] - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=max_perplexity,
        learning_rate="auto",
        init="random",
        random_state=seed,
    )
    return tsne.fit_transform(features)


def plot_embedding(embedding: np.ndarray, labels: list[str], output_path: Path, title: str, show: bool) -> None:
    color_map = {
        "original_train": (0.12, 0.62, 0.26),
        "test": (0.82, 0.16, 0.16),
        "augmented": (0.92, 0.78, 0.10),
    }
    marker_map = {
        "original_train": "o",
        "test": "^",
        "augmented": "s",
    }

    fig, ax = plt.subplots(figsize=(11, 9))
    for group_name, color in color_map.items():
        idxs = [i for i, label in enumerate(labels) if label == group_name]
        if not idxs:
            continue
        ax.scatter(
            embedding[idxs, 0],
            embedding[idxs, 1],
            s=24,
            alpha=0.85,
            c=[color],
            marker=marker_map[group_name],
            edgecolors="none",
            label=group_name.replace("_", " "),
        )

    ax.set_title(title)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def build_plot_samples(
    hi4d_root: Path,
    window_size: int,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    exclude_patterns: tuple[str, ...],
    max_train: int,
    max_test: int,
    max_aug: int,
) -> tuple[list[SplitSample], dict[str, int]]:
    train_windows, val_windows, test_windows = split_original_windows(
        hi4d_root=hi4d_root,
        window_size=window_size,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        exclude_patterns=exclude_patterns,
    )

    train_samples = collect_split_samples(train_windows)
    test_samples = collect_split_samples(test_windows)
    aug_samples = collect_augmented_train_samples(train_windows)

    train_samples = sample_group(train_samples, max_train, seed)
    test_samples = sample_group(test_samples, max_test, seed + 1)
    aug_samples = sample_group(aug_samples, max_aug, seed + 2)

    labeled_samples = [
        SplitSample(sample=item.sample, source="original_train") for item in train_samples
    ] + [
        SplitSample(sample=item.sample, source="test") for item in test_samples
    ] + [
        SplitSample(sample=item.sample, source="augmented") for item in aug_samples
    ]

    counts = {
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "test_windows": len(test_windows),
        "original_train": len(train_samples),
        "test": len(test_samples),
        "augmented": len(aug_samples),
    }
    return labeled_samples, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hi4D t-SNE plot for train/test/augmented splits")
    parser.add_argument("--hi4d-root", type=Path, required=True, help="Root directory that contains pairXX/sequenceXX")
    parser.add_argument("--output", type=Path, default=Path("output/hi4d_tsne_split.png"), help="Output PNG path")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--pca-dim", type=int, default=50, help="Optional PCA pre-reduction dimension")
    parser.add_argument("--max-train", type=int, default=500)
    parser.add_argument("--max-test", type=int, default=500)
    parser.add_argument("--max-aug", type=int, default=500)
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        default=[],
        help="Optional Hi4D glob pattern to exclude. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    exclude_patterns = tuple(args.exclude_pattern)

    samples, counts = build_plot_samples(
        hi4d_root=args.hi4d_root,
        window_size=args.window_size,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        exclude_patterns=exclude_patterns,
        max_train=args.max_train,
        max_test=args.max_test,
        max_aug=args.max_aug,
    )

    features, labels = build_feature_matrix(samples)
    features = standardize(features)
    features = reduce_for_tsne(features, args.pca_dim)
    embedding = run_tsne(features, perplexity=args.perplexity, seed=args.seed)

    print(
        f"[Hi4D t-SNE] windows train/val/test = {counts['train_windows']}/{counts['val_windows']}/{counts['test_windows']} | "
        f"samples original_train/test/augmented = {counts['original_train']}/{counts['test']}/{counts['augmented']}"
    )
    plot_embedding(
        embedding=embedding,
        labels=labels,
        output_path=args.output,
        title="Hi4D interaction t-SNE: original train vs test vs augmented",
        show=args.show,
    )
    print(f"[Hi4D t-SNE] saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
