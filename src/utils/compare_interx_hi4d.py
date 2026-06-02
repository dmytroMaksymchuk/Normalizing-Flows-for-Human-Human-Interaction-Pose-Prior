"""Compare Inter-X and Hi4D samples: VPoser latents, translations, rotations.

Usage (example):
  python -m src.utils.compare_interx_hi4d \\
    --interx-root C:/TU_Delft/Thesis/dmytro-2025/external/Inter-X-dataset \\ 
    --hi4d-root E:/TUDelft/Thesis/Hi4D \\
    --vposer-dir ./external/vposer/V02_05 \\
    --max-samples 2000 \\
    --out-dir outputs/compare_interx_hi4d_new
"""
# python -m src.utils.compare_interx_hi4d --interx-root C:\TU_Delft\Thesis\dmytro-2025\external\Inter-X-dataset --hi4d-root E:\TUDelft\Thesis\Hi4D --vposer-dir C:\TU_Delft\Thesis\dmytro-2025\external\vposer\V02_05 --max-samples 500 --out-dir C:\TU_Delft\Thesis\dmytro-2025\output\interx_vs_hi4d --smplx-model C:\TU_Delft\Thesis\dmytro-2025\external\smplx_models\smplx\SMPLX_NEUTRAL.npz   
from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_ROOT = _PROJECT_ROOT / "src"
_UTILS_ROOT = _SRC_ROOT / "utils"

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(_UTILS_ROOT) not in sys.path:
    sys.path.insert(0, str(_UTILS_ROOT))
import os
from pathlib import Path
import random

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from evaluation.utils import load_vposer, unpack_sample
from evaluation.image_to_mesh.lib.body_model import wrap_axis_angle
from external.human_body_prior.body_model.body_model import BodyModel
from utils import export_single_pair_obj
from data_loader.InterX_Dataloader import build_interx_splits, build_interx_processed_splits
from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix

# Prepare
def sample_dataset_indices(ds, n, seed=13):
    rng = random.Random(seed)
    n_total = len(ds)
    return rng.sample(list(range(n_total)), min(n, n_total))
def _pose_sanity_stats(sample, label):
    pose = np.asarray(sample["poseA"])
    flat = pose.flatten()
    print(f"[SanityCheck] {label} poseA shape:", pose.shape)
    print(f"[SanityCheck] {label} pose range:", float(flat.min()), "to", float(flat.max()))
    if flat.size % 3 == 0:
        max_joint_norm = np.linalg.norm(flat.reshape(-1, 3), axis=1).max()
        print(f"[SanityCheck] {label} pose norm max:", float(max_joint_norm))
    else:
        print(f"[SanityCheck] {label} pose norm max: skipped (size not divisible by 3)")
def print_pose_sanity_check(interx_ds, hi4d_ds):
    """Print quick pose shape/range checks to catch dataset preprocessing mismatches."""
    ix_sample = unpack_sample(interx_ds[0])
    h4_sample = unpack_sample(hi4d_ds[0])

    _pose_sanity_stats(ix_sample, "InterX")
    _pose_sanity_stats(h4_sample, "Hi4D")
def extract_features_from_indices(ds, indices, vposer, device="cpu", batch_size=128):
    zA_list = []
    zB_list = []
    drel_list = []
    rrel_mat_list = []
    frame_ids = []
    poseA_list = []
    poseB_list = []
    goA_list = []
    goB_list = []
    trA_list = []
    trB_list = []
    betasA_list = []
    betasB_list = []

    vposer = vposer.to(device)

    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i : i + batch_size]
        posesA = []
        posesB = []
        goA = []
        goB = []
        trA = []
        trB = []
        betasA = []
        betasB = []
        for idx in batch_idx:
            sample = ds[idx]
            s = unpack_sample(sample)
            poseA = s["poseA"]
            poseB = s["poseB"]
            if isinstance(poseA, torch.Tensor):
                poseA = wrap_axis_angle(poseA).detach().cpu().numpy()
            else:
                poseA = wrap_axis_angle(torch.from_numpy(np.asarray(poseA))).numpy()
            if isinstance(poseB, torch.Tensor):
                poseB = wrap_axis_angle(poseB).detach().cpu().numpy()
            else:
                poseB = wrap_axis_angle(torch.from_numpy(np.asarray(poseB))).numpy()
            posesA.append(poseA)
            posesB.append(poseB)
            # goA/goB may be shape (1,3) or (3,)
            goA_arr = np.asarray(s["goA"]).reshape(-1)[0:3]
            goB_arr = np.asarray(s["goB"]).reshape(-1)[0:3]
            goA.append(wrap_axis_angle(torch.from_numpy(goA_arr).reshape(1, 3)).numpy().reshape(-1))
            goB.append(wrap_axis_angle(torch.from_numpy(goB_arr).reshape(1, 3)).numpy().reshape(-1))
            trA.append(np.asarray(s["trA"]).reshape(-1)[0:3])
            trB.append(np.asarray(s["trB"]).reshape(-1)[0:3])
            betasA.append(np.asarray(s.get("betasA", np.zeros(16, dtype=np.float32))).reshape(-1))
            betasB.append(np.asarray(s.get("betasB", np.zeros(16, dtype=np.float32))).reshape(-1))
            frame_ids.append(s.get("frame_id", f"{idx}"))

        poseA_list.append(np.stack(posesA, axis=0))
        poseB_list.append(np.stack(posesB, axis=0))
        goA_list.append(np.stack(goA, axis=0))
        goB_list.append(np.stack(goB, axis=0))
        trA_list.append(np.stack(trA, axis=0))
        trB_list.append(np.stack(trB, axis=0))
        betasA_list.append(np.stack(betasA, axis=0))
        betasB_list.append(np.stack(betasB, axis=0))

        # Convert to tensors
        posesA_t = torch.from_numpy(np.stack(posesA, axis=0)).float().to(device)
        posesB_t = torch.from_numpy(np.stack(posesB, axis=0)).float().to(device)
        goA_t = torch.from_numpy(np.stack(goA, axis=0)).float().to(device)
        goB_t = torch.from_numpy(np.stack(goB, axis=0)).float().to(device)
        trA_t = torch.from_numpy(np.stack(trA, axis=0)).float().to(device)
        trB_t = torch.from_numpy(np.stack(trB, axis=0)).float().to(device)

        with torch.no_grad():
            zA = vposer.encode(posesA_t).mean.detach().cpu().numpy()
            zB = vposer.encode(posesB_t).mean.detach().cpu().numpy()

            rotA = axis_angle_to_matrix(goA_t).cpu().numpy()
            rotB = axis_angle_to_matrix(goB_t).cpu().numpy()

            # d_rel = R_A^T (trB - trA)
            rel = np.einsum("bij,bj->bi", np.transpose(rotA, (0, 2, 1)), (trB_t - trA_t).cpu().numpy())
            R_rel = np.einsum("bij,bjk->bik", np.transpose(rotA, (0, 2, 1)), rotB)

        zA_list.append(zA)
        zB_list.append(zB)
        drel_list.append(rel)
        rrel_mat_list.append(R_rel)

    zA_all = np.concatenate(zA_list, axis=0)
    zB_all = np.concatenate(zB_list, axis=0)
    drel_all = np.concatenate(drel_list, axis=0)
    rrel_all = np.concatenate(rrel_mat_list, axis=0)
    poseA_all = np.concatenate(poseA_list, axis=0)
    poseB_all = np.concatenate(poseB_list, axis=0)
    goA_all = np.concatenate(goA_list, axis=0)
    goB_all = np.concatenate(goB_list, axis=0)
    trA_all = np.concatenate(trA_list, axis=0)
    trB_all = np.concatenate(trB_list, axis=0)
    betasA_all = np.concatenate(betasA_list, axis=0)
    betasB_all = np.concatenate(betasB_list, axis=0)

    return {
        "zA": zA_all,
        "zB": zB_all,
        "d_rel": drel_all,
        "R_rel": rrel_all,
        "poseA": poseA_all,
        "poseB": poseB_all,
        "goA": goA_all,
        "goB": goB_all,
        "trA": trA_all,
        "trB": trB_all,
        "betasA": betasA_all,
        "betasB": betasB_all,
        "frame_id": frame_ids,
    }

# Utility
def _normalize_matrix(X: np.ndarray, mean_center: bool, zscore: bool) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if mean_center or zscore:
        mu = X.mean(axis=0, keepdims=True)
        X = X - mu
    if zscore:
        sigma = X.std(axis=0, keepdims=True) + 1e-8
        X = X / sigma
    return X

# Latent visualization
def plot_latent_pca(zA, zB, out_path, title="VPoser PCA"):
    X = np.vstack([zA, zB])
    pca = PCA(n_components=2)
    XY = pca.fit_transform(X)
    nA = zA.shape[0]
    nB = zB.shape[0]
    plt.figure(figsize=(6, 6))
    plt.scatter(XY[:nA, 0], XY[:nA, 1], s=4, alpha=0.6, label="InterX")
    plt.scatter(XY[nA:nA + nB, 0], XY[nA:nA + nB, 1], s=4, alpha=0.6, label="Hi4D")
    plt.legend()
    plt.title(title + " (PCA)")
    plt.savefig(out_path)
    plt.close()
def plot_latent_tsne(zA, zB, out_path, title="VPoser t-SNE"):
    X = np.vstack([zA, zB])
    X = StandardScaler().fit_transform(X)
    perplexity = min(30, max(5, (len(X) - 1) // 3))
    print(f"Using VPoser t-SNE perplexity={perplexity} for {len(X)} samples")
    XY = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=13,
    ).fit_transform(X)
    nA = zA.shape[0]
    nB = zB.shape[0]
    plt.figure(figsize=(6, 6))
    plt.scatter(XY[:nA, 0], XY[:nA, 1], s=4, alpha=0.6, label="InterX")
    plt.scatter(XY[nA:nA + nB, 0], XY[nA:nA + nB, 1], s=4, alpha=0.6, label="Hi4D")
    plt.legend()
    plt.title(title)
    plt.savefig(out_path)
    plt.close()

# Pose visualization
def plot_pose_tsne(
    feats_interx,
    feats_hi4d,
    out_path,
    title="Pose-only t-SNE (6-way)",
    mean_center: bool = False,
    zscore: bool = False,
    joint_indices: np.ndarray | None = None,
    dims_to_include: list[int] | None = [0, 1, 2],
):
    pose_a_interx = np.asarray(feats_interx["poseA"])
    pose_b_interx = np.asarray(feats_interx["poseB"])
    pose_a_hi4d = np.asarray(feats_hi4d["poseA"])
    pose_b_hi4d = np.asarray(feats_hi4d["poseB"])

    if joint_indices is not None:
        print(f"Selecting {len(joint_indices)} joints for pose-only t-SNE:")
        pose_a_interx = pose_a_interx[:, joint_indices, :]
        pose_b_interx = pose_b_interx[:, joint_indices, :]
        pose_a_hi4d = pose_a_hi4d[:, joint_indices, :]
        pose_b_hi4d = pose_b_hi4d[:, joint_indices, :]
        
    if dims_to_include is not None:
        print(f"Selecting dimensions {dims_to_include} for pose-only t-SNE:")
        pose_a_interx = pose_a_interx[:, :, dims_to_include]
        pose_b_interx = pose_b_interx[:, :, dims_to_include]
        pose_a_hi4d = pose_a_hi4d[:, :, dims_to_include]
        pose_b_hi4d = pose_b_hi4d[:, :, dims_to_include]
        

    if mean_center or zscore:
        pose_a_interx = _normalize_matrix(pose_a_interx, mean_center=mean_center, zscore=zscore)
        pose_b_interx = _normalize_matrix(pose_b_interx, mean_center=mean_center, zscore=zscore)
        pose_a_hi4d = _normalize_matrix(pose_a_hi4d, mean_center=mean_center, zscore=zscore)
        pose_b_hi4d = _normalize_matrix(pose_b_hi4d, mean_center=mean_center, zscore=zscore)

    pose_a_interx = pose_a_interx.reshape(len(pose_a_interx), -1)
    pose_b_interx = pose_b_interx.reshape(len(pose_b_interx), -1)
    pose_a_hi4d = pose_a_hi4d.reshape(len(pose_a_hi4d), -1)
    pose_b_hi4d = pose_b_hi4d.reshape(len(pose_b_hi4d), -1)

    X = np.vstack([
        pose_a_interx,
        pose_b_interx,
        pose_a_hi4d,
        pose_b_hi4d,
    ])
    labels = np.array(
        ["InterX A"] * len(pose_a_interx)
        + ["InterX B"] * len(pose_b_interx)
        + ["Hi4D A"] * len(pose_a_hi4d)
        + ["Hi4D B"] * len(pose_b_hi4d)
    )

    X = StandardScaler().fit_transform(X)
    perplexity = min(30, max(5, (len(X) - 1) // 3))
    print(f"Using pose-only t-SNE perplexity={perplexity} for {len(X)} samples")
    XY = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=13,
    ).fit_transform(X)

    palette = {
        "InterX A": "tab:blue",
        "InterX B": "tab:orange",
        "Hi4D A": "tab:green",
        "Hi4D B": "tab:red",
    }

    plt.figure(figsize=(7, 6))
    for label, color in palette.items():
        mask = labels == label
        plt.scatter(XY[mask, 0], XY[mask, 1], s=4, alpha=0.65, label=label, color=color)
    plt.legend(markerscale=2)
    plt.title(title)
    plt.savefig(out_path)
    plt.close()
def plot_pose_pca(
    feats_interx,
    feats_hi4d,
    out_path,
    title="Pose PCA (InterX vs InterX-processed vs Hi4D)",
    joint_indices: np.ndarray | None = None,
    dims_to_include: list[int] | None = [0, 1, 2],
):
    """PCA on flattened raw poses, color by dataset (3-way)."""
    pa_ix = np.asarray(feats_interx["poseA"])
    pb_ix = np.asarray(feats_interx["poseB"])
    pa_h4 = np.asarray(feats_hi4d["poseA"])
    pb_h4 = np.asarray(feats_hi4d["poseB"])

    if joint_indices is not None:
        pa_ix = pa_ix[:, joint_indices, :]
        pb_ix = pb_ix[:, joint_indices, :]
        pa_h4 = pa_h4[:, joint_indices, :]
        pb_h4 = pb_h4[:, joint_indices, :]
    if dims_to_include is not None:
        pa_ix = pa_ix[:, :, dims_to_include]
        pb_ix = pb_ix[:, :, dims_to_include]
        pa_h4 = pa_h4[:, :, dims_to_include]
        pb_h4 = pb_h4[:, :, dims_to_include]

    pa_ix = pa_ix.reshape(len(pa_ix), -1)
    pb_ix = pb_ix.reshape(len(pb_ix), -1)
    pa_h4 = pa_h4.reshape(len(pa_h4), -1)
    pb_h4 = pb_h4.reshape(len(pb_h4), -1)

    X_ix = np.vstack([pa_ix, pb_ix])
    X_h4 = np.vstack([pa_h4, pb_h4])
    X = np.vstack([X_ix, X_h4])
    y = np.array([0] * len(X_ix) + [1] * len(X_h4))

    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=13).fit_transform(Xs)

    plt.figure(figsize=(6, 6))
    plt.scatter(pca[y == 0, 0], pca[y == 0, 1], s=6, alpha=0.6, label="InterX")
    plt.scatter(pca[y == 1, 0], pca[y == 1, 1], s=6, alpha=0.6, label="Hi4D")
    plt.legend()
    plt.title(title)
    plt.savefig(out_path)
    plt.close()

# Statistics on pose differences
def pose_per_joint_mean_diff(feats_a, feats_b, label_a, label_b, out_dir):
    """Compute per-joint mean poses for each dataset and save CSV + barplot of differences."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # stack A and B per dataset
    ix = np.concatenate([feats_a["poseA"], feats_a["poseB"]], axis=0)
    h4 = np.concatenate([feats_b["poseA"], feats_b["poseB"]], axis=0)

    # ix, h4 shapes: [N, J, 3]
    if ix.ndim != 3:
        ix = np.asarray(ix).reshape(len(ix), -1)
        h4 = np.asarray(h4).reshape(len(h4), -1)
        # attempt to reshape back if possible
        J = int(ix.shape[1] // 3)
        ix = ix.reshape(len(ix), J, 3)
        h4 = h4.reshape(len(h4), J, 3)

    mean_ix = ix.mean(axis=0)  # [J,3]
    mean_h4 = h4.mean(axis=0)  # [J,3]

    diff = mean_ix - mean_h4
    diff_norm = np.linalg.norm(diff, axis=1)

    # Save csv: joint, ix_x, ix_y, ix_z, h4_x, h4_y, h4_z, diff_norm
    J = mean_ix.shape[0]
    rows = []
    for j in range(J):
        rows.append(
            [f"j{j:02d}", mean_ix[j, 0], mean_ix[j, 1], mean_ix[j, 2], mean_h4[j, 0], mean_h4[j, 1], mean_h4[j, 2], diff_norm[j]]
        )
    header = "joint,a_x,a_y,a_z,b_x,b_y,b_z,diff_norm"
    csv_name = f"pose_mean_diff_{label_a}_vs_{label_b}.csv"
    np.savetxt(out_dir / csv_name, rows, delimiter=",", header=header, comments="", fmt="%s")

    # bar plots per-axis (x, y, z)
    axis_labels = ["x", "y", "z"]
    abs_diff = np.abs(diff)
    for ax in range(3):
        plt.figure(figsize=(8, 3))
        plt.bar(range(J), abs_diff[:, ax], color="tab:blue", alpha=0.8)
        plt.xlabel("joint")
        plt.ylabel(f"mean difference ({axis_labels[ax]})")
        plt.title(f"Per-joint mean pose difference ({label_a} - {label_b}) axis={axis_labels[ax]}")
        plt.savefig(out_dir / f"pose_mean_diff_bar_{label_a}_vs_{label_b}_{axis_labels[ax]}.png", bbox_inches="tight")
        plt.close()
def pose_joint_stats(feats_a, feats_b, label_a, label_b, out_dir):
    """Per-joint mean/std and z-score of mean difference between datasets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ix = np.concatenate([feats_a["poseA"], feats_a["poseB"]], axis=0)
    h4 = np.concatenate([feats_b["poseA"], feats_b["poseB"]], axis=0)

    if ix.ndim != 3:
        ix = np.asarray(ix).reshape(len(ix), -1)
        h4 = np.asarray(h4).reshape(len(h4), -1)
        J = int(ix.shape[1] // 3)
        ix = ix.reshape(len(ix), J, 3)
        h4 = h4.reshape(len(h4), J, 3)

    mean_ix = ix.mean(axis=0)
    mean_h4 = h4.mean(axis=0)
    std_ix = ix.std(axis=0)
    std_h4 = h4.std(axis=0)

    mean_diff = mean_ix - mean_h4
    pooled_std = np.sqrt(0.5 * (std_ix**2 + std_h4**2)) + 1e-8
    zscore = mean_diff / pooled_std

    J = mean_ix.shape[0]
    rows = []
    for j in range(J):
        rows.append(
            [
                f"j{j:02d}",
                mean_ix[j, 0], mean_ix[j, 1], mean_ix[j, 2],
                mean_h4[j, 0], mean_h4[j, 1], mean_h4[j, 2],
                std_ix[j, 0], std_ix[j, 1], std_ix[j, 2],
                std_h4[j, 0], std_h4[j, 1], std_h4[j, 2],
                zscore[j, 0], zscore[j, 1], zscore[j, 2],
            ]
        )

    header = (
        "joint,"
        "ix_mean_x,ix_mean_y,ix_mean_z,"
        "h4_mean_x,h4_mean_y,h4_mean_z,"
        "ix_std_x,ix_std_y,ix_std_z,"
        "h4_std_x,h4_std_y,h4_std_z,"
        "zscore_x,zscore_y,zscore_z"
    )
    csv_name = f"pose_joint_stats_{label_a}_vs_{label_b}.csv"
    np.savetxt(out_dir / csv_name, rows, delimiter=",", header=header, comments="", fmt="%s")
def pose_ab_mean_diff(feats, out_path, label="InterX"):
    """Check whether A/B roles are biased within a dataset."""
    a = np.asarray(feats["poseA"])
    b = np.asarray(feats["poseB"])

    if a.ndim != 3:
        a = a.reshape(len(a), -1)
        b = b.reshape(len(b), -1)
        J = int(a.shape[1] // 3)
        a = a.reshape(len(a), J, 3)
        b = b.reshape(len(b), J, 3)

    mean_a = a.mean(axis=0)
    mean_b = b.mean(axis=0)
    diff = mean_a - mean_b
    diff_norm = np.linalg.norm(diff, axis=1)

    rows = []
    for j in range(mean_a.shape[0]):
        rows.append([f"j{j:02d}", mean_a[j, 0], mean_a[j, 1], mean_a[j, 2], mean_b[j, 0], mean_b[j, 1], mean_b[j, 2], diff_norm[j]])
    header = "joint,a_mean_x,a_mean_y,a_mean_z,b_mean_x,b_mean_y,b_mean_z,diff_norm"
    np.savetxt(out_path, rows, delimiter=",", header=header, comments="", fmt="%s")

# Translation/rotation statistics
def plot_translation_histograms(dA, dB, out_dir):
    axes = [0, 1, 2]
    labels = ["x", "y", "z"]
    for ax in axes:
        plt.figure()
        plt.hist(dA[:, ax], bins=80, alpha=0.6, density=False, label="InterX")
        plt.hist(dB[:, ax], bins=80, alpha=0.6, density=False, label="Hi4D")
        plt.legend()
        plt.title(f"d_rel axis={labels[ax]}")
        plt.savefig(Path(out_dir) / f"drel_hist_{labels[ax]}.png")
        plt.close()

    # 2D scatter on horizontal plane (x,z)
    plt.figure(figsize=(6, 6))
    plt.scatter(dA[:, 0], dA[:, 2], s=4, alpha=0.5, label="InterX")
    plt.scatter(dB[:, 0], dB[:, 2], s=4, alpha=0.5, label="Hi4D")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("z")
    plt.title("d_rel scatter (x,z)")
    plt.savefig(Path(out_dir) / "drel_scatter_xz.png")
    plt.close()
def plot_rotation_stats(RA, RB, out_dir):
    # Compute yaw from R_rel assuming y-up: yaw = atan2(R[0,2], R[2,2])
    yawA = np.arctan2(RA[:, 0, 2], RA[:, 2, 2])
    yawB = np.arctan2(RB[:, 0, 2], RB[:, 2, 2])

    plt.figure()
    plt.hist(yawA, bins=120, alpha=0.6, label="InterX")
    plt.hist(yawB, bins=120, alpha=0.6, label="InterX-processed")
    plt.legend()
    plt.title("Yaw (r_rel)")
    plt.savefig(Path(out_dir) / "rrel_yaw_hist.png")
    plt.close()

    # 6D components: flatten first two columns of each rotation matrix
    sixA = np.concatenate([RA[:, :, 0], RA[:, :, 1]], axis=1)
    sixB = np.concatenate([RB[:, :, 0], RB[:, :, 1]], axis=1)

    for i in range(6):
        plt.figure()
        plt.hist(sixA[:, i], bins=80, alpha=0.6, label="InterX")
        plt.hist(sixB[:, i], bins=80, alpha=0.6, label="InterX-processed")
        plt.legend()
        plt.title(f"r_rel 6D component {i}")
        plt.savefig(Path(out_dir) / f"rrel_6d_comp_{i}.png")
        plt.close()

# Per-dimension histograms for raw pose, root orient, translation
def _plot_per_dim_hist_grid(data_a, data_b, out_path, row_labels, col_labels, title, bins=80):
    data_a = np.asarray(data_a)
    data_b = np.asarray(data_b)
    if data_a.shape != data_b.shape:
        raise ValueError(f"Shape mismatch for histogram grid: {data_a.shape} vs {data_b.shape}")

    if data_a.ndim == 2 and data_a.shape[1] == 3:
        data_a = data_a[:, None, :]
        data_b = data_b[:, None, :]
        row_labels = [title]
        col_labels = col_labels or ["x", "y", "z"]
    elif data_a.ndim != 3 or data_a.shape[2] != 3:
        raise ValueError(f"Expected [N, 3] or [N, J, 3] data, got {data_a.shape}")

    n_rows, n_cols = data_a.shape[1], data_a.shape[2]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.0 * n_rows), squeeze=False)
    fig.suptitle(title)

    for row in range(n_rows):
        for col in range(n_cols):
            ax = axes[row][col]
            vals_a = data_a[:, row, col].reshape(-1)
            vals_b = data_b[:, row, col].reshape(-1)
            bins_edge = np.histogram_bin_edges(np.concatenate([vals_a, vals_b]), bins=bins)
            ax.hist(vals_a, bins=bins_edge, alpha=0.55, label="InterX")
            ax.hist(vals_b, bins=bins_edge, alpha=0.55, label="Hi4D")
            if row_labels is not None and row < len(row_labels):
                row_label = row_labels[row]
            else:
                row_label = f"dim {row}"
            if col_labels is not None and col < len(col_labels):
                col_label = col_labels[col]
            else:
                col_label = f"axis {col}"
            ax.set_title(f"{row_label} / {col_label}", fontsize=8)
            ax.tick_params(labelsize=7)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=180)
    plt.close()
def plot_raw_pose_histograms(feats_interx, feats_hi4d, out_dir):
    interx_pose = np.concatenate([feats_interx["poseA"], feats_interx["poseB"]], axis=0)
    hi4d_pose = np.concatenate([feats_hi4d["poseA"], feats_hi4d["poseB"]], axis=0)
    interx_go = np.concatenate([feats_interx["goA"], feats_interx["goB"]], axis=0)
    hi4d_go = np.concatenate([feats_hi4d["goA"], feats_hi4d["goB"]], axis=0)
    interx_tr = np.concatenate([feats_interx["trA"], feats_interx["trB"]], axis=0)
    hi4d_tr = np.concatenate([feats_hi4d["trA"], feats_hi4d["trB"]], axis=0)

    joint_labels = [f"j{j:02d}" for j in range(interx_pose.shape[1])]
    axis_labels = ["x", "y", "z"]

    _plot_per_dim_hist_grid(
        interx_pose,
        hi4d_pose,
        Path(out_dir) / "raw_pose_body_hist.png",
        row_labels=joint_labels,
        col_labels=axis_labels,
        title="pose_body per-dimension histograms",
    )
    _plot_per_dim_hist_grid(
        interx_go,
        hi4d_go,
        Path(out_dir) / "raw_root_orient_hist.png",
        row_labels=["root_orient"],
        col_labels=axis_labels,
        title="root_orient per-dimension histograms",
    )
    _plot_per_dim_hist_grid(
        interx_tr,
        hi4d_tr,
        Path(out_dir) / "raw_trans_hist.png",
        row_labels=["trans"],
        col_labels=axis_labels,
        title="translation per-dimension histograms",
    )


def plot_pose_histograms_per_joint(feats_interx, feats_hi4d, out_dir, bins=80):
    """Save per-joint per-dimension histograms under pose_histogram/j_{:02d}/{x,y,z}."""
    interx_pose = np.concatenate([feats_interx["poseA"], feats_interx["poseB"]], axis=0)
    hi4d_pose = np.concatenate([feats_hi4d["poseA"], feats_hi4d["poseB"]], axis=0)

    J = interx_pose.shape[1]
    assert hi4d_pose.shape[1] == J, "Joint count mismatch between datasets"

    base = Path(out_dir) / "pose_histogram"
    for j in range(J):
        joint_dir = base / f"j{j:02d}"
        joint_dir.mkdir(parents=True, exist_ok=True)
        for ax, ax_label in enumerate(["x", "y", "z"]):
            vals_ix = interx_pose[:, j, ax].reshape(-1)
            vals_h4 = hi4d_pose[:, j, ax].reshape(-1)
            # shared bins
            bins_edge = np.histogram_bin_edges(np.concatenate([vals_ix, vals_h4]), bins=bins)
            plt.figure(figsize=(4, 3))
            plt.hist(vals_ix, bins=bins_edge, alpha=0.6, label="InterX")
            plt.hist(vals_h4, bins=bins_edge, alpha=0.6, label="Hi4D")
            plt.legend()
            plt.title(f"joint j{j:02d} axis={ax_label}")
            plt.xlabel("axis-angle (rad)")
            plt.ylabel("count")
            out_path = joint_dir / f"{ax_label}.png"
            plt.savefig(out_path, bbox_inches="tight")
            plt.close()


def _plot_vector_hist_grid(data_a, data_b, out_path, dim_labels, title, bins=80, n_cols=6):
    data_a = np.asarray(data_a)
    data_b = np.asarray(data_b)
    if data_a.shape != data_b.shape:
        raise ValueError(f"Shape mismatch for vector histogram grid: {data_a.shape} vs {data_b.shape}")
    if data_a.ndim != 2:
        raise ValueError(f"Expected [N, D] data, got {data_a.shape}")

    n_dims = data_a.shape[1]
    n_cols = min(n_cols, n_dims)
    n_rows = int(np.ceil(n_dims / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.2 * n_rows), squeeze=False)
    fig.suptitle(title)

    for dim in range(n_rows * n_cols):
        row = dim // n_cols
        col = dim % n_cols
        ax = axes[row][col]
        if dim >= n_dims:
            ax.axis("off")
            continue

        vals_a = data_a[:, dim].reshape(-1)
        vals_b = data_b[:, dim].reshape(-1)
        bins_edge = np.histogram_bin_edges(np.concatenate([vals_a, vals_b]), bins=bins)
        ax.hist(vals_a, bins=bins_edge, alpha=0.55, label="InterX")
        ax.hist(vals_b, bins=bins_edge, alpha=0.55, label="Hi4D")
        label = dim_labels[dim] if dim_labels is not None and dim < len(dim_labels) else f"dim {dim}"
        ax.set_title(label, fontsize=8)
        ax.tick_params(labelsize=7)
        if dim == 0:
            ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=180)
    plt.close()
def plot_vposer_histograms(feats_interx, feats_hi4d, out_dir):
    latent_dim = feats_interx["zA"].shape[1]
    dim_labels = [f"z[{i:02d}]" for i in range(latent_dim)]

    _plot_vector_hist_grid(
        feats_interx["zA"],
        feats_hi4d["zA"],
        Path(out_dir) / "vposer_zA_hist.png",
        dim_labels=dim_labels,
        title="VPoser latent z_A per-dimension histograms",
    )
    _plot_vector_hist_grid(
        feats_interx["zB"],
        feats_hi4d["zB"],
        Path(out_dir) / "vposer_zB_hist.png",
        dim_labels=dim_labels,
        title="VPoser latent z_B per-dimension histograms",
    )


def _body_model_joint_feature_matrix(pose, go, tr, betas, bm, device="cpu", batch_size=128, num_joints=22, root_center=True):
    """Run poses through BodyModel and return flattened 3D joint locations."""
    pose = np.asarray(pose, dtype=np.float32)
    go = np.asarray(go, dtype=np.float32)
    tr = np.asarray(tr, dtype=np.float32)
    betas = np.asarray(betas, dtype=np.float32)

    if betas.ndim == 1:
        betas = betas.reshape(1, -1)

    bm = bm.to(device)
    joint_batches = []

    for i in range(0, len(pose), batch_size):
        pose_batch = torch.from_numpy(pose[i : i + batch_size]).float().to(device)
        go_batch = torch.from_numpy(go[i : i + batch_size]).float().to(device)
        tr_batch = torch.from_numpy(tr[i : i + batch_size]).float().to(device)
        betas_batch = torch.from_numpy(betas[i : i + batch_size]).float().to(device)

        pose_batch = pose_batch.reshape(pose_batch.shape[0], -1)

        with torch.no_grad():
            body = bm(pose_body=pose_batch, root_orient=go_batch, trans=tr_batch, betas=betas_batch)
            joints = body.Jtr[:, :num_joints, :]
            if root_center:
                joints = joints - joints[:, :1, :]
            joint_batches.append(joints.detach().cpu().numpy().reshape(joints.shape[0], -1))

    return np.concatenate(joint_batches, axis=0)


def plot_bodymodel_joint_tsne(feats_interx, feats_hi4d, bm, out_path, device="cpu", title="Body-model joint-location t-SNE", num_joints=22, root_center=True):
    """t-SNE over flattened 3D joint locations produced by BodyModel."""
    def _betas_or_default(feats, key, n_samples):
        betas = feats.get(key)
        if betas is None:
            return np.zeros((n_samples, 16), dtype=np.float32)
        betas = np.asarray(betas, dtype=np.float32)
        if betas.ndim == 1:
            betas = betas.reshape(1, -1)
        return betas

    x_ix_a = _body_model_joint_feature_matrix(
        feats_interx["poseA"],
        feats_interx["goA"],
        feats_interx["trA"],
        _betas_or_default(feats_interx, "betasA", len(feats_interx["poseA"])),
        bm,
        device=device,
        num_joints=num_joints,
        root_center=root_center,
    )
    x_ix_b = _body_model_joint_feature_matrix(
        feats_interx["poseB"],
        feats_interx["goB"],
        feats_interx["trB"],
        _betas_or_default(feats_interx, "betasB", len(feats_interx["poseB"])),
        bm,
        device=device,
        num_joints=num_joints,
        root_center=root_center,
    )
    x_h4_a = _body_model_joint_feature_matrix(
        feats_hi4d["poseA"],
        feats_hi4d["goA"],
        feats_hi4d["trA"],
        _betas_or_default(feats_hi4d, "betasA", len(feats_hi4d["poseA"])),
        bm,
        device=device,
        num_joints=num_joints,
        root_center=root_center,
    )
    x_h4_b = _body_model_joint_feature_matrix(
        feats_hi4d["poseB"],
        feats_hi4d["goB"],
        feats_hi4d["trB"],
        _betas_or_default(feats_hi4d, "betasB", len(feats_hi4d["poseB"])),
        bm,
        device=device,
        num_joints=num_joints,
        root_center=root_center,
    )

    X = np.vstack([x_ix_a, x_ix_b, x_h4_a, x_h4_b])
    labels = np.array(
        ["InterX A"] * len(x_ix_a)
        + ["InterX B"] * len(x_ix_b)
        + ["Hi4D A"] * len(x_h4_a)
        + ["Hi4D B"] * len(x_h4_b)
    )

    X = StandardScaler().fit_transform(X)
    perplexity = min(30, max(5, (len(X) - 1) // 3))
    print(f"Using body-model joint-location t-SNE perplexity={perplexity} for {len(X)} samples")
    XY = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=13,
    ).fit_transform(X)

    palette = {
        "InterX A": "tab:blue",
        "InterX B": "tab:orange",
        "Hi4D A": "tab:green",
        "Hi4D B": "tab:red",
    }

    plt.figure(figsize=(7, 6))
    for label, color in palette.items():
        mask = labels == label
        plt.scatter(XY[mask, 0], XY[mask, 1], s=4, alpha=0.65, label=label, color=color)
    plt.legend(markerscale=2)
    plt.title(title)
    plt.savefig(out_path)
    plt.close()


def save_stats(zA, zB, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # per-dim mean/std
    stats = {}
    for name, Z in [("InterX", zA), ("Hi4D", zB)]:
        stats[f"{name}_mean"] = Z.mean(axis=0)
        stats[f"{name}_std"] = Z.std(axis=0)

    # Save numpy arrays
    np.save(Path(out_dir) / "zA.npy", zA)
    np.save(Path(out_dir) / "zB.npy", zB)
    np.savez(Path(out_dir) / "latent_stats.npz", **stats)


def _combined_feature_matrix(feats):
    print(f"R_rel shape: {feats['R_rel'].shape}")
    r_rel_6d = np.concatenate([feats["R_rel"][:, :, 0], feats["R_rel"][:, :, 1]], axis=1)
    return np.concatenate([feats["zB"], feats["d_rel"], r_rel_6d], axis=1)
def _vposer_feature_matrix(feats):
    """VPoser-only representation using both people's latents."""
    return np.concatenate([feats["zA"], feats["zB"]], axis=1)


def _parse_exclude_joints_arg(raw: str) -> np.ndarray:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    joints = []
    for p in parts:
        if p.lower().startswith("j"):
            p = p[1:]
        if not p.isdigit():
            raise ValueError(f"Invalid joint id '{p}'. Use comma-separated indices or j## labels.")
        joints.append(int(p))
    return np.asarray(sorted(set(joints)), dtype=np.int64)
def _parse_pose_dims_arg(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    dims = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"Invalid pose dimension '{p}'. Use comma-separated indices (e.g., '0,1,2').")
        dims.append(int(p))
    return sorted(set(dims))
def _parse_glob_patterns(raw: str) -> tuple[str, ...]:
    patterns = tuple(p.strip() for p in raw.split(",") if p.strip())
    if not patterns:
        raise ValueError("At least one include pattern must be provided.")
    return patterns
def vposer_recon_error_stats(feats, vposer, device="cpu", batch_size: int = 256):
    pose = np.concatenate([feats["poseA"], feats["poseB"]], axis=0)
    pose_t = torch.from_numpy(pose).float().to(device)
    errs = []
    vposer = vposer.to(device)
    for i in range(0, pose_t.shape[0], batch_size):
        batch = pose_t[i : i + batch_size]
        with torch.no_grad():
            z = vposer.encode(batch).mean
            recon = vposer.decode(z)
            if isinstance(recon, dict):
                if "pose_body" in recon:
                    recon = recon["pose_body"]
                elif "body_pose" in recon:
                    recon = recon["body_pose"]
                else:
                    recon = next(iter(recon.values()))
            if recon.ndim == 2:
                batch_flat = batch.reshape(batch.shape[0], -1)
                err = torch.norm(recon - batch_flat, dim=1)
            else:
                err = torch.norm(recon - batch, dim=(1, 2))
        errs.append(err.detach().cpu().numpy())
    errs = np.concatenate(errs, axis=0)
    return {
        "mean": float(errs.mean()),
        "std": float(errs.std()),
        "p50": float(np.percentile(errs, 50)),
        "p90": float(np.percentile(errs, 90)),
        "p99": float(np.percentile(errs, 99)),
    }

def plot_combined_embeddings(feats_interx, feats_hi4d, out_dir):
    x_interx = _combined_feature_matrix(feats_interx)
    x_hi4d = _combined_feature_matrix(feats_hi4d)

    X = np.vstack([x_interx, x_hi4d])
    y = np.array([0] * len(x_interx) + [1] * len(x_hi4d))

    X = StandardScaler().fit_transform(X)

    pca_xy = PCA(n_components=2, random_state=13).fit_transform(X)
    plt.figure(figsize=(6, 6))
    plt.scatter(pca_xy[y == 0, 0], pca_xy[y == 0, 1], s=4, alpha=0.6, label="InterX")
    plt.scatter(pca_xy[y == 1, 0], pca_xy[y == 1, 1], s=4, alpha=0.6, label="Hi4D")
    plt.legend()
    plt.title("Combined z_B + d_rel + r_rel (PCA)")
    plt.savefig(Path(out_dir) / "combined_pca.png")
    plt.close()

    perplexity = min(30, max(5, (len(X) - 1) // 3))
    print(f"Using t-SNE perplexity={perplexity} for {len(X)} samples")
    tsne_xy = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=13,
    ).fit_transform(X)
    plt.figure(figsize=(6, 6))
    plt.scatter(tsne_xy[y == 0, 0], tsne_xy[y == 0, 1], s=4, alpha=0.6, label="InterX")
    plt.scatter(tsne_xy[y == 1, 0], tsne_xy[y == 1, 1], s=4, alpha=0.6, label="Hi4D")
    plt.legend()
    plt.title("Combined z_B + d_rel + r_rel (t-SNE)")
    plt.savefig(Path(out_dir) / "combined_tsne.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interx-root", required=True)
    parser.add_argument("--hi4d-root", required=True)
    parser.add_argument("--vposer-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--out-dir", type=str, default="outputs/compare_interx_hi4d")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smplx-model", type=str, default="")
    parser.add_argument("--render-mean-pose", action="store_true")
    parser.add_argument("--mean-pose-out", type=str, default="outputs/compare_interx_hi4d/mean_pose")
    parser.add_argument("--processed-fps-downsample", type=int, default=1)
    parser.add_argument("--mean-center-tsne", action="store_true")
    parser.add_argument("--zscore-tsne", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument(
        "--compare-hi4d-old-new",
        action="store_true",
        help="Compare Hi4D old (smplx_npz) vs new (smplx_npz_new) instead of InterX vs Hi4D.",
    )
    parser.add_argument(
        "--hi4d-new-root",
        type=str,
        default="",
        help="Optional root for new Hi4D export. If empty, --hi4d-root is used for both old and new patterns.",
    )
    parser.add_argument(
        "--hi4d-old-patterns",
        type=str,
        default="*/*/smplx_npz/*.npz,*/smplx_npz/*.npz",
        help="Comma-separated glob patterns for old Hi4D files.",
    )
    parser.add_argument(
        "--hi4d-new-patterns",
        type=str,
        default="*/*/smplx_npz_new/*.npz,*/smplx_npz_new/*.npz",
        help="Comma-separated glob patterns for new Hi4D files.",
    )
    parser.add_argument(
        "--exclude-joints",
        type=str,
        default="",
        help="Comma-separated joint indices to exclude (e.g., 'j06,j07,0,10'). Overrides --exclude-top-diff-joints.",
    )
    parser.add_argument(
        "--pose-dims-to-include",
        type=str,
        default="0,1,2",
        help="Comma-separated pose dimension indices to include in pose-only t-SNE (default: '0,1,2' for x,y,z). If not specified, all dimensions are included.",
    )
    args = parser.parse_args()
    
    # ------------------------------------------

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    label_a = "interx"
    label_b = "hi4d"

    vp = load_vposer(args.vposer_dir, device)

    if args.compare_hi4d_old_new:
        print("Loading Hi4D-old and Hi4D-new datasets...")
        old_patterns = _parse_glob_patterns(args.hi4d_old_patterns)
        new_patterns = _parse_glob_patterns(args.hi4d_new_patterns)
        new_root = args.hi4d_new_root if args.hi4d_new_root else args.hi4d_root

        interx_ds = Hi4DMultiSequence(args.hi4d_root, include_patterns=old_patterns, verbose=False)
        hi4d_ds = Hi4DMultiSequence(new_root, include_patterns=new_patterns, verbose=False)
        label_a = "hi4d_old"
        label_b = "hi4d_new"

        print(f"[CompareMode] A={label_a} root={args.hi4d_root} patterns={old_patterns}")
        print(f"[CompareMode] B={label_b} root={new_root} patterns={new_patterns}")
        print("[CompareMode] Note: plot legends still show InterX/Hi4D labels.")
    else:
        print("Loading Inter-X splits (this may take a moment)...")
        try:
            _, test_ds = build_interx_splits(args.interx_root, return_full_ds=False, fps_downsample=4, split="test")
            interx_ds = test_ds
        except Exception as e:
            print(f"Falling back to building only train split due to: {e}")
            _, interx_ds = build_interx_splits(args.interx_root, split="train", return_full_ds=False)

        print("Loading Hi4D dataset...")
        hi4d_ds = Hi4DMultiSequence(args.hi4d_root, verbose=False)

    bm = None
    if args.smplx_model:
        bm = BodyModel(bm_fname=args.smplx_model, num_betas=16, num_expressions=None).to(device)
        print(f"Loaded body model with {bm.num_betas} shape betas and {bm.num_expressions} expression coefficients")
    else:
        print("No SMPL-X model provided, skipping body-model-based analyses")

    print_pose_sanity_check(interx_ds, hi4d_ds)

    n = args.max_samples
    print(f"Sampling up to {n} frames from each dataset (seed={args.seed})")

    interx_idx = sample_dataset_indices(interx_ds, n, seed=args.seed)
    hi4d_idx = sample_dataset_indices(hi4d_ds, n, seed=args.seed + 2)

    print(f"[LoadedIndices] InterX ({len(interx_idx)}): {interx_idx}")
    print(f"[LoadedIndices] Hi4D ({len(hi4d_idx)}): {hi4d_idx}")

    feats_interx = extract_features_from_indices(interx_ds, interx_idx, vp, device=device)
    feats_hi4d = extract_features_from_indices(hi4d_ds, hi4d_idx, vp, device=device)

    joint_indices = None
    if args.exclude_joints:
        drop = _parse_exclude_joints_arg(args.exclude_joints)
        total_joints = np.asarray(feats_interx["poseA"]).shape[1]
        keep = np.array([i for i in range(total_joints) if i not in set(drop)], dtype=np.int64)
        dropped = ", ".join([f"j{j:02d}" for j in drop])
        print(f"[JointSelection] Excluding joints: {dropped}")
        joint_indices = keep
        np.savetxt(
            out_dir / "pose_mean_diff_joint_selection.csv",
            [[f"j{j:02d}", "manual", "drop" if j in set(drop) else "keep"] for j in range(total_joints)],
            delimiter=",",
            header="joint,mean_diff_norm,flag",
            comments="",
            fmt="%s",
        )

    # Raw input-space sanity plots: pose_body, root_orient, and translation dimensions.
    plot_raw_pose_histograms(feats_interx, feats_hi4d, out_dir)
    # Per-joint per-dimension histograms saved under pose_histogram/j_{:02d}/[x|y|z].
    plot_pose_histograms_per_joint(feats_interx, feats_hi4d, out_dir)

    # VPoser latent-space per-dimension plots.
    plot_vposer_histograms(feats_interx, feats_hi4d, out_dir)

    # VPoser-only plots using both z_A and z_B
    vposer_interx = _vposer_feature_matrix(feats_interx)
    vposer_hi4d = _vposer_feature_matrix(feats_hi4d)
    
    plot_latent_pca(
        vposer_interx,
        vposer_hi4d,
        out_dir / "vposer_pca_zAzB.png",
        title="VPoser z_A+z_B",
    )
    plot_latent_tsne(
        vposer_interx,
        vposer_hi4d,
        out_dir / "vposer_tsne_zAzB.png",
        title="VPoser z_A+z_B t-SNE",
    )

    # Pose-only t-SNE with four classes: InterX A/B and Hi4D A/B.
    plot_pose_tsne(
        feats_interx,
        feats_hi4d,
        out_dir / "pose_only_tsne_6way.png",
        mean_center=args.mean_center_tsne or args.zscore_tsne,
        zscore=args.zscore_tsne,
        joint_indices=joint_indices,
        dims_to_include=_parse_pose_dims_arg(args.pose_dims_to_include) if args.pose_dims_to_include else None,
    )

    # Additional pose diagnostics (PCA two-way and per-joint mean differences)
    plot_pose_pca(
        feats_interx,
        feats_hi4d,
        out_dir / "pose_pca_dataset.png",
        joint_indices=joint_indices,
        dims_to_include=_parse_pose_dims_arg(args.pose_dims_to_include) if args.pose_dims_to_include else None,
    )

    pose_per_joint_mean_diff(feats_interx, feats_hi4d, label_a, label_b, out_dir)
    pose_joint_stats(feats_interx, feats_hi4d, label_a, label_b, out_dir)
    pose_ab_mean_diff(feats_interx, out_dir / f"pose_ab_diff_{label_a}.csv", label=label_a)
    pose_ab_mean_diff(feats_hi4d, out_dir / f"pose_ab_diff_{label_b}.csv", label=label_b)

    # Combined embedding plots
    plot_combined_embeddings(feats_interx, feats_hi4d, out_dir)

    if bm is not None:
        plot_bodymodel_joint_tsne(
            feats_interx,
            feats_hi4d,
            bm,
            out_dir / "bodymodel_joint_tsne_4way.png",
            device=device,
            title="Body-model joint-location t-SNE (root-centered Jtr)",
            num_joints=22,
            root_center=True,
        )

    # Translation plots
    plot_translation_histograms(
        feats_interx["d_rel"],
        feats_hi4d["d_rel"],
        out_dir,
    )

    # Rotation plots
    plot_rotation_stats(
        feats_interx["R_rel"],
        feats_hi4d["R_rel"],
        out_dir,
    )

    # Vposer reconstruction error stats
    if args.diagnostics:
        # VPoser reconstruction errors (distributional sanity)
        recon_ix = vposer_recon_error_stats(feats_interx, vp, device=device)
        recon_h4 = vposer_recon_error_stats(feats_hi4d, vp, device=device)
        stats_path = out_dir / "vposer_recon_stats.csv"
        rows = [
            ["InterX", *recon_ix.values()],
            ["Hi4D", *recon_h4.values()],
        ]
        header = "dataset,mean,std,p50,p90,p99"
        np.savetxt(stats_path, rows, delimiter=",", header=header, comments="", fmt="%s")


    if args.render_mean_pose:
        if not args.smplx_model:
            raise ValueError("--smplx-model is required when --render-mean-pose is set")
        if bm is None:
            bm = BodyModel(bm_fname=args.smplx_model, num_betas=16, num_expressions=None).to(device)
        mean_out = Path(args.mean_pose_out)
        mean_out.mkdir(parents=True, exist_ok=True)

        def _mean_pose(feats):
            pose = np.concatenate([feats["poseA"], feats["poseB"]], axis=0)
            pose_t = torch.from_numpy(pose.mean(axis=0, keepdims=True)).float()
            return wrap_axis_angle(pose_t)

        def _mean_vec(feats, key):
            v = np.concatenate([feats[key]], axis=0)
            v_t = torch.from_numpy(v.mean(axis=0, keepdims=True)).float()
            if key.startswith("go"):
                return wrap_axis_angle(v_t)
            return v_t

        pose_ix = _mean_pose(feats_interx)
        pose_h4 = _mean_pose(feats_hi4d)

        go_ix = _mean_vec(feats_interx, "goA")
        tr_ix = _mean_vec(feats_interx, "trA")
        go_h4 = _mean_vec(feats_hi4d, "goA")
        tr_h4 = _mean_vec(feats_hi4d, "trA")
        betas = torch.zeros((1, 16), dtype=torch.float32)

        export_single_pair_obj(
            bm=bm,
            poseA=pose_ix,
            poseB=pose_ix,
            goA=go_ix,
            goB=go_ix,
            trA=tr_ix,
            trB=tr_ix,
            betasA=betas,
            betasB=betas,
            out_dir=mean_out,
            tag="interx_mean_pose",
        )
        export_single_pair_obj(
            bm=bm,
            poseA=pose_h4,
            poseB=pose_h4,
            goA=go_h4,
            goB=go_h4,
            trA=tr_h4,
            trB=tr_h4,
            betasA=betas,
            betasB=betas,
            out_dir=mean_out,
            tag="hi4d_mean_pose",
        )

    print(f"Done. Plots and stats saved to {out_dir}")


if __name__ == "__main__":
    main()
