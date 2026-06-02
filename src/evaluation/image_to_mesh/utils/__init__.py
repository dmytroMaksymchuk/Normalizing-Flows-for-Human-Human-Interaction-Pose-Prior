"""Utilities package for image_to_mesh evaluation.

This package exposes a small set of lightweight helpers used across the
pipeline. During refactor some utilities were moved out to `lib.*` modules
— the remaining core helpers are provided here for backward compatibility.
"""

import matplotlib
import numpy as np
import torch

matplotlib.use("TkAgg")
from matplotlib import pyplot as plt

from evaluation.image_to_mesh.lib.io import load_npz_as_dict, save_metrics_csv


def to_np(x):
	"""Convert tensor-like input to a numpy array.

	Accepts numpy arrays, torch tensors (with .detach()/.cpu()), and other
	objects that support the buffer protocol.
	"""
	if isinstance(x, np.ndarray):
		return x
	if hasattr(x, "detach"):
		x = x.detach()
	if hasattr(x, "cpu"):
		x = x.cpu()
	return np.asarray(x)


def plot_3d_compare(A, B, title, labels=("BEV", "SMPLX")):
	"""Plot and compare two sets of 3D points."""
	fig = plt.figure(figsize=(8, 8))
	ax = fig.add_subplot(111, projection="3d")

	ax.scatter(A[:, 0], A[:, 1], A[:, 2], c="red", s=35, label=labels[0])
	ax.scatter(B[:, 0], B[:, 1], B[:, 2], c="blue", s=35, label=labels[1])

	for j in range(min(len(A), len(B))):
		ax.plot(
			[A[j, 0], B[j, 0]],
			[A[j, 1], B[j, 1]],
			[A[j, 2], B[j, 2]],
			c="gray", alpha=0.5, linewidth=1
		)
		ax.text(A[j, 0], A[j, 1], A[j, 2], str(j), color="darkred", fontsize=8)
		ax.text(B[j, 0], B[j, 1], B[j, 2], str(j), color="darkblue", fontsize=8)

	ax.set_title(title)
	ax.set_xlabel("X")
	ax.set_ylabel("Y")
	ax.set_zlabel("Z")
	ax.legend()

	all_pts = np.vstack([A, B])
	center = all_pts.mean(axis=0)
	scale = np.max(np.ptp(all_pts, axis=0)) / 2.0
	scale = max(scale, 1e-6)

	ax.set_xlim(center[0] - scale, center[0] + scale)
	ax.set_ylim(center[1] - scale, center[1] + scale)
	ax.set_zlim(center[2] - scale, center[2] + scale)

	plt.tight_layout()
	return fig


__all__ = ["to_np", "plot_3d_compare"]
