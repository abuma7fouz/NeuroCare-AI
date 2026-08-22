"""
MRI and segmentation visualization utilities.

Provides:
- Axial slice extraction
- Segmentation overlay generation
- Volume progression charts
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.colors import ListedColormap

from src.segmentation.labels import LABEL_MAP, ROI_COLORS

logger = logging.getLogger(__name__)


def get_axial_slice(volume: np.ndarray, slice_idx: Optional[int] = None) -> np.ndarray:
    """
    Extract an axial slice from a 3D volume.

    Args:
        volume: 3D numpy array.
        slice_idx: Slice index along axis 2. None = middle slice.

    Returns:
        2D numpy array (rotated for standard radiological view).
    """
    while volume.ndim > 3 and volume.shape[-1] == 1:
        volume = volume.squeeze(-1)

    if slice_idx is None:
        slice_idx = volume.shape[2] // 2

    slice_idx = max(0, min(slice_idx, volume.shape[2] - 1))

    # Standard radiological view: flip and rotate
    slice_2d = volume[:, :, slice_idx].T
    return np.flipud(slice_2d)


def create_overlay(
    mri_slice: np.ndarray,
    seg_slice: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Create an overlay of segmentation on MRI.

    Args:
        mri_slice: 2D MRI image (float).
        seg_slice: 2D segmentation mask (int labels).
        alpha: Overlay opacity (0=transparent, 1=opaque).

    Returns:
        RGB overlay image as uint8 array (H, W, 3).
    """
    # Normalize MRI to 0-1
    mri_norm = mri_slice.astype(np.float32)
    if mri_norm.max() > mri_norm.min():
        mri_norm = (mri_norm - mri_norm.min()) / (mri_norm.max() - mri_norm.min())

    # Create RGB base from grayscale MRI
    base_rgb = np.stack([mri_norm] * 3, axis=-1)

    # Create color overlay from segmentation
    seg_rgb = np.zeros((*seg_slice.shape, 3), dtype=np.float32)
    mask = seg_slice > 0  # Non-background

    for label_id, color in ROI_COLORS.items():
        label_mask = seg_slice == label_id
        if label_mask.any():
            seg_rgb[label_mask] = [c / 255.0 for c in color]

    # Default color for non-highlighted labeled regions
    default_mask = mask & (seg_rgb.sum(axis=-1) == 0)
    if default_mask.any():
        # Use a semi-random but consistent color based on label ID
        for label_id in np.unique(seg_slice[default_mask]):
            lm = seg_slice == label_id
            np.random.seed(int(label_id) * 7)
            color = np.random.rand(3) * 0.7 + 0.3
            seg_rgb[lm] = color

    # Blend
    overlay = base_rgb.copy()
    overlay[mask] = (1 - alpha) * base_rgb[mask] + alpha * seg_rgb[mask]

    return (overlay * 255).clip(0, 255).astype(np.uint8)


def render_mri_figure(
    mri_data: np.ndarray,
    slice_idx: Optional[int] = None,
    title: str = "MRI",
    figsize: Tuple[int, int] = (6, 6),
) -> plt.Figure:
    """Render an MRI slice as a matplotlib figure."""
    slice_2d = get_axial_slice(mri_data, slice_idx)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(slice_2d, cmap="gray", aspect="auto")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def render_overlay_figure(
    mri_data: np.ndarray,
    seg_data: np.ndarray,
    slice_idx: Optional[int] = None,
    alpha: float = 0.4,
    title: str = "Segmentation Overlay",
    figsize: Tuple[int, int] = (6, 6),
) -> plt.Figure:
    """Render overlay of segmentation on MRI."""
    mri_slice = get_axial_slice(mri_data, slice_idx)
    seg_slice = get_axial_slice(seg_data, slice_idx)
    overlay = create_overlay(mri_slice, seg_slice, alpha)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(overlay, aspect="auto")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def create_volume_chart(
    visit_ids: List[str],
    volumes: List[float],
    title: str = "Volume Over Time",
    ylabel: str = "Volume (mL)",
    color: str = "#2196F3",
) -> plt.Figure:
    """
    Create a volume progression chart.

    Args:
        visit_ids: List of visit identifiers for x-axis.
        volumes: List of volume values (mL).
        title: Chart title.
        ylabel: Y-axis label.
        color: Line/marker color.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))

    x = range(len(visit_ids))
    ax.plot(x, volumes, "o-", color=color, linewidth=2, markersize=8,
            markerfacecolor="white", markeredgewidth=2, markeredgecolor=color)

    # Add value labels
    for i, (xi, v) in enumerate(zip(x, volumes)):
        ax.annotate(
            f"{v:.2f}",
            (xi, v),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(visit_ids, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def create_multi_volume_chart(
    visit_ids: List[str],
    data: Dict[str, List[float]],
    title: str = "Volume Progression",
    ylabel: str = "Volume (mL)",
) -> plt.Figure:
    """
    Create a multi-region volume chart.

    Args:
        visit_ids: Visit identifiers.
        data: Dict mapping region_name → list of volumes.
        title: Chart title.
        ylabel: Y-axis label.

    Returns:
        matplotlib Figure.
    """
    colors = ["#E91E63", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    x = range(len(visit_ids))
    for i, (name, volumes) in enumerate(data.items()):
        color = colors[i % len(colors)]
        ax.plot(x, volumes, "o-", color=color, linewidth=2, markersize=7,
                label=name, markerfacecolor="white", markeredgewidth=2,
                markeredgecolor=color)

    ax.set_xticks(list(x))
    ax.set_xticklabels(visit_ids, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def save_visualization(
    mri_data: np.ndarray,
    seg_data: Optional[np.ndarray] = None,
    output_path: str | Path = "visualization.png",
    num_slices: int = 5,
) -> str:
    """
    Save a multi-slice visualization image.

    Args:
        mri_data: 3D MRI volume.
        seg_data: Optional 3D segmentation volume.
        output_path: Output path.
        num_slices: Number of axial slices to show.

    Returns:
        Path to saved image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_slices = min(num_slices, mri_data.shape[2])
    indices = np.linspace(
        mri_data.shape[2] * 0.2, mri_data.shape[2] * 0.8, n_slices
    ).astype(int)

    n_rows = 2 if seg_data is not None else 1
    fig, axes = plt.subplots(n_rows, n_slices, figsize=(3 * n_slices, 3 * n_rows))

    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for i, idx in enumerate(indices):
        # MRI
        mri_slice = get_axial_slice(mri_data, idx)
        axes[0, i].imshow(mri_slice, cmap="gray", aspect="auto")
        axes[0, i].set_title(f"Slice {idx}", fontsize=8)
        axes[0, i].axis("off")

        # Overlay
        if seg_data is not None:
            seg_slice = get_axial_slice(seg_data, idx)
            overlay = create_overlay(mri_slice, seg_slice, alpha=0.4)
            axes[1, i].imshow(overlay, aspect="auto")
            axes[1, i].set_title(f"Overlay {idx}", fontsize=8)
            axes[1, i].axis("off")

    fig.suptitle("Brain MRI Segmentation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Visualization saved: {output_path}")
    return str(output_path)
