"""
Visualization utilities for stroke MRI slices with overlay support.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os


# Color map for overlays
OVERLAY_COLORS = {
    "ground_truth": (0.0, 1.0, 0.0, 0.5),   # green, semi-transparent
    "seals": (1.0, 0.0, 0.0, 0.5),           # red
    "nvauto": (0.0, 0.5, 1.0, 0.5),          # blue
    "factorizer": (1.0, 1.0, 0.0, 0.5),      # yellow
    "ensemble": (1.0, 0.0, 1.0, 0.5),        # magenta
}


def create_slice_figure(
    slice_data: dict,
    slice_idx: int,
    overlays: dict = None,
    figsize=(16, 5),
):
    """
    Create a matplotlib figure showing axial slices of MRI modalities with optional overlays.

    Args:
        slice_data: dict with keys like 'flair', 'adc', 'dwi' mapping to 2D arrays
        slice_idx: axial slice index (for title)
        overlays: dict mapping overlay names to 2D binary arrays
        figsize: figure size

    Returns:
        matplotlib figure
    """
    modalities = list(slice_data.keys())
    n_cols = len(modalities)

    fig, axes = plt.subplots(1, n_cols, figsize=figsize)
    if n_cols == 1:
        axes = [axes]

    for ax, mod_name in zip(axes, modalities):
        img_slice = slice_data[mod_name]
        ax.imshow(img_slice.T, cmap='gray', origin='lower', aspect='equal')
        ax.set_title(f"{mod_name.upper()} — Slice {slice_idx}", fontsize=10)
        ax.axis('off')

        # Add overlays
        if overlays:
            for ov_name, ov_slice in overlays.items():
                if ov_slice is not None and np.any(ov_slice > 0):
                    color = OVERLAY_COLORS.get(ov_name, (1.0, 0.0, 0.0, 0.5))
                    # Create RGBA overlay
                    rgba = np.zeros((*ov_slice.shape, 4))
                    mask = ov_slice > 0
                    rgba[mask] = color
                    ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')

    plt.tight_layout()
    return fig


def save_slice_visualization(
    case_dir: str,
    flair_data: np.ndarray,
    adc_data: np.ndarray,
    dwi_data: np.ndarray,
    predictions: dict = None,
    ground_truth: np.ndarray = None,
    num_slices: int = 8,
):
    """
    Save visualization PNGs for a case.

    Args:
        case_dir: directory to save visualizations
        flair_data: 3D FLAIR array (may be in different space)
        adc_data: 3D ADC array
        dwi_data: 3D DWI/TRACE array
        predictions: dict mapping model names to 3D binary masks
        ground_truth: 3D binary ground truth mask
        num_slices: number of representative slices to save
    """
    viz_dir = os.path.join(case_dir, "visualization")
    os.makedirs(viz_dir, exist_ok=True)

    # Use DWI/ADC space as reference (they should match)
    n_slices = dwi_data.shape[2]
    # Pick evenly spaced slices, avoiding empty edges
    slice_indices = np.linspace(2, n_slices - 3, num_slices, dtype=int)

    for idx in slice_indices:
        slice_data = {}
        if adc_data is not None and idx < adc_data.shape[2]:
            slice_data["adc"] = adc_data[:, :, idx]
        if dwi_data is not None and idx < dwi_data.shape[2]:
            slice_data["dwi"] = dwi_data[:, :, idx]

        if not slice_data:
            continue

        overlays = {}
        if ground_truth is not None and idx < ground_truth.shape[2]:
            overlays["ground_truth"] = ground_truth[:, :, idx]
        if predictions:
            for name, pred in predictions.items():
                if pred is not None and idx < pred.shape[2]:
                    overlays[name] = pred[:, :, idx]

        fig = create_slice_figure(slice_data, idx, overlays)
        fig.savefig(os.path.join(viz_dir, f"slice_{idx:03d}.png"), dpi=120, bbox_inches='tight')
        plt.close(fig)

    print(f"  Saved {len(slice_indices)} visualization slices to {viz_dir}")


def get_slice_for_streamlit(volume: np.ndarray, slice_idx: int, axis: int = 2) -> np.ndarray:
    """
    Extract a 2D slice from a 3D volume for Streamlit display.
    Normalizes to 0-255 uint8 for display.
    """
    if volume is None:
        return None

    if volume.ndim == 4 and volume.shape[-1] == 1:
        volume = volume[:, :, :, 0]

    if axis == 2:
        s = volume[:, :, min(slice_idx, volume.shape[2] - 1)]
    elif axis == 1:
        s = volume[:, min(slice_idx, volume.shape[1] - 1), :]
    else:
        s = volume[min(slice_idx, volume.shape[0] - 1), :, :]

    # Normalize for display
    smin, smax = np.nanmin(s), np.nanmax(s)
    if smax > smin:
        s = ((s - smin) / (smax - smin) * 255).astype(np.uint8)
    else:
        s = np.zeros_like(s, dtype=np.uint8)

    return s
