"""
Visualization utilities for axial slice rendering with multi-color mask overlays.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Distinct colors for overlays (RGBA format)
OVERLAY_COLORS = {
    "ground_truth": (0.0, 1.0, 0.0, 0.45),  # Lime Green
    "prediction": (1.0, 0.2, 0.2, 0.45),    # Coral Red
    "model": (0.2, 0.6, 1.0, 0.45),         # Dodger Blue
    "ensemble": (1.0, 0.0, 1.0, 0.45),      # Magenta
    "pair": (1.0, 0.8, 0.0, 0.45),          # Gold
    "triplet": (0.0, 0.9, 0.9, 0.45),       # Cyan
}


def normalize_slice_for_display(slice_2d: np.ndarray) -> np.ndarray:
    """Normalize a 2D float/int image slice to 0.0-1.0 for matplotlib/Streamlit display."""
    if slice_2d is None:
        return None
    s = slice_2d.astype(np.float32)
    s_min = np.nanmin(s)
    s_max = np.nanmax(s)
    if s_max > s_min:
        return (s - s_min) / (s_max - s_min)
    return np.zeros_like(s)


def render_slice_with_overlays(
    base_slice: np.ndarray,
    overlays: dict = None,
    title: str = "",
    figsize=(6, 6),
) -> plt.Figure:
    """
    Render a single 2D background slice with multiple semi-transparent colored overlays.
    
    Args:
        base_slice: 2D numpy array (e.g. TRACE or ADC slice)
        overlays: dict of {name: 2D binary mask}
        title: string title
        figsize: matplotlib figsize
    """
    norm_base = normalize_slice_for_display(base_slice)
    
    fig, ax = plt.subplots(figsize=figsize, facecolor='black')
    # Transpose for anatomical display (axial orientation)
    ax.imshow(norm_base.T, cmap='gray', origin='lower', aspect='equal')
    
    if overlays:
        for name, mask in overlays.items():
            if mask is not None and np.any(mask > 0):
                color = OVERLAY_COLORS.get(name.lower(), (1.0, 0.2, 0.2, 0.45))
                rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
                rgba[mask > 0] = color
                ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')
                
    ax.set_title(title, color='white', fontsize=11, pad=8)
    ax.axis('off')
    plt.tight_layout()
    return fig


def save_case_overview_figure(
    dwi_volume: np.ndarray,
    adc_volume: np.ndarray,
    gt_volume: np.ndarray,
    pred_volume: np.ndarray,
    output_path: str,
    num_slices: int = 6,
):
    """
    Generate and save a multi-slice grid comparing DWI, ADC, Ground Truth, and Prediction.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    n_z = dwi_volume.shape[2]
    
    # Select slices where lesion is present in GT or Prediction if possible
    lesion_slices = []
    if gt_volume is not None:
        lesion_slices = [z for z in range(n_z) if np.sum(gt_volume[:, :, z]) > 0]
    
    if len(lesion_slices) >= num_slices:
        step = len(lesion_slices) // num_slices
        selected_slices = [lesion_slices[i * step] for i in range(num_slices)]
    else:
        selected_slices = np.linspace(2, n_z - 3, num_slices, dtype=int)

    fig, axes = plt.subplots(num_slices, 3, figsize=(12, 3.5 * num_slices), facecolor='black')
    if num_slices == 1:
        axes = axes[np.newaxis, :]

    for i, z in enumerate(selected_slices):
        # Col 0: ADC
        adc_s = normalize_slice_for_display(adc_volume[:, :, z])
        axes[i, 0].imshow(adc_s.T, cmap='gray', origin='lower', aspect='equal')
        axes[i, 0].set_title(f"ADC (Slice {z})", color='white', fontsize=9)
        axes[i, 0].axis('off')

        # Col 1: TRACE / DWI with GT (Green)
        dwi_s = normalize_slice_for_display(dwi_volume[:, :, z])
        axes[i, 1].imshow(dwi_s.T, cmap='gray', origin='lower', aspect='equal')
        if gt_volume is not None and np.any(gt_volume[:, :, z] > 0):
            rgba_gt = np.zeros((*gt_volume.shape[:2], 4), dtype=np.float32)
            rgba_gt[gt_volume[:, :, z] > 0] = OVERLAY_COLORS["ground_truth"]
            axes[i, 1].imshow(rgba_gt.transpose(1, 0, 2), origin='lower', aspect='equal')
        axes[i, 1].set_title(f"DWI + GT [Green] (Slice {z})", color='white', fontsize=9)
        axes[i, 1].axis('off')

        # Col 2: TRACE / DWI with Prediction (Red)
        axes[i, 2].imshow(dwi_s.T, cmap='gray', origin='lower', aspect='equal')
        if pred_volume is not None and np.any(pred_volume[:, :, z] > 0):
            rgba_pred = np.zeros((*pred_volume.shape[:2], 4), dtype=np.float32)
            rgba_pred[pred_volume[:, :, z] > 0] = OVERLAY_COLORS["prediction"]
            axes[i, 2].imshow(rgba_pred.transpose(1, 0, 2), origin='lower', aspect='equal')
        axes[i, 2].set_title(f"DWI + Pred [Red] (Slice {z})", color='white', fontsize=9)
        axes[i, 2].axis('off')

    plt.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='black')
    plt.close(fig)
    return output_path
