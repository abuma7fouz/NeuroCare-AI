"""
SEALS model inference.

Architecture: nnU-Net v1 Generic_UNet (3d_fullres)
  - nnUNetTrainerV2_DDP__nnUNetPlansv2.1
  - 2 input channels (DWI + ADC)
  - 1 output class (lesion)
  - Patch size [128, 128, 128]
  - 5 folds (fold_0 through fold_4)
  - model_best.model checkpoints
  - Deep supervision (disabled at inference)

Reproduces the nnU-Net v1 inference pipeline:
1. Load plans.pkl for architecture config
2. Build Generic_UNet from plans
3. Load model_best.model state dict for each fold
4. Sliding window inference with Gaussian weighting
5. Average softmax across 5 folds
6. Argmax → binary mask
7. Resample back to original spacing
"""
import os
import time
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

from src.config import SEALS_BASE, SEALS_PLANS, SEALS_FOLDS
from src.preprocessing.seals import prepare_seals_input


def load_plans():
    """Load the nnU-Net plans.pkl file."""
    with open(str(SEALS_PLANS), 'rb') as f:
        plans = pickle.load(f)
    return plans


def build_network_from_plans(plans: dict, device: torch.device):
    """
    Build the nnU-Net v1 Generic_UNet architecture from plans.

    We reconstruct it using torch modules directly based on the plans parameters,
    since we don't want to depend on the full nnunet package.
    """
    stage_plans = plans['plans_per_stage'][0]

    # Architecture parameters from plans
    num_input_channels = plans['num_modalities']  # 2
    num_classes = plans['num_classes'] + 1  # 1 + 1 = 2 (bg + lesion)
    base_num_features = plans['base_num_features']  # 32
    conv_per_stage = plans.get('conv_per_stage', 2)

    pool_op_kernel_sizes = stage_plans['pool_op_kernel_sizes']
    conv_kernel_sizes = stage_plans['conv_kernel_sizes']

    # We need to build the Generic_UNet from nnU-Net v1
    # Import it from a minimal reconstruction
    from src.models._nnunet_arch import Generic_UNet, InitWeights_He
    from torch.nn import Conv3d, InstanceNorm3d, LeakyReLU, Dropout3d

    net = Generic_UNet(
        input_channels=num_input_channels,
        base_num_features=base_num_features,
        num_classes=num_classes,
        num_pool=len(pool_op_kernel_sizes),
        num_conv_per_stage=conv_per_stage,
        feat_map_mul_on_downscale=2,
        conv_op=Conv3d,
        norm_op=InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=Dropout3d,
        dropout_op_kwargs={'p': 0, 'inplace': True},
        nonlin=LeakyReLU,
        nonlin_kwargs={'negative_slope': 1e-2, 'inplace': True},
        deep_supervision=True,
        dropout_in_localization=False,
        final_nonlin=lambda x: x,  # Identity — softmax applied separately
        weightInitializer=InitWeights_He(1e-2),
        pool_op_kernel_sizes=pool_op_kernel_sizes,
        conv_kernel_sizes=conv_kernel_sizes,
        upscale_logits=False,
        convolutional_pooling=True,
        convolutional_upsampling=True,
    )
    net.inference_apply_nonlin = lambda x: F.softmax(x, dim=1)
    return net


def load_fold_model(fold_idx: int, plans: dict, device: torch.device):
    """Load a single fold's model_best checkpoint."""
    fold_dir = SEALS_FOLDS[fold_idx]
    model_path = fold_dir / "model_best.model"
    pkl_path = fold_dir / "model_best.model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"SEALS fold {fold_idx} checkpoint not found: {model_path}")

    net = build_network_from_plans(plans, device)

    # Load checkpoint
    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    # nnU-Net v1 saves state_dict directly
    if 'state_dict' in checkpoint:
        net.load_state_dict(checkpoint['state_dict'], strict=False)
    else:
        net.load_state_dict(checkpoint, strict=False)

    net.to(device)
    net.eval()
    return net


def sliding_window_inference_3d(input_tensor, network, patch_size, step_size=0.5, device=None):
    """
    Perform sliding window inference on a 3D volume with Gaussian weighting.

    Args:
        input_tensor: (1, C, D, H, W) tensor
        network: the model
        patch_size: tuple (pd, ph, pw)
        step_size: fraction of patch size for stride
        device: torch device
    """
    if device is None:
        device = next(network.parameters()).device

    _, C, D, H, W = input_tensor.shape
    pd, ph, pw = patch_size

    # Compute strides
    sd = max(1, int(pd * step_size))
    sh = max(1, int(ph * step_size))
    sw = max(1, int(pw * step_size))

    # Gaussian importance map
    sigma = [s / 8.0 for s in patch_size]
    from scipy.ndimage import gaussian_filter
    tmp = np.zeros(patch_size, dtype=np.float32)
    center = [s // 2 for s in patch_size]
    tmp[center[0], center[1], center[2]] = 1.0
    importance = gaussian_filter(tmp, sigma=sigma, mode='constant')
    importance = importance / importance.max()
    importance[importance < 1e-8] = 1e-8
    importance_tensor = torch.from_numpy(importance).to(device)

    # Pad input if smaller than patch
    pad_d = max(0, pd - D)
    pad_h = max(0, ph - H)
    pad_w = max(0, pw - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        input_tensor = F.pad(input_tensor, (0, pad_w, 0, pad_h, 0, pad_d), mode='constant', value=0)
        _, _, D, H, W = input_tensor.shape

    # Initialize accumulators
    # First pass to get number of output classes
    test_patch = input_tensor[:, :, :pd, :ph, :pw].to(device)
    with torch.no_grad():
        test_out = network(test_patch)
        if isinstance(test_out, (list, tuple)):
            test_out = test_out[0]
    num_classes = test_out.shape[1]
    del test_out, test_patch

    output_sum = torch.zeros((1, num_classes, D, H, W), dtype=torch.float32, device='cpu')
    weight_sum = torch.zeros((1, 1, D, H, W), dtype=torch.float32, device='cpu')

    # Slide
    d_starts = list(range(0, D - pd + 1, sd))
    if d_starts[-1] + pd < D:
        d_starts.append(D - pd)
    h_starts = list(range(0, H - ph + 1, sh))
    if h_starts[-1] + ph < H:
        h_starts.append(H - ph)
    w_starts = list(range(0, W - pw + 1, sw))
    if w_starts[-1] + pw < W:
        w_starts.append(W - pw)

    total_patches = len(d_starts) * len(h_starts) * len(w_starts)
    patch_count = 0

    for d0 in d_starts:
        for h0 in h_starts:
            for w0 in w_starts:
                patch = input_tensor[:, :, d0:d0+pd, h0:h0+ph, w0:w0+pw].to(device)

                with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                    pred = network(patch)
                    if isinstance(pred, (list, tuple)):
                        pred = pred[0]  # Take first output (deepest supervision)
                    pred = F.softmax(pred.float(), dim=1)

                pred_cpu = pred.cpu()
                output_sum[:, :, d0:d0+pd, h0:h0+ph, w0:w0+pw] += pred_cpu * importance_tensor.cpu()
                weight_sum[:, :, d0:d0+pd, h0:h0+ph, w0:w0+pw] += importance_tensor.cpu()

                patch_count += 1

                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    # Normalize
    output = output_sum / (weight_sum + 1e-8)

    # Remove padding
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        orig_d = D - pad_d
        orig_h = H - pad_h
        orig_w = W - pad_w
        output = output[:, :, :orig_d, :orig_h, :orig_w]

    return output


def run_seals_inference(
    dwi_path: str,
    adc_path: str,
    device: torch.device = None,
    progress_callback=None,
) -> dict:
    """
    Run SEALS inference with 5-fold ensemble.

    Returns:
        dict with 'mask', 'probability', 'time_seconds', 'metadata'
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    start_time = time.time()

    if progress_callback:
        progress_callback("Loading and preprocessing DWI + ADC...", 0.05)

    # Prepare input
    prep = prepare_seals_input(dwi_path, adc_path, target_spacing=(1.0, 1.0, 1.0))
    input_array = prep["input"]  # (1, 2, D, H, W)
    input_tensor = torch.from_numpy(input_array).float()

    # Load plans
    plans = load_plans()
    patch_size = tuple(plans['plans_per_stage'][0]['patch_size'])

    if progress_callback:
        progress_callback("Plans loaded, building network...", 0.10)

    # Run each fold
    all_probs = []
    for fold_idx in range(5):
        if progress_callback:
            frac = 0.1 + 0.7 * ((fold_idx + 1) / 5)
            progress_callback(f"Running fold {fold_idx} ({fold_idx+1}/5)...", frac)

        print(f"  SEALS: Inference with fold_{fold_idx} ({fold_idx+1}/5)")

        net = load_fold_model(fold_idx, plans, device)
        probs = sliding_window_inference_3d(input_tensor, net, patch_size, step_size=0.5, device=device)
        all_probs.append(probs)

        del net
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Average across folds
    avg_probs = sum(all_probs) / len(all_probs)
    labels = torch.argmax(avg_probs, dim=1).numpy().astype(np.uint8)[0]

    # Resample back to original spacing
    original_spacing = prep["original_spacing"]
    original_shape = prep["original_img"].shape[:3]
    zoom_factors = [o / r for o, r in zip(labels.shape, original_shape)]
    if not np.allclose(zoom_factors, 1.0, atol=0.01):
        # Resample back using nearest neighbor
        zoom_back = [original_shape[i] / labels.shape[i] for i in range(3)]
        labels = zoom(labels.astype(np.float32), zoom_back, order=0, mode='nearest')
        labels = (labels > 0.5).astype(np.uint8)

    elapsed = time.time() - start_time

    if progress_callback:
        progress_callback("SEALS inference complete.", 1.0)

    import nibabel as _nib
    dwi_img = _nib.load(str(dwi_path))
    if dwi_img.get_fdata().ndim == 4:
        affine = dwi_img.affine
    else:
        affine = dwi_img.affine

    return {
        "mask": labels,
        "time_seconds": round(elapsed, 2),
        "affine": affine,
        "device": str(device),
        "num_folds": 5,
    }
