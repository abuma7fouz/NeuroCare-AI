"""
NVAUTO preprocessing: reproduces the original MONAI transform pipeline.

Original pipeline (from DeepISLES src/NVAUTO/process.py):
1. LoadImaged — loads [adc_path, dwi_path] as multi-channel image
2. EnsureChannelFirstd
3. CastToTyped — float32
4. EnsureTyped — tensor
5. Spacingd — resample to [1,1,1] mm isotropic, bilinear
6. NormalizeIntensityd — per-channel z-score on nonzero voxels

Input order: [ADC, DWI] (channel 0 = ADC, channel 1 = DWI)
"""
import numpy as np
from monai import transforms, data


def get_nvauto_transforms():
    """Build the NVAUTO validation transform pipeline exactly as in the original."""
    val_transform = transforms.Compose([
        transforms.LoadImaged(keys=['image']),
        transforms.EnsureChannelFirstd(keys=['image']),
        transforms.CastToTyped(keys=['image'], dtype=np.float32),
        transforms.EnsureTyped(keys=['image'], data_type='tensor'),
        transforms.Spacingd(keys=['image'], pixdim=[1, 1, 1], mode=['bilinear']),
        transforms.NormalizeIntensityd(keys='image', nonzero=True, channel_wise=True),
    ])
    return val_transform


def prepare_nvauto_input(adc_path: str, dwi_path: str):
    """
    Prepare NVAUTO input: returns a MONAI Dataset and DataLoader
    with the correct transform pipeline applied.

    Input order matches original: [adc_path, dwi_path]
    """
    val_transform = get_nvauto_transforms()
    validation_files = [{"image": [str(adc_path), str(dwi_path)]}]
    val_ds = data.Dataset(data=validation_files, transform=val_transform)
    val_loader = data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, sampler=None)
    return val_ds, val_loader, val_transform
