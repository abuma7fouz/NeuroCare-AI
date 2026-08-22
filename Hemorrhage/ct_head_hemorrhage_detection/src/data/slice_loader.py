"""Slice loader for loading individual CT slices and masks with caching."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from src.data.preprocessing import load_raw_image

logger = logging.getLogger(__name__)


class SliceLoader:
    """Helper class to load Brain, Bone, and Mask images for any patient slice."""

    def __init__(self, cache_images: bool = True) -> None:
        self.cache_images = cache_images
        self._cache: dict[str, np.ndarray] = {}

    def load_image(self, path: Union[str, Path]) -> np.ndarray:
        """Load 2D grayscale image array, with optional caching."""
        p_str = str(Path(path).resolve())
        if self.cache_images and p_str in self._cache:
            return self._cache[p_str]

        arr = load_raw_image(path)
        if self.cache_images:
            self._cache[p_str] = arr
        return arr

    def load_mask(self, mask_path: Optional[Union[str, Path]]) -> Optional[np.ndarray]:
        """Load ground-truth hemorrhage segmentation mask if available."""
        if mask_path is None:
            return None
        p = Path(mask_path)
        if not p.is_file():
            return None
        return self.load_image(p)

    def clear_cache(self) -> None:
        """Clear cached image arrays."""
        self._cache.clear()
