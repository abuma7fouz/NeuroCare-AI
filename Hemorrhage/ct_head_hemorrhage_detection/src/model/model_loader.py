"""Model loading and caching utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import torch

from src.config import DEVICE, MODEL_DIR
from src.model.model_adapter import HemorrhageModelAdapter

logger = logging.getLogger(__name__)

_GLOBAL_MODEL: Optional[HemorrhageModelAdapter] = None


def load_model(
    model_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> HemorrhageModelAdapter:
    """Load an instance of the HemorrhageModelAdapter."""
    m_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    dev = device if device is not None else DEVICE
    logger.info(f"Loading HemorrhageModelAdapter from {m_dir} onto {dev}")
    return HemorrhageModelAdapter(model_dir=m_dir, device=dev)


def get_model(
    model_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    force_reload: bool = False,
) -> HemorrhageModelAdapter:
    """Get the global cached model adapter singleton."""
    global _GLOBAL_MODEL
    if _GLOBAL_MODEL is None or force_reload:
        _GLOBAL_MODEL = load_model(model_dir=model_dir, device=device)
    return _GLOBAL_MODEL
