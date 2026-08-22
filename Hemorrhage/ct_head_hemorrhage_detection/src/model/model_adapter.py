"""Self-contained PyTorch adapter matching the pretrained ianpan/ct-head-hemorrhage-detection model."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from src.config import (
    IMAGE_SIZE,
    MAX_SEQUENCE_LENGTH,
    MODEL_DIR,
    MODEL_REPO,
    NUM_CLASSES,
    NUM_SEGMENTATION_FOLDS,
    SERIES_BLEND_ALPHAS,
    SLICE_BLEND_ALPHAS,
)
from src.model.labels import CLASS_NAMES

logger = logging.getLogger(__name__)


class SeparableConv2d(nn.Sequential):
    """Depthwise-separable 2D convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
                bias=bias,
            ),
            nn.Conv2d(in_channels, out_channels, 1, bias=bias),
        )


class ASPPSeparableConv(nn.Sequential):
    """ASPP branch with separable convolution, batch norm, and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__(
            SeparableConv2d(
                in_channels,
                out_channels,
                3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPPPooling(nn.Sequential):
    """ASPP global pooling branch with bilinear upsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for module in self:
            x = module(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        atrous_rates: tuple[int, ...] = (6, 12, 18, 24),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        for rate in atrous_rates:
            modules.append(ASPPSeparableConv(in_channels, out_channels, rate))
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        res = torch.cat(res, dim=1)
        return self.project(res)


class DeepLabV3PlusDecoder(nn.Module):
    """DeepLabV3+ segmentation decoder using multiscale features."""

    def __init__(
        self,
        encoder_channels: list[int] = [64, 64, 128, 256, 512],
        out_channels: int = 256,
        atrous_rates: tuple[int, ...] = (6, 12, 18, 24),
        aspp_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        high_res_channels = encoder_channels[1]  # 64
        low_res_channels = encoder_channels[-1]  # 512

        self.aspp = nn.Sequential(
            ASPP(low_res_channels, out_channels, atrous_rates, aspp_dropout),
            SeparableConv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(high_res_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            SeparableConv2d(out_channels + 48, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        low_res = features[-1]
        aspp_features = self.aspp(low_res)
        high_res = self.block1(features[1])
        aspp_upsampled = F.interpolate(
            aspp_features, size=high_res.shape[-2:], mode="bilinear", align_corners=False
        )
        concat = torch.cat([aspp_upsampled, high_res], dim=1)
        out = self.block2(concat)
        return [out]


class SegmentationHead(nn.Module):
    """Segmentation output head mapping decoder channels to class logits."""

    def __init__(self, in_channels: int = 256, out_channels: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionPool(nn.Module):
    """Class-specific attention pooling over sequence dimension."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 128, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, in_dim))
        self.classifier_bias = nn.Parameter(torch.empty(num_classes))

    def forward(
        self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, S, in_dim)
        attn_logits = self.attention(x)  # (B, S, num_classes)
        if valid_mask is not None:
            attn_logits = attn_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
        attn = F.softmax(attn_logits, dim=1)  # (B, S, num_classes)
        pooled = torch.einsum("bsk,bsd->bkd", attn, x)  # (B, num_classes, in_dim)
        logits = (pooled * self.classifier_weight).sum(-1) + self.classifier_bias  # (B, num_classes)
        return logits, attn


class HemorrhageSequenceNet(nn.Module):
    """2-layer Bidirectional GRU with position encoding and dual attention heads."""

    def __init__(self, feature_dim: int = 512, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(feature_dim)
        self.mil_pool = AttentionPool(in_dim=feature_dim, num_classes=num_classes)
        self.projection = nn.Linear(feature_dim, feature_dim)
        self.projection_norm = nn.LayerNorm(feature_dim)
        self.sequence = nn.GRU(
            input_size=feature_dim + 1,  # 512 features + 1 position
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.slice_head = nn.Linear(512, num_classes)
        self.sequence_pool = AttentionPool(in_dim=feature_dim, num_classes=num_classes)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.input_norm(batch["x"])
        valid_mask = batch.get("valid_mask")
        mil_logits, mil_attn = self.mil_pool(x, valid_mask)

        proj = self.projection_norm(self.projection(x))
        pos = batch["position"]
        if pos.ndim == 2:
            pos = pos.unsqueeze(-1)
        gru_in = torch.cat([proj, pos], dim=-1)
        gru_out, _ = self.sequence(gru_in)

        slice_logits = self.slice_head(gru_out)
        series_logits, seq_attn = self.sequence_pool(gru_out, valid_mask)
        return {
            "slice_logits": slice_logits,
            "series_logits": series_logits,
            "mil_logits": mil_logits,
            "sequence_attention": seq_attn,
            "mil_attention": mil_attn,
        }


class HemorrhageModelAdapter:
    """Unified Adapter for the complete CT Head Hemorrhage Detection ensemble."""

    def __init__(
        self,
        model_dir: Union[str, Path] = MODEL_DIR,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Initializing HemorrhageModelAdapter on device: {self.device}")
        self._load_classifier()
        self._load_sequence_model()
        self._load_segmentation_ensemble()

    def _load_classifier(self) -> None:
        classifier_path = self.model_dir / "classifier" / "model.safetensors"
        if not classifier_path.exists():
            raise FileNotFoundError(f"Classifier weights not found: {classifier_path}")

        st = load_file(str(classifier_path), device="cpu")
        # Build timm MaxViT backbone
        self.backbone = timm.create_model(
            "maxvit_tiny_tf_512.in1k",
            in_chans=9,
            num_classes=0,
            pretrained=False,
        )
        backbone_dict = {
            k.replace("backbone.", ""): v
            for k, v in st.items()
            if k.startswith("backbone.") and not k.startswith("backbone.head.")
        }
        self.backbone.load_state_dict(backbone_dict, strict=False)

        # Classifier head components
        self.head_norm = self.backbone.head.norm
        self.head_norm.load_state_dict({
            "weight": st["backbone.head.norm.weight"],
            "bias": st["backbone.head.norm.bias"],
        })
        self.head_fc_weight = nn.Parameter(st["backbone.head.pre_logits.fc.weight"])
        self.head_fc_bias = nn.Parameter(st["backbone.head.pre_logits.fc.bias"])
        self.linear = nn.Linear(512, NUM_CLASSES)
        self.linear.load_state_dict({
            "weight": st["linear.weight"],
            "bias": st["linear.bias"],
        })

        self.backbone.eval().to(self.device)
        self.head_norm.eval().to(self.device)
        self.linear.eval().to(self.device)
        self.head_fc_weight = self.head_fc_weight.to(self.device)
        self.head_fc_bias = self.head_fc_bias.to(self.device)

    def _load_sequence_model(self) -> None:
        sequence_path = self.model_dir / "sequence" / "model.safetensors"
        if not sequence_path.exists():
            raise FileNotFoundError(f"Sequence model weights not found: {sequence_path}")

        st = load_file(str(sequence_path), device="cpu")
        self.sequence_model = HemorrhageSequenceNet()
        self.sequence_model.load_state_dict(st, strict=True)
        self.sequence_model.eval().to(self.device)

    def _load_segmentation_ensemble(self) -> None:
        self.segmentation_decoders: list[DeepLabV3PlusDecoder] = []
        self.segmentation_heads: list[SegmentationHead] = []

        for fold in range(NUM_SEGMENTATION_FOLDS):
            fold_path = self.model_dir / "segmentation" / f"fold{fold}.safetensors"
            if not fold_path.exists():
                raise FileNotFoundError(f"Segmentation fold weights not found: {fold_path}")

            st = load_file(str(fold_path), device="cpu")
            dec_st = {k.removeprefix("decoder."): v for k, v in st.items() if k.startswith("decoder.")}
            head_st = {k.removeprefix("segmentation_head."): v for k, v in st.items() if k.startswith("segmentation_head.")}

            decoder = DeepLabV3PlusDecoder()
            decoder.load_state_dict(dec_st, strict=True)
            head = SegmentationHead()
            head.load_state_dict(head_st, strict=True)

            self.segmentation_decoders.append(decoder.eval().to(self.device))
            self.segmentation_heads.append(head.eval().to(self.device))

    def _extract_multiscale_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-stage feature maps from MaxViT backbone."""
        # MaxViT stem + stages
        stem_out = self.backbone.stem(x)
        features = [stem_out]
        feat = stem_out
        for stage in self.backbone.stages:
            feat = stage(feat)
            features.append(feat)
        # features has [stem (B, 64, 256, 256), stage0 (B, 64, 128, 128), stage1 (B, 128, 64, 64), stage2 (B, 256, 32, 32), stage3 (B, 512, 16, 16)]
        return features

    def _encode_batch(
        self,
        tensor_9ch: torch.Tensor,
        return_segmentation: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode a batch of 9-channel slabs into pooled features, base logits, and segmentation maps."""
        # Normalized input: convert [0, 1] to [-1, 1]
        x_norm = tensor_9ch * 2.0 - 1.0

        autocast_kwargs = {
            "device_type": self.device.type,
            "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            "enabled": self.device.type == "cuda",
        }

        with torch.autocast(**autocast_kwargs):
            features = self._extract_multiscale_features(x_norm)
            fmap_last = features[-1]
            normed = self.head_norm(fmap_last)
            pre_logits = torch.tanh(
                F.conv2d(normed, self.head_fc_weight, self.head_fc_bias)
            )
            pooled_features = F.adaptive_avg_pool2d(pre_logits, (1, 1)).flatten(1)
            base_logits = self.linear(pooled_features)

        segmentation = None
        if return_segmentation:
            fold_masks = []
            for decoder, head in zip(self.segmentation_decoders, self.segmentation_heads):
                with torch.autocast(**autocast_kwargs):
                    dec_out = decoder(features)[-1]
                    seg_logits = head(dec_out)
                    seg_probs = F.interpolate(
                        seg_logits.float(),
                        size=(IMAGE_SIZE, IMAGE_SIZE),
                        mode="bilinear",
                        align_corners=False,
                    ).sigmoid()
                fold_masks.append(seg_probs)
            segmentation = torch.stack(fold_masks).mean(0)

        return pooled_features.float(), base_logits.float(), segmentation

    @torch.inference_mode()
    def predict_slice(
        self,
        slab_9ch: Union[np.ndarray, torch.Tensor],
        return_segmentation: bool = True,
    ) -> dict[str, Any]:
        """Predict on a single 9-channel slab."""
        if isinstance(slab_9ch, np.ndarray):
            if slab_9ch.shape != (9, IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected slab shape (9, {IMAGE_SIZE}, {IMAGE_SIZE}), got {slab_9ch.shape}")
            tensor = torch.from_numpy(slab_9ch[None]).float().to(self.device)
        else:
            tensor = slab_9ch.float().to(self.device)
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)

        pooled, base_logits, seg = self._encode_batch(tensor, return_segmentation=return_segmentation)
        probs = torch.sigmoid(base_logits)[0].cpu().numpy()

        result: dict[str, Any] = {
            "slice_classification": probs,
            "slice_logits": base_logits[0].cpu().numpy(),
            "pooled_features": pooled[0].cpu().numpy(),
            "class_names": CLASS_NAMES,
        }
        if seg is not None:
            result["segmentation"] = seg[0].cpu().numpy()
        return result

    @torch.inference_mode()
    def predict_series(
        self,
        slabs: Union[np.ndarray, torch.Tensor],
        batch_size: int = 4,
        return_segmentation: bool = True,
    ) -> dict[str, Any]:
        """Predict on a complete sequence of 9-channel slabs for an entire patient series."""
        if isinstance(slabs, np.ndarray):
            slabs_tensor = torch.from_numpy(slabs).float()
        else:
            slabs_tensor = slabs.float()

        num_slices = len(slabs_tensor)
        if num_slices == 0:
            raise ValueError("Empty series cannot be predicted.")

        pooled_batches: list[torch.Tensor] = []
        base_logit_batches: list[torch.Tensor] = []
        segmentation_batches: list[torch.Tensor] = []

        for start in range(0, num_slices, batch_size):
            stop = min(start + batch_size, num_slices)
            batch = slabs_tensor[start:stop].to(self.device)
            pooled, base_logits, seg = self._encode_batch(batch, return_segmentation=return_segmentation)
            pooled_batches.append(pooled)
            base_logit_batches.append(base_logits)
            if seg is not None:
                segmentation_batches.append(seg.cpu())

        pooled_all = torch.cat(pooled_batches, dim=0)
        base_logits_all = torch.cat(base_logit_batches, dim=0)

        # Sequence BiGRU contextualization
        position = torch.linspace(0, 1, num_slices, device=self.device).unsqueeze(0).unsqueeze(-1)
        seq_batch = {
            "x": pooled_all.unsqueeze(0),
            "position": position,
            "valid_mask": torch.ones((1, num_slices), dtype=torch.bool, device=self.device),
            "length": torch.tensor([num_slices], dtype=torch.long, device=self.device),
        }

        seq_output = self.sequence_model(seq_batch)
        contextual_slice_logits = seq_output["slice_logits"][0].float()
        contextual_series_logits = seq_output["series_logits"][0].float()
        mil_series_logits = seq_output["mil_logits"][0].float()

        slice_alpha = torch.tensor(SLICE_BLEND_ALPHAS, device=self.device, dtype=torch.float32)
        blended_slice_logits = (1.0 - slice_alpha) * base_logits_all + slice_alpha * contextual_slice_logits

        base_series_prob = base_logits_all.sigmoid().amax(dim=0).clamp(1e-6, 1.0 - 1e-6)
        base_series_logits = torch.logit(base_series_prob)

        series_alpha = torch.tensor(SERIES_BLEND_ALPHAS, device=self.device, dtype=torch.float32)
        blended_series_logits = (1.0 - series_alpha) * base_series_logits + series_alpha * contextual_series_logits

        output: dict[str, Any] = {
            "class_names": CLASS_NAMES,
            "pooled_features": pooled_all.cpu().numpy(),
            "base_slice_classification": base_logits_all.sigmoid().cpu().numpy(),
            "contextual_slice_classification": contextual_slice_logits.sigmoid().cpu().numpy(),
            "slice_classification": blended_slice_logits.sigmoid().cpu().numpy(),
            "base_series_classification": base_series_prob.cpu().numpy(),
            "contextual_series_classification": contextual_series_logits.sigmoid().cpu().numpy(),
            "series_classification": blended_series_logits.sigmoid().cpu().numpy(),
            "mil_series_classification": mil_series_logits.sigmoid().cpu().numpy(),
            "sequence_attention": seq_output["sequence_attention"][0].float().cpu().numpy(),
            "mil_attention": seq_output["mil_attention"][0].float().cpu().numpy(),
        }

        if segmentation_batches:
            output["segmentation"] = torch.cat(segmentation_batches, dim=0).numpy()

        return output
