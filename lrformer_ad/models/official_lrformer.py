"""Standalone LRFormer-T compatible with the official ImageNet checkpoint.

The architecture is adapted from the Apache-2.0 licensed reference
implementation at https://github.com/yuhuan-wu/LRFormer. It intentionally
preserves the official module names so checkpoints can be loaded strictly
without depending on MMCV or MMSegmentation.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


LRFORMER_TINY_EMBED_DIMS = (48, 96, 240, 384)
LRFORMER_TINY_DEPTHS = (2, 2, 6, 3)
LRFORMER_TINY_HEADS = (2, 4, 10, 16)
LRFORMER_TINY_MLP_RATIOS = (8, 8, 4, 4)
LRFORMER_TINY_Q_POOLED_SIZES = (16, 16, 16, 16)
ATTENTION_MODES = ("lrsa", "global_mhsa", "global_mhsa_sdpa")
SDPA_BACKENDS = ("auto", "flash", "efficient", "math", "cudnn")


def _sdpa_context(backend: str):
    if backend == "auto":
        return nullcontext()
    mapping = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
    try:
        selected = mapping[backend]
    except KeyError as error:
        raise ValueError(
            f"Unsupported sdpa_backend={backend!r}; expected one of {SDPA_BACKENDS}."
        ) from error
    return sdpa_kernel(selected)


@dataclass(frozen=True)
class CheckpointLoadReport:
    path: str
    sha256: str
    tensor_keys: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def _drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
    scale_by_keep: bool = True,
) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class IRB(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        kernel_size: int = 3,
        extra_act: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = nn.GELU()
        self.act1 = nn.GELU() if extra_act else nn.Identity()
        self.conv = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_features,
        )
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = x.shape
        x = x.permute(0, 2, 1).reshape(batch, channels, height, width)
        x = self.act(self.fc1(x))
        x = x + self.conv(x)
        x = self.fc2(x)
        return x.reshape(batch, channels, -1).permute(0, 2, 1)


class PoolingAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        pooled_sizes: list[int],
        q_pooled_size: int,
        q_conv: bool,
        geometry_query: bool = False,
        gqp_gamma: float = 1.0,
        gqp_tau: float = 1.0,
        attention_mode: str = "lrsa",
        sdpa_backend: str = "auto",
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.q = nn.Sequential(nn.Linear(dim, dim, bias=qkv_bias))
        self.kv = nn.Sequential(nn.Linear(dim, dim * 2, bias=qkv_bias))
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.pooled_sizes = pooled_sizes
        self.pools = nn.ModuleList()
        self.eps = 0.001
        self.norm = nn.LayerNorm(dim)
        self.q_pooled_size = q_pooled_size
        if attention_mode not in ATTENTION_MODES:
            raise ValueError(f"Unsupported attention_mode={attention_mode!r}.")
        if geometry_query and attention_mode != "lrsa":
            raise ValueError("Geometry query is only defined for LRSA pooling attention.")
        self.attention_mode = attention_mode
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(
                f"Unsupported sdpa_backend={sdpa_backend!r}; expected one of {SDPA_BACKENDS}."
            )
        self.sdpa_backend = sdpa_backend
        if gqp_tau <= 0:
            raise ValueError(f"gqp_tau must be positive, received {gqp_tau}.")
        if not 0.0 <= gqp_gamma <= 1.0:
            raise ValueError(f"gqp_gamma must be in [0, 1], received {gqp_gamma}.")
        self.geometry_query = bool(geometry_query)
        self.gqp_gamma = float(gqp_gamma)
        self.gqp_tau = float(gqp_tau)
        if q_conv and q_pooled_size > 1:
            self.q_conv: nn.Conv2d | None = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
            self.q_norm: nn.LayerNorm | None = nn.LayerNorm(dim)
        else:
            self.q_conv = None
            self.q_norm = None

    def _aspect_size(self, size: int, height: int, width: int) -> tuple[int, int]:
        if width >= height:
            return size, round(width * size / height + self.eps)
        return round(height * size / width + self.eps), size

    @staticmethod
    def geometry_preserving_query_pool(
        source: torch.Tensor,
        saliency: torch.Tensor,
        valid_mask: torch.Tensor | None,
        output_size: tuple[int, int],
        *,
        gamma: float,
        tau: float,
    ) -> torch.Tensor:
        """Pool query features with parameter-free, geometry-derived cell weights."""
        average = F.adaptive_avg_pool2d(source, output_size)
        if gamma == 0.0:
            return average
        if tau <= 0:
            raise ValueError(f"tau must be positive, received {tau}.")
        if saliency.ndim != 4 or saliency.shape[1] != 1:
            raise ValueError(
                f"saliency must have shape [B,1,H,W], received {tuple(saliency.shape)}."
            )
        if saliency.shape[0] != source.shape[0] or saliency.shape[-2:] != source.shape[-2:]:
            raise ValueError("saliency batch/spatial shape must match source.")
        if valid_mask is None:
            valid_mask = torch.ones_like(saliency)
        if valid_mask.shape != saliency.shape:
            raise ValueError("valid_mask shape must equal saliency shape.")
        saliency = saliency.to(device=source.device, dtype=source.dtype)
        valid_mask = (valid_mask > 0).to(device=source.device, dtype=source.dtype)
        if not torch.isfinite(saliency).all():
            raise FloatingPointError("Non-finite GQP saliency.")
        # A per-image constant shift cancels inside every pooling cell and avoids overflow.
        logits = saliency / tau
        masked_logits = torch.where(
            valid_mask > 0,
            logits,
            torch.full_like(logits, -torch.inf),
        )
        valid_max = masked_logits.amax(dim=(-2, -1), keepdim=True)
        valid_max = torch.where(torch.isfinite(valid_max), valid_max, torch.zeros_like(valid_max))
        logits = logits - valid_max
        weights = torch.exp(logits.clamp(min=-50.0, max=0.0)) * valid_mask
        denominator = F.adaptive_avg_pool2d(weights, output_size)
        numerator = F.adaptive_avg_pool2d(source * weights, output_size)
        has_evidence = denominator > torch.finfo(source.dtype).eps
        weighted = numerator / denominator.clamp_min(torch.finfo(source.dtype).eps)
        weighted = torch.where(has_evidence, weighted, average)
        return average + float(gamma) * (weighted - average)

    def forward(
        self,
        x: torch.Tensor,
        height: int,
        width: int,
        d_convs: nn.ModuleList,
        geometry_saliency: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, _, channels = x.shape
        if self.attention_mode in {"global_mhsa", "global_mhsa_sdpa"}:
            query = self.q(x).reshape(
                batch, -1, self.num_heads, channels // self.num_heads
            ).permute(0, 2, 1, 3).contiguous()
            normalized = self.norm(x)
            key_value = self.kv(normalized).reshape(
                batch, -1, 2, self.num_heads, channels // self.num_heads
            ).permute(2, 0, 3, 1, 4)
            key, value = key_value[0], key_value[1]
            if self.attention_mode == "global_mhsa":
                attention = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
                attention = self.attn_drop(attention)
                output = attention @ value
            else:
                dropout_p = self.attn_drop.p if self.training else 0.0
                with _sdpa_context(self.sdpa_backend):
                    output = F.scaled_dot_product_attention(
                        query,
                        key,
                        value,
                        dropout_p=dropout_p,
                        is_causal=False,
                        scale=self.scale,
                    )
            output = output.transpose(1, 2).reshape(batch, -1, channels)
            return self.proj_drop(self.proj(output))
        source = x.transpose(1, 2).reshape(batch, channels, height, width)
        if self.q_pooled_size > 1:
            query_size = self._aspect_size(self.q_pooled_size, height, width)
            if self.geometry_query:
                if geometry_saliency is None:
                    raise ValueError("geometry_saliency is required when GQP is enabled.")
                query = self.geometry_preserving_query_pool(
                    source,
                    geometry_saliency,
                    valid_mask,
                    query_size,
                    gamma=self.gqp_gamma,
                    tau=self.gqp_tau,
                )
            else:
                query = F.adaptive_avg_pool2d(source, query_size)
            _, _, query_height, query_width = query.shape
            if self.q_conv is not None and self.q_norm is not None:
                query = query + self.q_conv(query)
                query = self.q_norm(query.flatten(2).transpose(1, 2))
            else:
                query = query.flatten(2).transpose(1, 2)
        else:
            query_height, query_width = height, width
            query = x

        query = self.q(query).reshape(
            batch, -1, self.num_heads, channels // self.num_heads
        ).permute(0, 2, 1, 3).contiguous()

        pools = []
        for pooled_size, depthwise_conv in zip(self.pooled_sizes, d_convs):
            pool = F.adaptive_avg_pool2d(
                source, self._aspect_size(pooled_size, height, width)
            )
            pools.append((pool + depthwise_conv(pool)).flatten(2))
        pooled_tokens = self.norm(torch.cat(pools, dim=2).permute(0, 2, 1))
        key_value = self.kv(pooled_tokens).reshape(
            batch, -1, 2, self.num_heads, channels // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        key, value = key_value[0], key_value[1]

        attention = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attention = self.attn_drop(attention)
        x = (attention @ value).transpose(1, 2).reshape(batch, -1, channels)
        x = self.proj_drop(self.proj(x))
        if self.q_pooled_size > 1:
            x = x.transpose(1, 2).reshape(batch, channels, query_height, query_width)
            x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
            x = x.flatten(2).transpose(1, 2)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        *,
        qkv_bias: bool,
        qk_scale: float | None,
        drop: float,
        attn_drop: float,
        drop_path: float,
        norm_layer,
        layer_scale: bool,
        pooled_sizes: list[int],
        q_pooled_size: int,
        q_conv: bool,
        extra_act: bool,
        geometry_query: bool = False,
        gqp_gamma: float = 1.0,
        gqp_tau: float = 1.0,
        attention_mode: str = "lrsa",
        sdpa_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.pre_norm = nn.Identity()
        self.norm1 = norm_layer(dim)
        self.attn = PoolingAttention(
            dim,
            num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            pooled_sizes=pooled_sizes,
            q_pooled_size=q_pooled_size,
            q_conv=q_conv,
            geometry_query=geometry_query,
            gqp_gamma=gqp_gamma,
            gqp_tau=gqp_tau,
            attention_mode=attention_mode,
            sdpa_backend=sdpa_backend,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = IRB(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            extra_act=extra_act,
            drop=drop,
        )
        self.ls = layer_scale
        if layer_scale:
            self.layer_scale_1 = nn.Parameter(1e-6 * torch.ones(dim))
            self.layer_scale_2 = nn.Parameter(1e-6 * torch.ones(dim))
        self.cpe = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(
        self,
        x: torch.Tensor,
        height: int,
        width: int,
        d_convs: nn.ModuleList,
        geometry_saliency: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, _, channels = x.shape
        x = x.permute(0, 2, 1).reshape(batch, channels, height, width)
        x = self.pre_norm(x)
        x = self.cpe(x) + x
        x = x.flatten(2).permute(0, 2, 1)
        if self.ls:
            x = x + self.drop_path(
                self.layer_scale_1[None, None, :]
                * self.attn(
                    self.norm1(x), height, width, d_convs, geometry_saliency, valid_mask
                )
            )
            x = x + self.drop_path(
                self.layer_scale_2[None, None, :] * self.mlp(self.norm2(x), height, width)
            )
        else:
            x = x + self.drop_path(
                self.attn(self.norm1(x), height, width, d_convs, geometry_saliency, valid_mask)
            )
            x = x + self.drop_path(self.mlp(self.norm2(x), height, width))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, 3, stride=2, padding=1)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), (height, width)


class Stem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        hidden = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.norm = nn.LayerNorm(out_channels, eps=1e-6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.conv1(x)
        height, width = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), (height, width)


class OfficialLRFormerTiny(nn.Module):
    """Official LRFormer-T backbone with a 384-D stage-1/2/3 patch output."""

    stage_channels = LRFORMER_TINY_EMBED_DIMS
    selected_stages = (1, 2, 3)
    output_dim = sum(LRFORMER_TINY_EMBED_DIMS[:3])

    def __init__(
        self,
        in_channels: int = 3,
        drop_path_rate: float = 0.1,
        *,
        geometry_query: bool = False,
        gqp_gamma: float = 1.0,
        gqp_tau: float = 1.0,
        attention_mode: str = "lrsa",
        sdpa_backend: str = "auto",
        lrsa_pool_sizes: tuple[int, int, int, int] | None = None,
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError("The official LRFormer-T checkpoint requires exactly 3 input channels.")
        if attention_mode not in ATTENTION_MODES:
            raise ValueError(f"Unsupported attention_mode={attention_mode!r}.")
        if geometry_query and attention_mode != "lrsa":
            raise ValueError("GeoLRFormer cannot be combined with the global-MHSA control.")

        embed_dims = LRFORMER_TINY_EMBED_DIMS
        depths = LRFORMER_TINY_DEPTHS
        heads = LRFORMER_TINY_HEADS
        mlp_ratios = LRFORMER_TINY_MLP_RATIOS
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(
                f"Unsupported sdpa_backend={sdpa_backend!r}; expected one of {SDPA_BACKENDS}."
            )
        q_pooled_sizes = (
            LRFORMER_TINY_Q_POOLED_SIZES
            if lrsa_pool_sizes is None
            else tuple(int(size) for size in lrsa_pool_sizes)
        )
        if len(q_pooled_sizes) != 4 or any(size <= 0 for size in q_pooled_sizes):
            raise ValueError("lrsa_pool_sizes must contain four positive integers.")
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        base_pooled_sizes = (11, 8, 6, 4)
        pooled_sizes = [
            [round(size * q_size / 16.0 + 0.001) for size in base_pooled_sizes]
            for q_size in q_pooled_sizes
        ]

        self.num_classes = 1000
        self.geometry_query = bool(geometry_query)
        self.gqp_gamma = float(gqp_gamma)
        self.gqp_tau = float(gqp_tau)
        self.attention_mode = attention_mode
        self.sdpa_backend = sdpa_backend
        self.lrsa_pool_sizes = tuple(q_pooled_sizes)
        self.depths = depths
        self.embed_dims = embed_dims
        self.patch_embed1 = Stem(in_channels, embed_dims[0])
        self.patch_embed2 = PatchEmbed(embed_dims[0], embed_dims[1])
        self.patch_embed3 = PatchEmbed(embed_dims[1], embed_dims[2])
        self.patch_embed4 = PatchEmbed(embed_dims[2], embed_dims[3])

        for stage_index, channels in enumerate(embed_dims, start=1):
            setattr(
                self,
                f"d_convs{stage_index}",
                nn.ModuleList(
                    [nn.Conv2d(channels, channels, 3, padding=1, groups=channels) for _ in range(4)]
                ),
            )

        drop_paths = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cursor = 0
        for stage_index, (channels, depth, num_heads, mlp_ratio, q_size) in enumerate(
            zip(embed_dims, depths, heads, mlp_ratios, q_pooled_sizes), start=1
        ):
            blocks = nn.ModuleList(
                [
                    Block(
                        channels,
                        num_heads,
                        mlp_ratio,
                        qkv_bias=True,
                        qk_scale=None,
                        drop=0.0,
                        attn_drop=0.0,
                        drop_path=drop_paths[cursor + block_index],
                        norm_layer=norm_layer,
                        layer_scale=stage_index >= 3,
                        pooled_sizes=pooled_sizes[stage_index - 1],
                        q_pooled_size=q_size,
                        q_conv=False,
                        extra_act=False,
                        geometry_query=self.geometry_query,
                        gqp_gamma=self.gqp_gamma,
                        gqp_tau=self.gqp_tau,
                        attention_mode=self.attention_mode,
                        sdpa_backend=self.sdpa_backend,
                    )
                    for block_index in range(depth)
                ]
            )
            setattr(self, f"block{stage_index}", blocks)
            cursor += depth

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Conv2d(embed_dims[-1], 1280, 1)
        self.norm = nn.BatchNorm2d(1280)
        self.head = nn.Linear(1280, self.num_classes)
        self._frozen = False

    def _run_stage(
        self,
        x: torch.Tensor,
        patch_embed: nn.Module,
        blocks: nn.ModuleList,
        d_convs: nn.ModuleList,
        geometry_saliency: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = x.shape[0]
        tokens, (height, width) = patch_embed(x)
        stage_saliency = None
        stage_valid = None
        if geometry_saliency is not None:
            stage_saliency = F.interpolate(
                geometry_saliency, size=(height, width), mode="bilinear", align_corners=False
            )
        if valid_mask is not None:
            stage_valid = F.interpolate(valid_mask.float(), size=(height, width), mode="nearest")
        for block in blocks:
            tokens = block(tokens, height, width, d_convs, stage_saliency, stage_valid)
        return tokens.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()

    def forward_features(
        self,
        x: torch.Tensor,
        geometry_saliency: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        *,
        max_stage: int = 4,
    ) -> list[torch.Tensor]:
        if self.geometry_query and geometry_saliency is None:
            raise ValueError("GeoLRFormer requires geometry_saliency.")
        if max_stage not in {1, 2, 3, 4}:
            raise ValueError("max_stage must be one of 1, 2, 3, or 4.")
        outputs = []
        for stage_index in range(1, max_stage + 1):
            x = self._run_stage(
                x,
                getattr(self, f"patch_embed{stage_index}"),
                getattr(self, f"block{stage_index}"),
                getattr(self, f"d_convs{stage_index}"),
                geometry_saliency,
                valid_mask,
            )
            outputs.append(x)
        return outputs

    @staticmethod
    def fuse_features(features: list[torch.Tensor]) -> torch.Tensor:
        if len(features) not in {3, 4}:
            raise ValueError(f"Expected three or four LRFormer stages, received {len(features)}.")
        target_size = features[1].shape[-2:]
        if features[0].shape[-2:] != (target_size[0] * 2, target_size[1] * 2):
            raise ValueError("Stage 1 must be exactly twice the stage-2 spatial resolution.")
        stage1 = F.avg_pool2d(features[0], kernel_size=2, stride=2)
        stage2 = features[1]
        stage3 = F.interpolate(features[2], size=target_size, mode="bilinear", align_corners=False)
        aligned = [F.normalize(feature, p=2, dim=1) for feature in (stage1, stage2, stage3)]
        return torch.cat(aligned, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        geometry_saliency: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The anomaly detector is registered as S123. Stage 4 is deliberately not
        # executed because it cannot affect the fused detector descriptor.
        return self.fuse_features(
            self.forward_features(x, geometry_saliency, valid_mask, max_stage=3)
        )

    def freeze(self) -> "OfficialLRFormerTiny":
        self.requires_grad_(False)
        self._frozen = True
        self.eval()
        return self

    def train(self, mode: bool = True) -> "OfficialLRFormerTiny":
        super().train(False if self._frozen else mode)
        return self

    def load_pretrained(
        self,
        checkpoint: str | Path,
        *,
        expected_sha256: str | None = None,
        strict: bool = True,
    ) -> CheckpointLoadReport:
        checkpoint_path = Path(checkpoint)
        digest = _file_sha256(checkpoint_path)
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            raise ValueError(
                f"Checkpoint SHA256 mismatch for {checkpoint_path}: expected "
                f"{expected_sha256.lower()}, got {digest.lower()}."
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = _extract_state_dict(payload)
        incompatible = self.load_state_dict(state_dict, strict=strict)
        return CheckpointLoadReport(
            path=str(checkpoint_path.resolve()),
            sha256=digest,
            tensor_keys=len(state_dict),
            missing_keys=tuple(incompatible.missing_keys),
            unexpected_keys=tuple(incompatible.unexpected_keys),
        )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_state_dict(payload) -> dict[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint must contain a mapping, received {type(payload).__name__}.")
    for key in ("state_dict", "model"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            payload = candidate
            break
    state_dict = dict(payload)
    for prefix in ("module.", "backbone."):
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            state_dict = {key[len(prefix) :]: value for key, value in state_dict.items()}
    non_tensors = [key for key, value in state_dict.items() if not isinstance(value, torch.Tensor)]
    if non_tensors:
        raise TypeError(f"Checkpoint state_dict has non-tensor values: {non_tensors[:3]}.")
    return state_dict
