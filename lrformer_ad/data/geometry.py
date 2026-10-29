"""Leakage-safe continuous geometry encodings for GEOLRFORMER-P4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .preprocess import erode_valid_mask, valid_height_mask


GEOMETRY_MODES = ("hhh", "hxy", "hgc", "n3")


@dataclass(frozen=True)
class GeometryStats:
    mode: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    count: tuple[int, int, int]
    source_split: str = "train/good"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "mean": list(self.mean),
            "std": list(self.std),
            "count": list(self.count),
            "source_split": self.source_split,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "GeometryStats":
        return cls(
            mode=str(payload["mode"]),
            mean=tuple(float(value) for value in payload["mean"]),
            std=tuple(float(value) for value in payload["std"]),
            count=tuple(int(value) for value in payload["count"]),
            source_split=str(payload["source_split"]),
        )


@dataclass(frozen=True)
class SaliencyStats:
    mean_gradient: float
    std_gradient: float
    count_gradient: int
    mean_curvature: float
    std_curvature: float
    count_curvature: int
    source_split: str = "train/good"

    def to_dict(self) -> dict:
        return {
            "mean_gradient": self.mean_gradient,
            "std_gradient": self.std_gradient,
            "count_gradient": self.count_gradient,
            "mean_curvature": self.mean_curvature,
            "std_curvature": self.std_curvature,
            "count_curvature": self.count_curvature,
            "source_split": self.source_split,
        }


def _validated_height(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height = np.asarray(height, dtype=np.float32)
    if height.ndim != 2:
        raise ValueError(f"height must be HxW, received shape={height.shape}.")
    mask = valid_height_mask(height)
    clean = np.where(mask > 0, height, 0.0).astype(np.float32)
    return clean, mask


def _derivatives(height: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, ...]:
    dy, dx = np.gradient(height.astype(np.float32))
    derivative_valid = erode_valid_mask(valid, radius=1)
    dx = (dx * derivative_valid).astype(np.float32)
    dy = (dy * derivative_valid).astype(np.float32)
    gradient = np.sqrt(dx * dx + dy * dy).astype(np.float32)
    padded = np.pad(height, 1, mode="edge")
    curvature = np.abs(
        padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        - 4.0 * height
    ).astype(np.float32)
    curvature *= derivative_valid
    return dx, dy, gradient, curvature, derivative_valid


def raw_geometry_channels(height: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return raw three-channel geometry and per-channel validity masks."""
    if mode not in GEOMETRY_MODES:
        raise ValueError(f"Unsupported geometry mode {mode!r}; expected {GEOMETRY_MODES}.")
    height, valid = _validated_height(height)
    dx, dy, gradient, curvature, derivative_valid = _derivatives(height, valid)
    if mode == "hhh":
        channels = np.stack((height, height, height))
        masks = np.stack((valid, valid, valid))
    elif mode == "hxy":
        channels = np.stack((height, dx, dy))
        masks = np.stack((valid, derivative_valid, derivative_valid))
    elif mode == "hgc":
        channels = np.stack((height, gradient, curvature))
        masks = np.stack((valid, derivative_valid, derivative_valid))
    else:
        norm = np.sqrt(dx * dx + dy * dy + 1.0).astype(np.float32)
        channels = np.stack((-dx / norm, -dy / norm, 1.0 / norm))
        masks = np.stack((derivative_valid, derivative_valid, derivative_valid))
    channels = np.where(masks > 0, channels, 0.0).astype(np.float32)
    return channels, masks.astype(np.float32)


def _moments(arrays: Iterable[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, ...]:
    sums = np.zeros(3, dtype=np.float64)
    sums_sq = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for channels, masks in arrays:
        for channel in range(3):
            values = channels[channel][masks[channel] > 0].astype(np.float64)
            if values.size:
                sums[channel] += values.sum()
                sums_sq[channel] += np.square(values).sum()
                counts[channel] += values.size
    if np.any(counts == 0):
        raise ValueError(f"Cannot fit geometry statistics with empty channels: counts={counts.tolist()}.")
    means = sums / counts
    variances = np.maximum(sums_sq / counts - np.square(means), 0.0)
    stds = np.sqrt(variances)
    stds[stds < 1e-6] = 1.0
    return means, stds, counts


def fit_geometry_stats(
    heights: Iterable[np.ndarray],
    mode: str,
    *,
    source_split: str = "train/good",
) -> GeometryStats:
    if source_split != "train/good":
        raise ValueError("P4 geometry statistics may only be fitted from train/good samples.")
    means, stds, counts = _moments(raw_geometry_channels(height, mode) for height in heights)
    return GeometryStats(
        mode=mode,
        mean=tuple(float(value) for value in means),
        std=tuple(float(value) for value in stds),
        count=tuple(int(value) for value in counts),
        source_split=source_split,
    )


def encode_geometry(height: np.ndarray, stats: GeometryStats) -> np.ndarray:
    if stats.source_split != "train/good":
        raise ValueError("GeometryStats provenance is not train/good.")
    channels, masks = raw_geometry_channels(height, stats.mode)
    mean = np.asarray(stats.mean, dtype=np.float32)[:, None, None]
    std = np.asarray(stats.std, dtype=np.float32)[:, None, None]
    encoded = (channels - mean) / std
    encoded[masks <= 0] = 0.0
    if not np.isfinite(encoded).all():
        raise FloatingPointError("Non-finite geometry encoding.")
    return encoded.astype(np.float32)


def fit_saliency_stats(
    heights: Iterable[np.ndarray],
    *,
    source_split: str = "train/good",
) -> SaliencyStats:
    if source_split != "train/good":
        raise ValueError("P4 saliency statistics may only be fitted from train/good samples.")
    def pairs():
        for height in heights:
            clean, valid = _validated_height(height)
            _, _, gradient, curvature, derivative_valid = _derivatives(clean, valid)
            yield (
                np.stack((gradient, curvature, curvature)),
                np.stack((derivative_valid,) * 3),
            )

    means, stds, counts = _moments(pairs())
    return SaliencyStats(
        mean_gradient=float(means[0]),
        std_gradient=float(stds[0]),
        count_gradient=int(counts[0]),
        mean_curvature=float(means[1]),
        std_curvature=float(stds[1]),
        count_curvature=int(counts[1]),
        source_split=source_split,
    )


def build_geometry_saliency(height: np.ndarray, stats: SaliencyStats) -> np.ndarray:
    if stats.source_split != "train/good":
        raise ValueError("SaliencyStats provenance is not train/good.")
    clean, valid = _validated_height(height)
    _, _, gradient, curvature, derivative_valid = _derivatives(clean, valid)
    gradient_z = np.abs((gradient - stats.mean_gradient) / stats.std_gradient)
    curvature_z = np.abs((curvature - stats.mean_curvature) / stats.std_curvature)
    saliency = (gradient_z + curvature_z) * derivative_valid
    if not np.isfinite(saliency).all():
        raise FloatingPointError("Non-finite geometry saliency.")
    return saliency[None].astype(np.float32)
