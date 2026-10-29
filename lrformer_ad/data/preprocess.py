from __future__ import annotations

import numpy as np


INPUT_CHANNELS = {
    "height": 1,
    "height_grad": 2,
    "height_grad_curvature": 3,
    "height_aware": 6,
}


def valid_height_mask(height: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return a 0/1 mask for observed MVTec 3D height pixels.

    MVTec 3D-AD stores missing XYZ points as (0, 0, 0), so the extracted
    height channel is invalid when it is zero even though it is finite.
    """
    height = np.asarray(height, dtype=np.float32)
    return (np.isfinite(height) & (np.abs(height) > eps)).astype(np.float32)


def erode_valid_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Keep pixels whose complete square neighborhood contains valid heights."""
    mask = (np.asarray(mask) > 0).astype(np.float32)
    if radius <= 0:
        return mask
    padded = np.pad(mask, radius, mode="constant", constant_values=0)
    out = np.ones_like(mask, dtype=np.float32)
    kernel_size = 2 * radius + 1
    for row_offset in range(kernel_size):
        for col_offset in range(kernel_size):
            out = np.minimum(
                out,
                padded[row_offset : row_offset + mask.shape[0], col_offset : col_offset + mask.shape[1]],
            )
    return out


def normalize_height(
    height: np.ndarray,
    eps: float = 1e-6,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize valid height values to zero mean and unit variance."""
    height = np.asarray(height, dtype=np.float32)
    if valid_mask is None:
        valid = valid_height_mask(height).astype(bool)
    else:
        valid = (np.asarray(valid_mask) > 0) & np.isfinite(height)
    if not valid.any():
        return np.zeros_like(height, dtype=np.float32)
    observed = height[valid]
    mean = float(observed.mean())
    std = float(observed.std())
    if std < eps:
        std = 1.0
    out = (height - mean) / std
    out[~valid] = 0.0
    return out.astype(np.float32)


def smooth_height(height: np.ndarray, radius: int) -> np.ndarray:
    """Apply a small box filter used for scale-space curvature channels."""
    if radius <= 0:
        return height.astype(np.float32)
    h = height.astype(np.float32)
    padded = np.pad(h, radius, mode="edge")
    out = np.zeros_like(h, dtype=np.float32)
    kernel_size = 2 * radius + 1
    for row_offset in range(kernel_size):
        for col_offset in range(kernel_size):
            out += padded[row_offset : row_offset + h.shape[0], col_offset : col_offset + h.shape[1]]
    return out / float(kernel_size * kernel_size)


def gradient_magnitude(height: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Return normalized first-order height gradient magnitude."""
    gy, gx = np.gradient(height.astype(np.float32))
    grad = np.sqrt(gx * gx + gy * gy)
    derivative_mask = erode_valid_mask(mask, radius=1) if mask is not None else np.isfinite(grad)
    grad *= derivative_mask
    return normalize_height(grad, valid_mask=derivative_mask)


def curvature_proxy(
    height: np.ndarray,
    radius: int = 0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Approximate local curvature with a discrete Laplacian."""
    h = smooth_height(height, radius)
    padded = np.pad(h, 1, mode="edge")
    lap = (
        padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        - 4.0 * h
    )
    derivative_mask = (
        erode_valid_mask(mask, radius=radius + 1)
        if mask is not None
        else np.isfinite(lap)
    )
    lap *= derivative_mask
    return normalize_height(np.abs(lap), valid_mask=derivative_mask)


def build_height_features(height: np.ndarray, mode: str) -> np.ndarray:
    """Build channel-first height-map features.

    Modes:
    - height: [height]
    - height_grad: [height, gradient]
    - height_grad_curvature: [height, gradient, curvature]
    - height_aware: [height, gradient, curvature, valid_mask, curvature_s2, curvature_s4]
    """
    mask = valid_height_mask(height)
    norm_height = normalize_height(height)
    if mode == "height":
        channels = [norm_height]
    elif mode == "height_grad":
        channels = [norm_height, gradient_magnitude(norm_height, mask)]
    elif mode == "height_grad_curvature":
        channels = [
            norm_height,
            gradient_magnitude(norm_height, mask),
            curvature_proxy(norm_height, mask=mask),
        ]
    elif mode == "height_aware":
        channels = [
            norm_height,
            gradient_magnitude(norm_height, mask),
            curvature_proxy(norm_height, mask=mask),
            mask,
            curvature_proxy(norm_height, radius=2, mask=mask),
            curvature_proxy(norm_height, radius=4, mask=mask),
        ]
    else:
        raise ValueError(
            f"Unsupported input mode '{mode}'. Expected height, "
            "height_grad, height_grad_curvature, or height_aware."
        )
    return np.stack(channels, axis=0).astype(np.float32)
