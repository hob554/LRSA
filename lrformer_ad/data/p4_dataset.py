"""Dataset wrapper for leakage-safe P4 geometry experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .datasets import MVTec3DADDataset, _read_height, _read_mask, _resize_mask
from .geometry import GeometryStats, SaliencyStats, build_geometry_saliency, encode_geometry
from .preprocess import valid_height_mask


def _resize_float_chw(array: np.ndarray, image_size: int) -> np.ndarray:
    channels = []
    for channel in np.asarray(array, dtype=np.float32):
        image = Image.fromarray(channel, mode="F")
        image = image.resize((image_size, image_size), Image.BILINEAR)
        channels.append(np.asarray(image, dtype=np.float32))
    return np.stack(channels)


class P4GeometryDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str,
        geometry_stats: GeometryStats,
        saliency_stats: SaliencyStats,
        image_size: int = 256,
    ) -> None:
        self.base = MVTec3DADDataset(
            root=root,
            category=category,
            split=split,
            input_mode="height_grad_curvature",
            image_size=image_size,
        )
        self.geometry_stats = geometry_stats
        self.saliency_stats = saliency_stats
        self.image_size = int(image_size)

    @property
    def records(self):
        return self.base.records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        height = _read_height(record.height_path)
        image = _resize_float_chw(encode_geometry(height, self.geometry_stats), self.image_size)
        saliency = _resize_float_chw(
            build_geometry_saliency(height, self.saliency_stats), self.image_size
        )
        valid = _resize_mask(valid_height_mask(height), self.image_size)
        mask = _resize_mask(_read_mask(record.mask_path, height.shape), self.image_size)
        return {
            "image": torch.from_numpy(image),
            "geometry_saliency": torch.from_numpy(saliency),
            "valid_mask": torch.from_numpy(valid[None].astype(np.float32)),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "label": torch.tensor(record.label, dtype=torch.long),
            "path": str(record.height_path),
            "defect_type": record.defect_type,
        }
