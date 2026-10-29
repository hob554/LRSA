from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .preprocess import build_height_features, valid_height_mask


try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover - allows docs/preprocess use without torch.
    torch = None

    class Dataset:  # type: ignore[no-redef]
        pass


try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


@dataclass(frozen=True)
class SampleRecord:
    height_path: Path
    split: str
    label: int
    defect_type: str
    mask_path: Path | None = None


def _read_height(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    elif path.suffix.lower() in {".tif", ".tiff"} and tifffile is not None:
        arr = tifffile.imread(path)
    else:
        arr = np.asarray(Image.open(path))

    arr = np.asarray(arr)
    if arr.ndim == 3:
        # MVTec 3D-AD organized xyz TIFF stores z in channel 2.
        channel = 2 if arr.shape[-1] >= 3 else 0
        arr = arr[..., channel]
    return arr.astype(np.float32)


def _read_mask(path: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None or not path.exists():
        return np.zeros(shape, dtype=np.uint8)
    mask = np.asarray(Image.open(path).convert("L"))
    return (mask > 0).astype(np.uint8)


def _resize_chw(features: np.ndarray, image_size: int) -> np.ndarray:
    resized = []
    for channel in features:
        img = Image.fromarray(channel.astype(np.float32), mode="F")
        img = img.resize((image_size, image_size), Image.BILINEAR)
        resized.append(np.asarray(img, dtype=np.float32))
    return np.stack(resized, axis=0)


def _resize_mask(mask: np.ndarray, image_size: int) -> np.ndarray:
    img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    img = img.resize((image_size, image_size), Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


class MVTec3DADDataset(Dataset):
    """MVTec 3D-AD style height-map dataset.

    The loader searches common depth/height folders first (`xyz`, `depth`,
    `height`) and falls back to image files under each split/defect folder.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        input_mode: str = "height",
        image_size: int = 256,
        category: str | None = None,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("MVTec3DADDataset requires PyTorch.")
        self.root = Path(root)
        self.category = category
        if category and (self.root / category).exists():
            self.root = self.root / category
        self.split = split
        self.input_mode = input_mode
        self.image_size = image_size
        self.transform = transform
        self.records = self._scan_records()
        if not self.records:
            raise FileNotFoundError(f"No samples found under {self.root} for split={split}.")

    def _scan_records(self) -> list[SampleRecord]:
        split_root = self.root / self.split
        if not split_root.exists():
            return []

        records: list[SampleRecord] = []
        for defect_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            defect_type = defect_dir.name
            label = 0 if defect_type == "good" else 1
            source_dir = self._choose_source_dir(defect_dir)
            for path in sorted(p for p in source_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
                mask_path = self._match_mask(path, defect_type) if label else None
                records.append(SampleRecord(path, self.split, label, defect_type, mask_path))
        return records

    @staticmethod
    def _choose_source_dir(defect_dir: Path) -> Path:
        for name in ("xyz", "depth", "height", "gray", "rgb"):
            candidate = defect_dir / name
            if candidate.exists():
                return candidate
        return defect_dir

    def _match_mask(self, height_path: Path, defect_type: str) -> Path | None:
        gt_roots = [
            # Current official MVTec 3D-AD layout: test/<defect_type>/gt/*.png.
            height_path.parents[1] / "gt",
            # Older MVTec-AD-style layout: ground_truth/<defect_type>/*.png.
            self.root / "ground_truth" / defect_type,
        ]
        for gt_root in gt_roots:
            if not gt_root.exists():
                continue
            candidates = [
                gt_root / height_path.name,
                gt_root / f"{height_path.stem}.png",
                gt_root / f"{height_path.stem}_mask.png",
            ]
            for candidate in candidates:
                if candidate.exists():
                    return candidate
            matches = list(gt_root.rglob(f"{height_path.stem}*"))
            if matches:
                return matches[0]
        return None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        height = _read_height(record.height_path)
        features = build_height_features(height, self.input_mode)
        valid_mask = valid_height_mask(height)
        mask = _read_mask(record.mask_path, height.shape[:2])
        features = _resize_chw(features, self.image_size)
        valid_mask = _resize_mask(valid_mask, self.image_size)
        mask = _resize_mask(mask, self.image_size)
        if self.transform is not None:
            features = self.transform(features)
        return {
            "image": torch.from_numpy(features),
            "valid_mask": torch.from_numpy(valid_mask[None].astype(np.float32)),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "label": torch.tensor(record.label, dtype=torch.long),
            "path": str(record.height_path),
            "defect_type": record.defect_type,
        }


class SyntheticHeightDataset(Dataset):
    """Small deterministic synthetic dataset for smoke tests."""

    def __init__(
        self,
        split: str,
        input_mode: str = "height",
        image_size: int = 128,
        normal_count: int = 24,
        anomaly_count: int = 12,
        seed: int = 42,
    ) -> None:
        if torch is None:
            raise RuntimeError("SyntheticHeightDataset requires PyTorch.")
        self.split = split
        self.input_mode = input_mode
        self.image_size = image_size
        self.normal_count = normal_count
        self.anomaly_count = anomaly_count
        self.rng = np.random.default_rng(seed)
        self.items = self._make_items()

    def _base_surface(self, idx: int) -> np.ndarray:
        h = self.image_size
        y, x = np.mgrid[0:h, 0:h].astype(np.float32)
        surface = 0.2 * np.sin(x / 11.0 + idx) + 0.15 * np.cos(y / 17.0)
        surface += self.rng.normal(0.0, 0.015, size=(h, h)).astype(np.float32)
        return surface.astype(np.float32)

    def _inject_defect(self, height: np.ndarray, idx: int) -> tuple[np.ndarray, np.ndarray]:
        h = self.image_size
        mask = np.zeros((h, h), dtype=np.uint8)
        cy = int(h * (0.3 + 0.4 * ((idx % 5) / 4)))
        cx = int(h * (0.35 + 0.3 * ((idx % 7) / 6)))
        radius = max(4, h // 16)
        yy, xx = np.ogrid[:h, :h]
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius
        height = height.copy()
        height[blob] += 0.8
        mask[blob] = 1
        return height, mask

    def _make_items(self) -> list[tuple[np.ndarray, np.ndarray, int, str]]:
        count = self.normal_count if self.split == "train" else self.normal_count + self.anomaly_count
        items = []
        for idx in range(count):
            height = self._base_surface(idx)
            label = 0
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            defect_type = "good"
            if self.split != "train" and idx >= self.normal_count:
                height, mask = self._inject_defect(height, idx)
                label = 1
                defect_type = "synthetic_bump"
            items.append((height, mask, label, defect_type))
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        height, mask, label, defect_type = self.items[index]
        features = build_height_features(height, self.input_mode)
        return {
            "image": torch.from_numpy(features),
            "valid_mask": torch.ones((1, self.image_size, self.image_size), dtype=torch.float32),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "label": torch.tensor(label, dtype=torch.long),
            "path": f"synthetic/{self.split}/{index:04d}.npy",
            "defect_type": defect_type,
        }
