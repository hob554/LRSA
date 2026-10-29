"""External fixed-LRSA detection components. No model internals are changed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator
import numpy as np
import torch
import torch.nn.functional as F

from lrformer_ad.data.geometry import encode_geometry
from lrformer_ad.data.p4_dataset import _resize_float_chw
from lrformer_ad.data.datasets import _resize_mask
from lrformer_ad.data.preprocess import valid_height_mask


@dataclass(frozen=True)
class View:
    y: int
    x: int
    height: int
    width: int
    real_height: int
    real_width: int


def starts(length: int, patch: int, stride: int) -> list[int]:
    if min(length, patch, stride) <= 0 or stride > patch:
        raise ValueError('Positive dimensions and stride <= patch required')
    last = max(0, length - patch)
    return sorted(set(range(0, last + 1, stride)) | {last})


def views(shape, branch: str, patch=640, stride=640) -> list[View]:
    h, w = map(int, shape)
    if min(h, w) <= 0:
        raise ValueError('Empty source image')
    if branch == 'L640':
        if patch % 32 or stride <= 0:
            raise ValueError('Patch must be a positive multiple of 32')
        return [View(y, x, patch, patch, min(patch, h-y), min(patch, w-x))
                for y in starts(h, patch, stride) for x in starts(w, patch, stride)]
    if branch == 'G_native':
        return [View(0, 0, (h+31)//32*32, (w+31)//32*32, h, w)]
    if branch.startswith('G') and branch[1:].isdigit():
        size = int(branch[1:])
        if size <= 0 or size % 32:
            raise ValueError('Global size must be a multiple of 32')
        return [View(0, 0, size, size, h, w)]
    raise ValueError('Unknown branch: ' + branch)


def view_arrays(encoded, valid, branch, view):
    if branch not in ('L640', 'G_native'):
        return _resize_float_chw(encoded, view.height), _resize_mask(valid, view.height).astype(bool)
    image = np.zeros((3, view.height, view.width), np.float32)
    mask = np.zeros((view.height, view.width), bool)
    rh, rw = view.real_height, view.real_width
    image[:, :rh, :rw] = encoded[:, view.y:view.y+rh, view.x:view.x+rw]
    mask[:rh, :rw] = valid[view.y:view.y+rh, view.x:view.x+rw]
    return image, mask


def grid_valid(valid, grid):
    v = torch.as_tensor(np.asarray(valid), dtype=torch.float32)[None, None]
    return (F.adaptive_avg_pool2d(v, grid)[0, 0] >= .5).numpy()


def owners(valid, branch, patch=640, stride=640, *, grids):
    """Deterministic bank-only cell ownership; keys are sorted native cells.

    Returns (views, [(view_index, flattened_descriptor_index), ...]).
    The 8-pixel cell coordinates are bookkeeping, not receptive-field centres.
    """
    layout = views(valid.shape, branch, patch, stride)
    if len(grids) != len(layout):
        raise ValueError('Actual output grid required for every view')
    chosen = {}
    zero = np.zeros((3,) + valid.shape, np.float32)
    ordinary = []
    for k, v in enumerate(layout):
        _, mask = view_arrays(zero, valid, branch, v)
        gh, gw = map(int, grids[k])
        if min(gh, gw) <= 0:
            raise ValueError('Empty output grid')
        for row, col in np.argwhere(grid_valid(mask, (gh, gw))):
            row, col = int(row), int(col)
            cy, cx = (row+.5)*v.height/gh, (col+.5)*v.width/gw
            if branch in ('L640', 'G_native') and (cy >= v.real_height or cx >= v.real_width):
                continue
            if branch != 'L640':
                ordinary.append((k, row*gw + col))
                continue
            cy, cx = (row+.5)*v.height/gh, (col+.5)*v.width/gw
            if cy >= v.real_height or cx >= v.real_width:
                continue
            key = (int((v.y+cy)//8), int((v.x+cx)//8))
            distance = min(cy, cx, v.height-cy, v.width-cx)
            rank = (-distance, v.y, v.x, row, col)
            if key not in chosen or rank < chosen[key][0]:
                chosen[key] = (rank, (k, row*gw+col))
    return layout, ([chosen[key][1] for key in sorted(chosen)] if branch == 'L640' else ordinary)


def nearest(queries, memory, chunk=256):
    if chunk <= 0 or memory.ndim != 2 or not len(memory):
        raise ValueError('Nonempty 2D bank and positive chunk required')
    if not torch.isfinite(memory).all() or not torch.isfinite(queries).all():
        raise ValueError('Nonfinite descriptors')
    if queries.shape[1] != memory.shape[1]:
        raise ValueError('Descriptor dimensions differ')
    # Identical metric to the existing P5/D1 query scorer: Euclidean cdist.
    return torch.cat([torch.cdist(q, memory).min(dim=1).values
                      for q in queries.split(chunk)], 0) if len(queries) else queries.new_empty((0,))


class Detector:
    def __init__(self, model, stats, device='cpu', patch=640, stride=640, chunk=256):
        self.model = model.eval()
        self.stats = stats
        self.device = torch.device(device)
        self.patch, self.stride, self.chunk = patch, stride, chunk

    def encode(self, height):
        valid = valid_height_mask(height).astype(bool)
        if not valid.any():
            raise ValueError('Image has no valid geometry')
        return encode_geometry(height, self.stats), valid

    def _feature(self, image):
        with torch.inference_mode():
            feature = self.model(torch.from_numpy(np.ascontiguousarray(image))[None].to(self.device))
        if feature.ndim != 4 or feature.shape[0] != 1 or min(feature.shape[-2:]) <= 0:
            raise ValueError('Unexpected S123 feature shape: ' + str(feature.shape))
        if not torch.isfinite(feature).all():
            raise ValueError('Nonfinite model output')
        return feature

    def candidate_layout(self, height, branch):
        encoded, valid = self.encode(height)
        layout = views(valid.shape, branch, self.patch, self.stride)
        grids = []
        for v in layout:
            image, _ = view_arrays(encoded, valid, branch, v)
            grids.append(tuple(self._feature(image).shape[-2:]))
        return owners(valid, branch, self.patch, self.stride, grids=grids), grids

    def candidates(self, height, branch):
        encoded, valid = self.encode(height)
        (layout, indices), _ = self.candidate_layout(height, branch)
        if not indices:
            raise ValueError('No valid memory candidates')
        result = None
        index = np.asarray(indices, dtype=np.int64)
        for k, v in enumerate(layout):
            positions = np.flatnonzero(index[:, 0] == k)
            if not len(positions):
                continue
            image, _ = view_arrays(encoded, valid, branch, v)
            feature = self._feature(image)
            flat = feature[0].permute(1, 2, 0).reshape(-1, feature.shape[1])
            values = flat[torch.as_tensor(index[positions, 1], device=self.device)].cpu().numpy()
            if result is None:
                result = np.empty((len(indices), values.shape[1]), np.float32)
            result[positions] = values
        return result, index

    def _map(self, encoded, valid, branch, memory):
        result = np.zeros(valid.shape, np.float32)
        coverage = np.zeros(valid.shape, np.uint32)
        for v in views(valid.shape, branch, self.patch, self.stride):
            image, mask = view_arrays(encoded, valid, branch, v)
            feature = self._feature(image)
            gh, gw = feature.shape[-2:]
            flat = feature[0].permute(1, 2, 0).reshape(-1, feature.shape[1])
            keep = torch.as_tensor(grid_valid(mask, (gh, gw)).reshape(-1), device=self.device)
            if hasattr(self,'work'):
                self.work['views'] += 1
                self.work['queries'] += int(keep.sum().item())
                self.work['input_pixels'] += int(mask.size)
                self.work['padded_pixels'] += int(mask.size-v.real_height*v.real_width) if branch in ('L640','G_native') else 0
            distances = feature.new_zeros(gh*gw)
            distances[keep] = nearest(flat[keep], memory, self.chunk)
            score = F.interpolate(distances.reshape(1, 1, gh, gw), size=mask.shape,
                                  mode='bilinear', align_corners=False)
            score *= torch.as_tensor(mask, device=self.device)[None, None]
            if branch not in ('L640', 'G_native'):
                score = F.interpolate(score, size=valid.shape, mode='bilinear', align_corners=False)
                return score[0, 0].cpu().numpy()*valid, np.ones(valid.shape, np.uint32)
            native = score[0, 0, :v.real_height, :v.real_width].cpu().numpy()
            dest = np.s_[v.y:v.y+v.real_height, v.x:v.x+v.real_width]
            result[dest] += native
            coverage[dest] += 1
        if np.any(coverage[valid] == 0):
            raise ValueError('Native valid pixels were not covered')
        result /= np.maximum(coverage, 1)
        result *= valid
        return result, coverage

    def score(self, height, branch, memory):
        encoded, valid = self.encode(height)
        with torch.inference_mode():
            scores, coverage = self._map(encoded, valid, branch, memory)
        return scores, valid, coverage

    def fused(self, height, branches, memories, scales):
        """Online path encodes height once; all model/scoring work is repeated."""
        if not branches or not (len(branches) == len(memories) == len(scales)):
            raise ValueError('Mismatched fusion arguments')
        encoded, valid = self.encode(height)
        self.work=dict(views=0,queries=0,input_pixels=0,padded_pixels=0)
        maps = []
        with torch.inference_mode():
            for branch, memory in zip(branches, memories):
                maps.append(self._map(encoded, valid, branch, memory)[0])
        return fuse(maps, scales), valid


def checked_sorted(arrays):
    arrays = [np.sort(np.asarray(a, dtype=np.float32).ravel()) for a in arrays]
    if not arrays or any(not len(a) or not np.isfinite(a).all() or a[0] < 0 for a in arrays):
        raise ValueError('Calibration requires nonempty finite nonnegative scores for each image')
    return arrays


def equal_image_quantile(arrays, quantile=.99):
    """Exact higher quantile using float32 bit-order search without concatenation."""
    if not 0 < quantile <= 1:
        raise ValueError('Invalid quantile')
    arrays = checked_sorted(arrays)
    lo, hi = 0, int(np.float32(max(a[-1] for a in arrays)).view(np.uint32))
    while lo < hi:
        mid = (lo+hi)//2
        threshold = np.uint32(mid).view(np.float32)
        cdf = np.mean([np.searchsorted(a, threshold, side='right')/len(a) for a in arrays])
        if cdf >= quantile:
            hi = mid
        else:
            lo = mid+1
    return float(np.uint32(lo).view(np.float32))


def calibrate(arrays, pixel_limit=.01):
    arrays = checked_sorted(arrays)
    threshold = equal_image_quantile(arrays, 1-pixel_limit)
    fpr = float(np.mean([(len(a)-np.searchsorted(a, threshold, side='right'))/len(a) for a in arrays]))
    # Floating roundoff in CDF vs FPR must never silently violate the limit.
    if fpr > pixel_limit + 1e-12:
        raise ValueError('Calibration failed strict FPR contract')
    return threshold, fpr


def fit_scale(arrays):
    q = equal_image_quantile(arrays, .99)
    if not np.isfinite(q) or q <= 1e-8:
        raise ValueError('Degenerate q99 scale')
    return q


def fuse(maps, scales, method='mean'):
    if not maps or len(maps) != len(scales) or len({m.shape for m in maps}) != 1:
        raise ValueError('Fusion inputs do not align')
    if any(not np.isfinite(q) or q <= 1e-8 for q in scales):
        raise ValueError('Invalid scale')
    z = np.stack([np.asarray(m, np.float32)/q for m, q in zip(maps, scales)])
    if not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError('Invalid anomaly scores')
    if method == 'mean':
        return z.mean(axis=0, dtype=np.float32)
    if method == 'max':
        return z.max(axis=0)
    raise ValueError('Unsupported fusion method')


def paired_bootstrap_indices(labels, has_small, repeats=10000, seed=20260920) -> Iterator[np.ndarray]:
    """Draw ONCE per category and share each index vector across all arms/seeds."""
    labels, has_small = np.asarray(labels, bool), np.asarray(has_small, bool)
    if labels.shape != has_small.shape or labels.ndim != 1 or not len(labels):
        raise ValueError('Invalid strata')
    if np.any(has_small & ~labels):
        raise ValueError('Normal image cannot have a small GT component')
    strata = [np.flatnonzero(~labels), np.flatnonzero(labels & has_small),
              np.flatnonzero(labels & ~has_small)]
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield np.concatenate([rng.choice(g, len(g), replace=True) for g in strata if len(g)])


def accuracy_state(delta, low, high, seed_deltas, category_deltas):
    values = [delta, low, high, *seed_deltas, *category_deltas]
    if not np.isfinite(values).all() or low > high:
        return 'INCONCLUSIVE'
    if high < 0:
        return 'NEGATIVE_EVIDENCE'
    if high < .01:
        return 'BELOW_PRACTICAL_EFFECT'
    if delta >= .01 and low > 0 and all(x > 0 for x in seed_deltas) and sum(x > 0 for x in category_deltas) >= 2:
        return 'SUPPORTED_DEV'
    return 'INCONCLUSIVE_OR_BELOW_GATE'


def guard_state(low, high, margin, higher_is_better=True):
    if not np.isfinite([low, high]).all() or low > high:
        return 'GUARD_INCONCLUSIVE'
    if higher_is_better:
        return 'GUARD_SUPPORTED_DEV' if low >= -margin else ('GUARD_VIOLATED' if high < -margin else 'GUARD_INCONCLUSIVE')
    return 'GUARD_SUPPORTED_DEV' if high <= margin else ('GUARD_VIOLATED' if low > margin else 'GUARD_INCONCLUSIVE')
