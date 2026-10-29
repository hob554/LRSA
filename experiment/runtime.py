"""Portable I/O and model construction around the preserved experiment core."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
import torch

from experiment import core, metrics
from lrformer_ad.data.datasets import _read_height
from lrformer_ad.data.geometry import fit_geometry_stats
from lrformer_ad.data.preprocess import valid_height_mask
from lrformer_ad.models.official_lrformer import OfficialLRFormerTiny
from lrformer_ad.models.baseline_adapters import SwinTinyFeatureAdapter
from lrformer_ad.utils.sdpa_audit import audit_sdpa_cuda_kernel

ROOT = Path(__file__).resolve().parents[1]
DIMS = {'lrsa_q16': 384, 'global_sdpa': 384, 'swin_t': 672}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def configure():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def records(category, split, manifest=None):
    payload = manifest if manifest is not None else read(ROOT / 'configs/dataset_manifest.json')
    rows = [r for r in payload['records'] if r['category'] == category and r['split'] == split]
    if not rows or (split in ('train', 'validation') and any(r['label'] or r['defect'] != 'good' for r in rows)):
        raise ValueError('Missing or non-normal training/validation split')
    return rows


def checked_path(data_root, row, kind='xyz'):
    base = Path(data_root).resolve()
    entry = row['files'][kind]
    path = (base / entry['path']).resolve()
    if base not in path.parents:
        raise ValueError('Dataset path escapes root')
    if sha(path) != entry['sha256']:
        raise ValueError('Dataset checksum mismatch: ' + entry['path'])
    return path


def make_detector(system, weights_root, stats, device):
    if system not in DIMS:
        raise ValueError('Unknown backbone')
    weights = read(ROOT / 'configs/experiment.json')['weights']
    entry = weights['swin_t' if system == 'swin_t' else 'lrformer_tiny']
    path = Path(weights_root) / entry['filename']
    if sha(path) != entry['sha256']:
        raise ValueError('Checkpoint checksum mismatch: ' + path.name)
    if system == 'swin_t':
        model = SwinTinyFeatureAdapter(weights=None)
        model.backbone.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    else:
        model = OfficialLRFormerTiny(drop_path_rate=0.,
            attention_mode='lrsa' if system == 'lrsa_q16' else 'global_mhsa_sdpa',
            sdpa_backend='efficient' if str(device).startswith('cuda') else 'auto',
            lrsa_pool_sizes=(16, 16, 16, 16))
        model.load_pretrained(path, expected_sha256=entry['sha256'], strict=True)
    model.freeze().to(device)
    return core.Detector(model, stats, device=device, patch=640, stride=640, chunk=256)


def audit(detector, system, height, branch):
    if system != 'global_sdpa' or detector.device.type != 'cuda':
        return None
    encoded, valid = detector.encode(height)
    view = core.views(valid.shape, branch)[0]
    image, _ = core.view_arrays(encoded, valid, branch, view)
    x = torch.from_numpy(np.ascontiguousarray(image))[None].to(detector.device)
    result = audit_sdpa_cuda_kernel(detector.model, x, expected_attention_calls=10, expected_backend='efficient')
    if result['status'] != 'PASS':
        raise RuntimeError('Fused efficient SDPA audit failed')
    return result


def build_bank(detector, rows, data_root, branch, capacity, seed, dimension):
    if any(r['split'] != 'train' or r['label'] for r in rows):
        raise ValueError('Memory bank requires normal training records')
    counts = []
    for row in rows:
        (_, indices), _ = detector.candidate_layout(_read_height(checked_path(data_root, row)), branch)
        counts.append(len(indices))
    if sum(counts) < capacity:
        raise ValueError('Not enough valid normal descriptors')
    selected = torch.randperm(sum(counts), generator=torch.Generator().manual_seed(seed))[:capacity].numpy()
    bank = np.empty((capacity, dimension), np.float32)
    offset = 0
    for row, count in zip(rows, counts):
        positions = np.flatnonzero((selected >= offset) & (selected < offset + count))
        if len(positions):
            features, _ = detector.candidates(_read_height(checked_path(data_root, row)), branch)
            if features.shape != (count, dimension):
                raise ValueError('Backbone candidate grid/dimension differs')
            bank[positions] = features[selected[positions] - offset]
        offset += count
    if not np.isfinite(bank).all():
        raise ValueError('Nonfinite memory bank')
    return bank, selected, counts


def calibrate(detector, rows, data_root, branches, banks):
    scales = []
    for branch, bank in zip(branches, banks):
        arrays = []
        for row in rows:
            score, valid, _ = detector.score(_read_height(checked_path(data_root, row)), branch, bank)
            arrays.append(score[valid])
        scales.append(core.fit_scale(arrays))
    arrays = []
    maxima = []
    for row in rows:
        score, valid = detector.fused(_read_height(checked_path(data_root, row)), branches, banks, scales)
        arrays.append(score[valid])
        maxima.append(float(score[valid].max()))
    threshold, fpr = core.calibrate(arrays, .01)
    image_threshold, image_fpr = core.calibrate([np.asarray([s], np.float32) for s in maxima], .05)
    return dict(scales=scales, threshold=threshold, validation_fpr=fpr,
        image_threshold=image_threshold, validation_image_fpr=image_fpr)


def raw_truth(data_root, row, shape):
    if not row['label']:
        return np.zeros(shape, bool)
    with Image.open(checked_path(data_root, row, 'gt')) as im:
        truth = np.asarray(im.convert('L')) > 0
    if truth.shape != tuple(shape):
        raise ValueError('Native GT and prediction shapes differ')
    return truth


def region_scores(truth, score, threshold):
    labels, count = ndimage.label(truth, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    hits = np.bincount(labels[score > threshold], minlength=count + 1)
    groups = {k: [] for k in ('small', 'medium', 'large', 'non_small')}
    for i in range(1, count + 1):
        fraction = sizes[i] / truth.size
        name = 'small' if fraction <= .001 else ('medium' if fraction <= .01 else 'large')
        value = float(hits[i] / sizes[i])
        groups[name].append(value)
        if name != 'small':
            groups['non_small'].append(value)
    return {k: float(np.mean(v)) if v else None for k, v in groups.items()}


def evaluate(data_root, rows, entries, map_dir, calibration):
    import psutil
    if [r['path'] for r in rows] != [e['path'] for e in entries]:
        raise ValueError('Test prediction pairing differs from manifest')
    needed = sum(r['shape'][0] * r['shape'][1] for r in rows) * 160 + 2 * 1024**3
    if psutil.virtual_memory().available < needed:
        raise MemoryError('Exact full-frame metrics require approximately %.2f GiB free RAM' % (needed / 1024**3))
    scores = [np.load(Path(map_dir) / e['map'], mmap_mode='r', allow_pickle=False) for e in entries]
    truth = []
    per_image = []
    for row, entry, score in zip(rows, entries, scores):
        if score.shape != tuple(row['shape'][:2]):
            raise ValueError('Prediction grid differs from frozen native grid')
        gt = raw_truth(data_root, row, score.shape)
        valid = valid_height_mask(_read_height(checked_path(data_root, row))) > 0
        truth.append(gt)
        per_image.append(dict(path=row['path'], label=row['label'], image_score=entry['image_score'],
            normal_fpr=float(np.mean(score[valid] > calibration['threshold'])) if not row['label'] else None,
            pro=region_scores(gt, score, calibration['threshold']), gt_outside_valid=int((gt & ~valid).sum())))
    value = metrics.exact_metrics(truth, scores)
    value['image_auroc'] = float(roc_auc_score([r['label'] for r in rows], [e['image_score'] for e in entries]))
    return dict(metrics=value, per_image=per_image, calibration=calibration, domain='native full-frame GT')
