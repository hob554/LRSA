"""Explicit single-unit reproduction; imports and --help never run experiments."""
import argparse
import os
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--weights-root', type=Path, default=Path('weights'))
    p.add_argument('--output-root', type=Path, default=Path('outputs'))
    p.add_argument('--category', required=True, choices=['bagel','cable_gland','carrot','cookie','dowel','foam','peach','potato','rope','tire'])
    p.add_argument('--system', choices=['lrsa_q16','global_sdpa','swin_t'], default='lrsa_q16')
    p.add_argument('--view', choices=['G640','L640','GL640','G1280'], default='L640')
    p.add_argument('--seed', type=int, choices=[42,7,123], default=42)
    p.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    return p


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import sys
    import numpy as np
    import torch
    from experiment.runtime import (ROOT, DIMS, read, write, sha, configure, records,
        checked_path, _read_height, fit_geometry_stats, make_detector, audit, build_bank, calibrate, evaluate)
    if args.system != 'lrsa_q16' and args.view not in ('G640', 'L640'):
        raise ValueError('GL640 and G1280 were registered for LRSA only')
    configure()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; install the required PyTorch CUDA build')
    manifest = read(ROOT / 'configs/dataset_manifest.json')
    split = {s: records(args.category, s, manifest) for s in ('train','validation','test')}
    for rows in split.values():
        for row in rows:
            checked_path(args.data_root, row)  # bind each XYZ before inference
    out = args.output_root / args.category / args.system / args.view / str(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'RUN.json', dict(category=args.category, system=args.system, view=args.view, seed=args.seed,
        device=args.device, python=sys.version, torch=torch.__version__, numpy=np.__version__,
        dataset_manifest_sha256=sha(ROOT / 'configs/dataset_manifest.json'),
        qualification='Portable reproduction; original published tables are preserved separately'))
    stats = fit_geometry_stats((_read_height(checked_path(args.data_root, r)) for r in split['train']), 'hgc')
    write(out / 'stats.json', stats.to_dict())
    detector = make_detector(args.system, args.weights_root, stats, args.device)
    branches = ['G640','L640'] if args.view == 'GL640' else [args.view]
    capacity = 10000 if args.view == 'GL640' else 20000
    kernel = audit(detector, args.system, _read_height(checked_path(args.data_root, split['train'][0])), branches[0])
    write(out / 'kernel_audit.json', kernel)
    banks = []
    for branch in branches:
        print('Building bank', args.category, args.system, branch, args.seed, flush=True)
        bank, selected, counts = build_bank(detector, split['train'], args.data_root, branch, capacity, args.seed, DIMS[args.system])
        np.save(out / ('memory_' + branch + '.npy'), bank, allow_pickle=False)
        np.save(out / ('indices_' + branch + '.npy'), selected, allow_pickle=False)
        write(out / ('candidate_counts_' + branch + '.json'), counts)
        banks.append(torch.from_numpy(bank).to(args.device))
    calibration = calibrate(detector, split['validation'], args.data_root, branches, banks)
    write(out / 'calibration.json', calibration)
    maps = out / 'maps'
    maps.mkdir()
    entries = []
    for i, row in enumerate(split['test']):
        height = _read_height(checked_path(args.data_root, row))
        score, valid = detector.fused(height, branches, banks, calibration['scales'])
        score = np.asarray(score, np.float32)
        score[~valid] = 0
        if score.shape != height.shape or not np.isfinite(score).all():
            raise ValueError('Invalid native anomaly map')
        name = '%05d.npy' % i
        np.save(maps / name, score, allow_pickle=False)
        entries.append(dict(path=row['path'], map=name, sha256=sha(maps / name), image_score=float(score[valid].max())))
    write(maps / 'INDEX.json', entries)
    report = evaluate(args.data_root, split['test'], entries, maps, calibration)
    write(out / 'metrics.json', report)
    print(report['metrics'], flush=True)


if __name__ == '__main__':
    run(parser().parse_args())
