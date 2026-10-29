"""One independent timing process block over the six original configurations."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--weights-root', type=Path, default=Path('weights'))
    p.add_argument('--output-root', type=Path, default=Path('outputs'))
    p.add_argument('--category', required=True)
    p.add_argument('--block', type=int, choices=range(6), required=True)
    args = p.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import time
    import numpy as np
    import torch
    from experiment.runtime import (DIMS, configure, records, checked_path, _read_height,
        read, write, sha, make_detector, audit)
    from lrformer_ad.data.geometry import GeometryStats
    configure()
    rows = records(args.category, 'test')
    warm = records(args.category, 'validation')[:3]
    combinations = [(s, v) for s in DIMS for v in ('G640','L640')]
    combinations = combinations[args.block:] + combinations[:args.block]
    target = args.output_root / 'timing' / args.category / str(args.block)
    target.mkdir(parents=True, exist_ok=False)
    result = []
    for system, view in combinations:
        folder = args.output_root / args.category / system / view / '42'
        run = read(folder / 'RUN.json')
        if (run['category'],run['system'],run['view'],run['seed']) != (args.category,system,view,42):
            raise ValueError('Unit identity mismatch')
        stats = GeometryStats.from_dict(read(folder / 'stats.json'))
        det = make_detector(system, args.weights_root, stats, 'cuda')
        array = np.load(folder / ('memory_' + view + '.npy'), allow_pickle=False)
        if array.shape != (20000,DIMS[system]) or array.dtype != np.float32:
            raise ValueError('Invalid bank contract')
        bank = torch.from_numpy(array).to('cuda')
        cal = read(folder / 'calibration.json')
        kernel = audit(det, system, _read_height(checked_path(args.data_root,warm[0])), view)
        write(target / ('kernel_' + system + '_' + view + '.json'),kernel)
        for i in range(10):
            height = _read_height(checked_path(args.data_root,warm[i % len(warm)]))
            det.fused(height,[view],[bank],cal['scales'])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for row in rows:
            start = time.perf_counter()
            height = _read_height(checked_path(args.data_root,row))
            io = time.perf_counter() - start
            first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            first.record()
            det.fused(height,[view],[bank],cal['scales'])
            last.record()
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            samples.append(dict(path=row['path'],wall_seconds=elapsed,
                io_seconds=io,cuda_interval_ms=first.elapsed_time(last),work=dict(det.work)))
        seconds = [r['wall_seconds'] for r in samples]
        result.append(dict(system=system,view=view,seed=42,category=args.category,block=args.block,
            p50_seconds=float(np.percentile(seconds,50)),p95_seconds=float(np.percentile(seconds,95)),
            throughput_images_per_second=len(seconds)/sum(seconds),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            memory_bytes=bank.numel()*bank.element_size(),memory_sha256=sha(folder / ('memory_' + view + '.npy')),
            parameter_count=sum(x.numel() for x in det.model.parameters()),samples=samples))
        del det, bank
        torch.cuda.empty_cache()
    write(target / 'timing.json',dict(category=args.category,block=args.block,order=combinations,
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__,records=result,
        scope='Decoded XYZ to calibrated native anomaly map; I/O, loading, warmup and GT metrics excluded'))


if __name__ == '__main__':
    main()
