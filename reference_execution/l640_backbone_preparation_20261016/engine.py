"""Registered manual-run workers. Importing this module never starts an experiment."""
from __future__ import annotations
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
import torch

from common import (ROOT, STATE, GIB, DIMS, STAGES, read, write, sha, inside, load_protocol,
    load_shared, get_unit, records, checked_data, reference, result, receipt_path, completed,
    gpu_check, guard_ram, metric_ram, now, check_preparation, categories, pid_alive)
from models import detector, configure_runtime, audit_fused
from lrformer_ad.data.datasets import _read_height
from lrformer_ad.data.geometry import GeometryStats
from lrformer_ad.data.preprocess import valid_height_mask


def geometry(p, unit):
    path = reference(p, unit, 'stats')
    return GeometryStats.from_dict(read(path/'stats.json'))


def new_detector(p, unit):
    return detector(unit['system'], p['weights'], geometry(p, unit), device='cuda')


def memory(p, unit):
    folder = result(p, unit, 'bank')
    array = np.load(folder/'memory.npy', allow_pickle=False)
    if array.shape != (20000, DIMS[unit['system']]) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise RuntimeError('Memory size/precision/content changed')
    return torch.from_numpy(array).to('cuda')


def audit_first_view(p, unit, det, rows, out):
    core, _, _ = load_shared()
    height = _read_height(checked_data(rows[0], 'xyz'))
    encoded, valid = det.encode(height)
    view = core.views(valid.shape, unit['view'])[0]
    image, _ = core.view_arrays(encoded, valid, unit['view'], view)
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None].to('cuda')
    audit = audit_fused(det, unit['system'], tensor)
    write(out/'kernel_audit.json', dict(system=unit['system'], audit=audit,
          expected_shape=[1,DIMS[unit['system']],80,80], precision='float32', tf32=False))


def build_bank(p, unit, out):
    rows = records(p, unit['category'], 'train')
    anchor_unit = dict(unit, id=unit['category']+'/lrsa_q16/'+unit['view']+'/'+str(unit['seed']))
    base = reference(p, anchor_unit, 'bank')
    counts = read(base/'candidate_counts.json')
    indices = np.load(base/'indices.npy', allow_pickle=False)
    if len(counts) != len(rows) or indices.shape != (20000,) or indices.dtype != np.int64:
        raise RuntimeError('Registered normal sampling reference invalid')
    total = sum(counts)
    chosen = torch.randperm(total, generator=torch.Generator().manual_seed(unit['seed']))[:20000].numpy()
    if not np.array_equal(chosen, indices):
        raise RuntimeError('Shared random patch indices changed')
    det = new_detector(p, unit)
    audit_first_view(p, unit, det, rows, out)
    bank = np.empty((20000, DIMS[unit['system']]), np.float32)
    offset = 0
    for number, (row, count) in enumerate(zip(rows, counts)):
        positions = np.flatnonzero((indices >= offset) & (indices < offset+count))
        if len(positions):
            features, _ = det.candidates(_read_height(checked_data(row, 'xyz')), unit['view'])
            if features.shape != (count, DIMS[unit['system']]):
                raise RuntimeError('Actual candidate count differs across backbones')
            bank[positions] = features[indices[positions]-offset]
        offset += count
        if (number+1) % 25 == 0:
            print('bank', unit['id'], number+1, len(rows), flush=True)
    if not np.isfinite(bank).all():
        raise RuntimeError('Nonfinite memory')
    np.save(out/'memory.npy', bank, allow_pickle=False)
    np.save(out/'indices.npy', indices, allow_pickle=False)
    write(out/'candidate_counts.json', counts)
    write(out/'bank_contract.json', dict(dimension=DIMS[unit['system']], capacity=20000,
          bytes=bank.nbytes, source_indices_sha256=sha(base/'indices.npy'),
          sampling='Exact shared normal spatial indices from the hash-bound LRSA anchor'))


def score_rows(det, rows, view, bank, scales, output):
    output.mkdir(parents=True, exist_ok=False)
    index = []
    for number, row in enumerate(rows):
        height = _read_height(checked_data(row, 'xyz'))
        score, valid = det.fused(height, [view], [bank], scales)
        if score.shape != height.shape or not valid.any() or not np.isfinite(score).all():
            raise RuntimeError('Native full-frame score contract failed')
        score = np.asarray(score, np.float32); score[~valid] = 0
        file = output/('%05d.npy' % number)
        np.save(file, score, allow_pickle=False)
        index.append(dict(path=row['path'], map=file.name, sha256=sha(file),
                          image_score=float(score[valid].max()), work=dict(det.work)))
    write(output/'INDEX.json', index)
    return index


def calibrate(p, unit, out):
    core, _, _ = load_shared()
    det = new_detector(p, unit); bank = memory(p, unit)
    rows = records(p, unit['category'], 'validation')
    audit_first_view(p, unit, det, rows, out)
    arrays = []
    for row in rows:
        score, valid, _ = det.score(_read_height(checked_data(row, 'xyz')), unit['view'], bank)
        arrays.append(score[valid])
    scales = [core.fit_scale(arrays)]
    del arrays
    index = score_rows(det, rows, unit['view'], bank, scales, out/'maps')
    arrays = []; maxima = []
    for row, entry in zip(rows, index):
        height = _read_height(checked_data(row, 'xyz'))
        score = np.load(out/'maps'/entry['map'], allow_pickle=False)
        arrays.append(score[valid_height_mask(height)>0]); maxima.append(entry['image_score'])
    threshold, fpr = core.calibrate(arrays, p['settings']['pixel_fpr'])
    image_threshold, image_fpr = core.calibrate([np.asarray([x], np.float32) for x in maxima], p['settings']['image_fpr'])
    write(out/'calibration.json', dict(scales=scales, threshold=threshold, validation_fpr=fpr,
          image_threshold=image_threshold, validation_image_fpr=image_fpr, paths=[r['path'] for r in rows]))


def predict(p, unit, out):
    det = new_detector(p, unit); bank = memory(p, unit)
    cal = read(result(p, unit, 'calibrate')/'calibration.json')
    rows = records(p, unit['category'], 'test')
    audit_first_view(p, unit, det, rows, out)  # only XYZ, never GT, before scoring
    score_rows(det, rows, unit['view'], bank, cal['scales'], out/'maps')


def raw_truth(row, shape):
    if row['label']:
        with Image.open(checked_data(row, 'gt')) as im:
            truth = np.asarray(im.convert('L')) > 0
        if truth.shape != tuple(shape):
            raise RuntimeError('Native GT/score shape mismatch')
        return truth
    return np.zeros(shape, bool)


def region_scores(truth, score, threshold, settings):
    labels, n = ndimage.label(truth, structure=np.ones((3,3)))
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    hits = np.bincount(labels[score>threshold], minlength=n+1)
    groups = {k:[] for k in ('small','medium','large','non_small')}
    for i in range(1,n+1):
        fraction = sizes[i]/truth.size
        name = 'small' if fraction<=settings['small_fraction'] else ('medium' if fraction<=settings['medium_fraction'] else 'large')
        value = float(hits[i]/sizes[i]); groups[name].append(value)
        if name != 'small':
            groups['non_small'].append(value)
    return {k:float(np.mean(v)) if v else None for k,v in groups.items()}


def predictions(p, unit):
    folder = result(p, unit, 'score-test')
    rows = records(p, unit['category'], 'test'); index = read(folder/'maps/INDEX.json')
    if [r['path'] for r in rows] != [r['path'] for r in index]:
        raise RuntimeError('Test image pairing changed')
    scores = [np.load(inside(folder/'maps', e['map']), mmap_mode='r', allow_pickle=False) for e in index]
    if any(s.shape != tuple(r['shape'][:2]) for s,r in zip(scores, rows)):
        raise RuntimeError('Native prediction size changed')
    return rows, index, scores


def report(p, unit, out):
    _, metrics, _ = load_shared()
    guard_ram(metric_ram(p, [unit['category']]))
    rows, index, scores = predictions(p, unit)
    cal = read(result(p, unit, 'calibrate')/'calibration.json')
    truth = []; per = []
    for row, entry, score in zip(rows,index,scores):
        gt = raw_truth(row, score.shape); truth.append(gt)
        valid = valid_height_mask(_read_height(checked_data(row, 'xyz'))) > 0
        per.append(dict(path=row['path'], label=row['label'], image_score=entry['image_score'],
            normal_fpr=float(np.mean(score[valid]>cal['threshold'])) if not row['label'] else None,
            pro=region_scores(gt, score, cal['threshold'], p['settings']), gt_outside_valid=int((gt&~valid).sum())))
    value = metrics.exact_metrics(truth, scores)
    value['image_auroc'] = float(roc_auc_score([r['label'] for r in rows], [r['image_score'] for r in per]))
    write(out/'metrics.json', dict(metrics=value, per_image=per, calibration=cal, domain='native full-frame GT'))


def bootstrap(p, unit, out):
    _, _, analysis = load_shared()
    guard_ram(metric_ram(p, [unit['category']]))
    rows, index, scores = predictions(p, unit)
    report = read(result(p, unit, 'report')/'metrics.json')
    if [r['path'] for r in report['per_image']] != [r['path'] for r in rows]:
        raise RuntimeError('Bootstrap report pairing changed')
    truth = [raw_truth(r, s.shape) for r,s in zip(rows,scores)]
    labels = [r['label'] for r in rows]
    small = [r['pro']['small'] is not None for r in report['per_image']]
    cat_seed = int(np.random.SeedSequence(p['settings']['bootstrap_seed']).spawn(len(p['categories']))[
                   sorted(p['categories']).index(unit['category'])].generate_state(1)[0])
    key = (unit['view'], unit['seed'])
    observed, samples = analysis.paired_category_bootstrap(truth, {key:scores}, {key:report['per_image']}, labels, small,
        repeats=p['settings']['bootstrap_repeats'], seed=cat_seed,
        progress=lambda n,total: print('bootstrap', unit['id'], n, total, flush=True))
    if abs(observed[key]['pixel_ap']-report['metrics']['pixel_ap'])>1e-10:
        raise RuntimeError('Bootstrap AP disagrees with reference metric')
    np.savez_compressed(out/'samples.npz', **samples[key])
    write(out/'bootstrap.json', dict(category_seed=cat_seed, paths=[r['path'] for r in rows], labels=labels,
          has_small=small, observed={k:float(v) if np.isfinite(v) else None for k,v in observed[key].items()},
          repeats=p['settings']['bootstrap_repeats']))


def telemetry():
    try:
        return subprocess_telemetry()
    except (OSError, RuntimeError) as error:
        return dict(status='UNAVAILABLE', reason=str(error))


def subprocess_telemetry():
    import subprocess
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used',
                                   '--format=csv,noheader,nounits'], text=True).strip()
    return dict(status='RECORDED', fields='temperature_C,sm_clock_MHz,power_W,memory_used_MiB', values=raw)


def normal_profile(p, unit, out):
    det = new_detector(p, unit); bank = memory(p, unit)
    cal = read(result(p, unit, 'calibrate')/'calibration.json')
    rows = records(p, unit['category'], 'validation')[:3]
    audit_first_view(p, unit, det, rows, out)
    first = _read_height(checked_data(rows[0], 'xyz'))
    for _ in range(2):
        det.fused(first, [unit['view']], [bank], cal['scales'])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = []
    for row in rows:
        height = _read_height(checked_data(row, 'xyz'))
        torch.cuda.synchronize(); start = time.perf_counter()
        score, valid = det.fused(height, [unit['view']], [bank], cal['scales'])
        torch.cuda.synchronize(); times.append(time.perf_counter()-start)
        if score.shape != height.shape or not np.isfinite(score).all() or not valid.any():
            raise RuntimeError('Normal-only pilot native output failed')
    write(out/'normal_profile.json', dict(status='PASS', kind='NORMAL_ONLY_REAL_20K_BANK',
          unit_id=unit['id'], paths=[r['path'] for r in rows], seconds=times,
          memory_shape=list(bank.shape), memory_bytes=bank.numel()*bank.element_size(),
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          reads_test=False, reads_gt=False, accuracy_evidence=False))


def timing(p, job, out):
    category = job['category']; block = job['block']
    configurations = [(s,v) for s in p['systems'] for v in p['views']]
    shift = block % len(configurations)
    configurations = configurations[shift:] + configurations[:shift]
    rows = records(p, category, 'test')
    warm = records(p, category, 'validation')[:3]
    all_records = []
    for system,view in configurations:
        unit = get_unit(p, category+'/'+system+'/'+view+'/42')
        det = new_detector(p, unit); bank = memory(p, unit)
        cal = read(result(p, unit, 'calibrate')/'calibration.json')
        audit_first_view(p, unit, det, warm, out)
        # Keep each backbone's audit rather than overwrite the previous one.
        (out/'kernel_audit.json').rename(out/('kernel_'+system+'_'+view+'.json'))
        for i in range(p['timing']['warmup']):
            height = _read_height(checked_data(warm[i%len(warm)], 'xyz'))
            det.fused(height,[view],[bank],cal['scales'])
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        before = telemetry(); measured=[]
        for row in rows:
            start=time.perf_counter(); height=_read_height(checked_data(row,'xyz')); io=time.perf_counter()-start
            first=torch.cuda.Event(enable_timing=True); last=torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start=time.perf_counter()
            first.record()
            det.fused(height,[view],[bank],cal['scales'])
            last.record(); torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            measured.append(dict(path=row['path'],wall_seconds=elapsed,io_seconds=io,
                                 cuda_interval_ms=first.elapsed_time(last),work=dict(det.work)))
        seconds=[r['wall_seconds'] for r in measured]
        all_records.append(dict(system=system,view=view,seed=42,samples=measured,
            p50_seconds=float(np.percentile(seconds,50)),p95_seconds=float(np.percentile(seconds,95)),
            throughput_images_per_second=len(seconds)/sum(seconds),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            memory_bytes=bank.numel()*bank.element_size(),parameter_count=sum(x.numel() for x in det.model.parameters()),
            telemetry_before=before,telemetry_after=telemetry()))
        del det,bank; torch.cuda.empty_cache()
    write(out/'timing.json',dict(category=category,block=block,order=configurations,records=all_records,
          kind='MATCHED_ORIGINAL_IMAGE_GT_FREE_TIMING',test_gt_read=False,metric_evaluation=False,
          qualification='Independent process block; all registered test XYZ images; I/O and validation warmup excluded'))


DEPENDENCIES={'bank':[], 'calibrate':['bank'], 'score-test':['bank','calibrate'],
              'report':['score-test','calibrate'], 'bootstrap':['report','score-test'],
              'normal-profile':['bank','calibrate']}


def require_run(p, job, token):
    lock = read(STATE/'QUEUE_LOCK.json')
    if lock.get('token') != token or lock.get('protocol_sha256') != sha(STATE/'PROTOCOL.json') or not pid_alive(lock.get('pid')):
        raise RuntimeError('No active manual queue owns this worker')
    allowed = categories(p, lock['scope'])
    if job['category'] not in allowed:
        raise RuntimeError('Worker escapes manually approved category scope')
    auth_path=inside(STATE,lock['authorization'])
    if sha(auth_path)!=lock['authorization_sha256']:
        raise RuntimeError('Manual-run authorization binding changed')
    auth=read(auth_path)
    if auth.get('protocol_sha256')!=lock['protocol_sha256'] or auth.get('scope')!=lock['scope']:
        raise RuntimeError('Manual-run authorization scope changed')
    if auth.get('kind')!=lock.get('kind'):
        raise RuntimeError('Manual-run authorization kind changed')
    if auth.get('kind')=='NORMAL_PILOT':
        if job['operation'] not in ('bank','calibrate','normal-profile'):
            raise RuntimeError('Normal-only authorization cannot run test or metrics')
        unit=get_unit(p,job['unit_id'])
        if unit['seed']!=42:
            raise RuntimeError('Pilot has only registered seed42 normal cases')
    elif auth.get('kind')!='FORMAL':
        raise RuntimeError('Invalid authorization kind')


def worker(job_id, token, retry=False):
    p=load_protocol(); check_preparation(p)
    job=next((j for j in p['jobs'] if j['id']==job_id),None)
    if job is None:
        raise ValueError('Worker job not registered')
    require_run(p,job,token)
    unit=get_unit(p,job['unit_id']) if 'unit_id' in job else None
    dependencies={}
    if unit:
        for stage in DEPENDENCIES[job['operation']]:
            result(p,unit,stage)
            file=receipt_path(p,unit,stage)
            dependencies[str(file.relative_to(ROOT))]=sha(file)
    else:
        for system in p['systems']:
            for view in p['views']:
                other=get_unit(p,job['category']+'/'+system+'/'+view+'/42')
                for stage in ('bank','calibrate'):
                    result(p,other,stage)
                    file=receipt_path(p,other,stage); dependencies[str(file.relative_to(ROOT))]=sha(file)
    folder=inside(STATE/'jobs',job_id)
    if (folder/'SUCCESS.json').exists():
        from common import own_result
        own_result(p,job_id); return
    folder.mkdir(parents=True,exist_ok=True)
    attempts=sorted(folder.glob('attempt-*'))
    if attempts and not retry:
        raise RuntimeError('Preserved failed/incomplete attempt; diagnose and use --retry-job '+job_id)
    out=folder/('attempt-%04d' % (len(attempts)+1)); out.mkdir()
    start=time.perf_counter(); write(out/'START.json',dict(job=job,protocol_sha256=sha(STATE/'PROTOCOL.json'),created_at=now()))
    try:
        if job['operation'] in ('bank','calibrate','score-test','normal-profile','timing'):
            gpu_check(p); configure_runtime()
        operations={'bank':build_bank,'calibrate':calibrate,'score-test':predict,'report':report,
                    'bootstrap':bootstrap,'normal-profile':normal_profile}
        if job['operation']=='timing':
            timing(p,job,out)
        else:
            operations[job['operation']](p,unit,out)
        load_protocol(); require_run(p,job,token)
        outputs={f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()}
        write(out/'RESULT.json',dict(status='PASS',job_id=job_id,unit_id=unit['id'] if unit else None,
              stage=job['operation'],protocol_sha256=sha(STATE/'PROTOCOL.json'),dependencies=dependencies,
              outputs=outputs,seconds=time.perf_counter()-start,completed_at=now()))
        write(folder/'SUCCESS.json',dict(attempt=out.name,sha256=sha(out/'RESULT.json')))
    except BaseException as error:
        write(out/'FAILURE.json',dict(status='FAIL',job_id=job_id,error=str(error),traceback=traceback.format_exc(),
                                    seconds=time.perf_counter()-start,created_at=now()))
        raise
