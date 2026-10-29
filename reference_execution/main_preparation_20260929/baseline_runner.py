"""Pinned official raw-input FPFH/Depth iNet with native evaluation export."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(HERE/'baseline_cache')
import sys
import argparse
import json
import numpy as np
import torch
import tifffile
from PIL import Image
import execution as e
from external_adapter import verify_vendor,VENDOR,capture_prediction

def method_for(name,seed):
    verify_vendor()
    sys.path.insert(0,str(VENDOR))
    from feature_extractors.fpfh_features import FPFHFeatures
    from feature_extractors.depth_inet_features import DepthInetFeatures
    from utils.utils import set_seeds
    method={'FPFH':FPFHFeatures,'Depth_iNet':DepthInetFeatures}[name]()
    # Upstream constructor resets seed to zero; reset after construction so
    # stochastic coreset projection follows the registered experiment seed.
    set_seeds(seed)
    return method

def sample(row):
    sys.path.insert(0,str(VENDOR))
    from utils.mvtec3d_util import resize_organized_pc
    xyz=tifffile.imread(e.checked_path(e.DATA,row['files']['xyz']))
    depth=np.repeat(xyz[...,2:3],3,axis=2)
    # Neither selected method consumes RGB; no fabricated input enters either
    # feature extractor. Position zero is intentionally None.
    return (None,resize_organized_pc(xyz).unsqueeze(0),resize_organized_pc(depth).unsqueeze(0)),xyz[...,2]

def run(method_name,category,seed,retry=False):
    p=e.require_authorization('formal',role='baseline')
    if e.environment()!=p.get('baseline_environment'): raise RuntimeError('Use the registered isolated baseline interpreter')
    if category not in p['matrix']['categories'] or seed not in p['matrix']['seeds']: raise ValueError('Unregistered unit')
    unit=e.STATE/'baselines'/method_name/category/str(seed)
    unit.mkdir(parents=True,exist_ok=True)
    if (unit/'SUCCESS.json').exists(): raise RuntimeError('Completed baseline is immutable')
    attempts=sorted(unit.glob('attempt-*'))
    if attempts and not retry: raise RuntimeError('Previous baseline attempt; explicit --retry required')
    root=unit/f'attempt-{len(attempts)+1:04d}'
    with (e.STATE/'WORKER_LOCK').open('x') as lock: lock.write(str(os.getpid()))
    try:
        root.mkdir(exist_ok=False)
        e.configure_gpu(); method=method_for(method_name,seed)
        with torch.inference_mode():
            for row in e.select_rows(p['records'],category,'train'):
                inputs,_=sample(row); method.add_sample_to_mem_bank(inputs)
            method.run_coreset()
            torch.save(method.patch_lib,root/'memory.pt')
            per_splits={}; arrays=[]; maxima=[]
            for split in ('validation','test'):
                dest=root/split; dest.mkdir()
                per=[]
                for index,row in enumerate(e.select_rows(p['records'],category,split)):
                    inputs,height=sample(row)
                    prediction,image_score=capture_prediction(method,inputs,height.shape)
                    valid=e.valid_height_mask(height)>0
                    if not valid.any(): raise ValueError('Empty evaluation domain')
                    prediction[~valid]=0
                    path=dest/f'{index:05d}.npy'; np.save(path,prediction)
                    item=dict(path=row['path'],map=path.name,sha256=e.sha(path),label=row['label'],image_score=image_score)
                    if split=='validation': arrays.append(prediction[valid]); maxima.append(image_score)
                    else:
                        gt=e.raw_truth(row,prediction.shape)
                        item.update(normal_fpr=float(np.mean(prediction[valid]>threshold)) if not row['label'] else None,
                            pro=e.region_scores(gt,prediction,threshold))
                    per.append(item)
                if split=='validation':
                    threshold,fpr=e.core.calibrate(arrays,p['settings']['pixel_fpr'])
                    arrays.clear()
                    image_threshold,image_fpr=e.core.calibrate([np.array([x],np.float32) for x in maxima],p['settings']['image_fpr'])
                    e.save(root/'calibration.json',dict(threshold=threshold,validation_fpr=fpr,image_threshold=image_threshold,validation_image_fpr=image_fpr))
                per_splits[split]=per; e.save(dest/'INDEX.json',per)
        rows=e.select_rows(p['records'],category,'test')
        e.guard_ram(sum(np.prod(r['shape'][:2]) for r in rows)*160)
        score=[np.load(root/'test'/entry['map'],mmap_mode='r') for entry in per_splits['test']]
        truths=[e.raw_truth(row,s.shape) for row,s in zip(rows,score)]
        metrics=e.metrics.exact_metrics(truths,score)
        metrics['image_auroc']=float(e.roc_auc_score([r['label'] for r in rows],[r['image_score'] for r in per_splits['test']]))
        e.save(root/'metrics.json',dict(metrics=metrics,per_image=per_splits['test'],memory_capacity=len(method.patch_lib),
            memory_dimensions=method.patch_lib.shape[1],modality='XYZ' if method_name=='FPFH' else 'depth',
            qualification='Official raw-input 224 pipeline; native score upsampling and common invalid zeroing; official 10 percent coreset, not matched 20k'))
        e.check(role='baseline')
        e.save(root/'RESULT.json',dict(status='PASS',protocol_sha256=e.sha(e.STATE/'PROTOCOL.json'),
            outputs={x.relative_to(root).as_posix():e.sha(x) for x in root.rglob('*') if x.is_file()}))
        e.save(unit/'SUCCESS.json',dict(attempt=root.name,sha256=e.sha(root/'RESULT.json')))
    except BaseException:
        import traceback
        e.save(root/'FAILURE.json',dict(status='FAIL',traceback=traceback.format_exc()))
        raise
    finally: (e.STATE/'WORKER_LOCK').unlink()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--method',choices=('FPFH','Depth_iNet'),required=True)
    parser.add_argument('--category',required=True); parser.add_argument('--seed',type=int,required=True); parser.add_argument('--retry',action='store_true')
    args=parser.parse_args(); run(args.method,args.category,args.seed,args.retry)
