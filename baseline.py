"""Portable wrapper for the pinned official 3D-ADS FPFH/Depth-iNet controls."""
import argparse
import os
from pathlib import Path

COMMIT = '612eb7b3ef873212461a836861c480eece7fd6e3'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--vendor',type=Path,default=Path('third_party/3D-ADS'))
    p.add_argument('--output-root',type=Path,default=Path('outputs'))
    p.add_argument('--category',required=True)
    p.add_argument('--method',choices=['FPFH','Depth_iNet'],required=True)
    p.add_argument('--seed',type=int,choices=[42,7,123],default=42)
    args = p.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import subprocess
    import sys
    import numpy as np
    import torch
    import tifffile
    import torch.nn.functional as F
    from experiment import core
    from experiment.runtime import records,checked_path,write,evaluate,configure,sha
    from lrformer_ad.data.preprocess import valid_height_mask
    vendor = args.vendor.resolve()
    head = subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(vendor),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if head != COMMIT or dirty:
        raise RuntimeError('Expected clean pinned 3D-ADS checkout at ' + COMMIT)
    configure()
    sys.path.insert(0,str(vendor))
    from feature_extractors.fpfh_features import FPFHFeatures
    from feature_extractors.depth_inet_features import DepthInetFeatures
    from utils.mvtec3d_util import resize_organized_pc
    from utils.utils import set_seeds
    method = {'FPFH':FPFHFeatures,'Depth_iNet':DepthInetFeatures}[args.method]()
    set_seeds(args.seed)  # upstream constructor resets its RNG to zero
    out = args.output_root / args.category / args.method / 'raw224' / str(args.seed)
    out.mkdir(parents=True,exist_ok=False)

    def sample(row):
        xyz = tifffile.imread(checked_path(args.data_root,row))
        depth = np.repeat(xyz[...,2:3],3,axis=2)
        return (None,resize_organized_pc(xyz).unsqueeze(0),resize_organized_pc(depth).unsqueeze(0)),xyz[...,2]

    def prediction(inputs,shape):
        fields = ('image_preds','image_labels','pixel_preds','pixel_labels','predictions','gts')
        for field in fields:
            setattr(method,field,[])
        method.predict(inputs,torch.zeros((1,224,224)),0)
        if len(method.predictions) != 1 or len(method.image_preds) != 1:
            raise ValueError('Unexpected upstream prediction structure')
        array = np.asarray(method.predictions[0],np.float32)
        score = F.interpolate(torch.from_numpy(array)[None,None],size=tuple(shape),mode='bilinear',align_corners=False)[0,0].numpy()
        image_score = float(method.image_preds[0])
        if not np.isfinite(score).all() or not np.isfinite(image_score):
            raise ValueError('Nonfinite upstream prediction')
        for field in fields:
            setattr(method,field,[])
        return score,image_score

    with torch.inference_mode():
        for row in records(args.category,'train'):
            inputs,_ = sample(row)
            method.add_sample_to_mem_bank(inputs)
        method.run_coreset()
        torch.save(method.patch_lib,out/'memory.pt')
        arrays, maxima = [], []
        for row in records(args.category,'validation'):
            inputs,height = sample(row)
            score,image_score = prediction(inputs,height.shape)
            valid = valid_height_mask(height)>0
            score[~valid]=0
            arrays.append(score[valid]);maxima.append(image_score)
        threshold,fpr = core.calibrate(arrays,.01)
        image_threshold,image_fpr = core.calibrate([np.asarray([s],np.float32) for s in maxima],.05)
        del arrays
        cal = dict(threshold=threshold,validation_fpr=fpr,image_threshold=image_threshold,validation_image_fpr=image_fpr)
        write(out/'calibration.json',cal)
        maps=out/'maps';maps.mkdir();entries=[]
        rows=records(args.category,'test')
        for i,row in enumerate(rows):
            inputs,height=sample(row)
            score,image_score=prediction(inputs,height.shape)
            score[valid_height_mask(height)<=0]=0
            name='%05d.npy'%i
            np.save(maps/name,score,allow_pickle=False)
            entries.append(dict(path=row['path'],map=name,sha256=sha(maps/name),image_score=image_score))
    write(maps/'INDEX.json',entries)
    result=evaluate(args.data_root,rows,entries,maps,cal)
    result.update(memory_capacity=len(method.patch_lib),memory_dimensions=int(method.patch_lib.shape[1]),
        vendor_commit=head,method=args.method,seed=args.seed,input_size=224,coreset_fraction=.1)
    write(out/'metrics.json',result)
    print(result['metrics'])


if __name__ == '__main__':
    main()
