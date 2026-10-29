"""Official 3D-ADS prediction bridge, with native-domain output validation.

Instantiate methods only in an explicitly approved experiment process; the
official constructor can download weights and select CUDA automatically.
"""
from pathlib import Path
import subprocess
import numpy as np

COMMIT='612eb7b3ef873212461a836861c480eece7fd6e3'
VENDOR=Path(__file__).resolve().parent/'vendor/3D-ADS'

def verify_vendor():
    head=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if head != COMMIT or dirty: raise RuntimeError('Official baseline source drift')
    return head

def native_map(prediction, shape):
    import torch
    import torch.nn.functional as F
    array=np.asarray(prediction,np.float32)
    if array.ndim != 2 or not np.isfinite(array).all(): raise ValueError('Invalid baseline prediction')
    return F.interpolate(torch.from_numpy(array)[None,None],size=tuple(shape),mode='bilinear',align_corners=False)[0,0].numpy()

def capture_prediction(method, sample, shape):
    """Capture the official score without retaining dataset-sized Python lists.

    Placeholder GT is used only because upstream predict requires a mask;
    it must never enter evaluation. Evaluation loads native real GT separately.
    """
    import torch
    fields=('image_preds','image_labels','pixel_preds','pixel_labels','predictions','gts')
    for field in fields: setattr(method,field,[])
    method.predict(sample,torch.zeros((1,224,224)),0)
    if len(method.predictions)!=1 or len(method.image_preds)!=1:
        raise RuntimeError('Unexpected official prediction contract')
    result=native_map(method.predictions[0],shape)
    image_score=float(method.image_preds[0])
    if not np.isfinite(image_score): raise ValueError('Invalid image score')
    for field in fields: setattr(method,field,[])
    return result,image_score

def check_dependencies():
    import importlib.util
    return {name:importlib.util.find_spec(name) is not None for name in ('open3d','timm','kornia','torchvision','skimage','tifffile')}

if __name__=='__main__':
    import json
    print(json.dumps(dict(commit=verify_vendor(),dependencies=check_dependencies(),status='ADAPTER_PRIMITIVES_ONLY_NOT_RELEASED'),indent=2))
