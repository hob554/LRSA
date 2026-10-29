import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment import core,metrics,runtime
import summarize

@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('CPU release tests must not initialize CUDA or download')
    monkeypatch.setattr(torch.cuda,'_lazy_init',forbidden)
    monkeypatch.setattr(torch.hub,'download_url_to_file',forbidden)
    torch.set_num_threads(4)

def test_frozen_exact_metrics_against_sklearn():
    assert metrics.selftest()['status']=='PASS'

def test_equal_image_calibration_and_ties():
    arrays=[np.zeros(100,dtype=np.float32),np.ones(1,dtype=np.float32)]
    assert core.equal_image_quantile(arrays,.5)==0
    assert core.equal_image_quantile(arrays,.75)==1
    threshold,fpr=core.calibrate([np.array([0,0,1,2],np.float32),np.array([0,1],np.float32)],.25)
    assert threshold==1 and fpr==.125

@pytest.mark.parametrize('shape',[(800,800),(720,1000),(480,320),(640,640)])
def test_native_tiling_complete_coverage(shape):
    coverage=np.zeros(shape,np.int32)
    for v in core.views(shape,'L640'):
        coverage[v.y:v.y+v.real_height,v.x:v.x+v.real_width]+=1
    assert coverage.min()>=1
    assert core.starts(800,640,640)==[0,160]

def test_padding_mask_and_owner_uniqueness():
    shape=(480,320)
    view=core.views(shape,'L640')[0]
    image,mask=core.view_arrays(np.ones((3,)+shape,np.float32),np.ones(shape,bool),'L640',view)
    assert image.shape==(3,640,640) and mask.sum()==480*320
    assert not image[:,480:,:].any() and not mask[:,320:].any()
    valid=np.ones((800,800),bool)
    layout,owners=core.owners(valid,'L640',grids=[(80,80)]*4)
    keys=[]
    for k,flat in owners:
        row,col=divmod(flat,80)
        keys.append((int((layout[k].y+row*8+4)//8),int((layout[k].x+col*8+4)//8)))
    assert len(keys)==len(set(keys))==10000

def test_raw_native_gt_component_sizes():
    gt=np.zeros((100,100),bool);gt[1:3,1:3]=True
    result=runtime.region_scores(gt,gt.astype(np.float32),.5)
    assert result['small']==1 and result['non_small'] is None

def test_manifest_splits_and_relative_paths():
    manifest=runtime.read(ROOT/'configs/dataset_manifest.json')
    rows=manifest['records']
    assert len(rows)==4147 and len({r['path'] for r in rows})==4147
    assert [sum(r['split']==s for r in rows) for s in ('train','validation','test')]==[2656,294,1197]
    for r in rows:
        assert not Path(r['path']).is_absolute()
        assert len(r['files']['xyz']['sha256'])==64
        if r['split']!='test': assert r['label']==0 and r['defect']=='good'

def test_hash_and_path_boundary(tmp_path):
    file=tmp_path/'x';file.write_bytes(b'abc')
    row={'files':{'xyz':{'path':'x','sha256':hashlib.sha256(b'abc').hexdigest()}}}
    assert runtime.checked_path(tmp_path,row)==file
    file.write_bytes(b'abd')
    with pytest.raises(ValueError,match='checksum'):runtime.checked_path(tmp_path,row)
    row['files']['xyz']['path']='../outside'
    with pytest.raises(ValueError,match='escapes'):runtime.checked_path(tmp_path,row)

def test_shared_bank_indices_across_dimensions(monkeypatch):
    class Detector:
        def __init__(self,dimension):self.dimension=dimension
        def candidate_layout(self,height,branch):return (([],[(0,0),(0,1)]),[(1,2)])
        def candidates(self,height,branch):
            return np.repeat(np.array([[height*2],[height*2+1]],np.float32),self.dimension,axis=1),None
    rows=[{'path':str(i),'split':'train','label':0} for i in range(2)]
    monkeypatch.setattr(runtime,'checked_path',lambda root,row: int(row['path']))
    monkeypatch.setattr(runtime,'_read_height',lambda value:value)
    a,ia,ca=runtime.build_bank(Detector(384),rows,None,'L640',3,42,384)
    b,ib,cb=runtime.build_bank(Detector(672),rows,None,'L640',3,42,672)
    assert np.array_equal(ia,ib) and ca==cb==[2,2]
    assert np.array_equal(a[:,0],b[:,0]) and a.shape==(3,384) and b.shape==(3,672)
    with pytest.raises(ValueError,match='normal training'):
        runtime.build_bank(None,[{'split':'test','label':1}],None,'L640',3,42,384)

def test_checkpoint_tamper_rejected_before_loading(tmp_path):
    (tmp_path/'lrformer_tiny.pth').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='Checkpoint checksum'):
        runtime.make_detector('lrsa_q16',tmp_path,None,'cpu')

@pytest.mark.parametrize('system',['lrsa_q16','global_sdpa','swin_t'])
def test_offline_pretrained_backbone_contract(monkeypatch,system):
    paths={'lrformer_tiny':os.environ.get('GH_RELEASE_LRFORMER_WEIGHT'), 'swin_t':os.environ.get('GH_RELEASE_SWIN_WEIGHT')}
    cfg=runtime.read(ROOT/'configs/experiment.json')
    for key,entry in cfg['weights'].items():
        candidate=Path(paths[key]) if paths[key] else ROOT/'weights'/entry['filename']
        entry['filename']=str(candidate)
    key='swin_t' if system=='swin_t' else 'lrformer_tiny'
    if not Path(cfg['weights'][key]['filename']).is_file():pytest.skip('Separately obtained checkpoint not present')
    monkeypatch.setattr(runtime,'read',lambda path:cfg)
    detector=runtime.make_detector(system,ROOT/'weights',None,'cpu')
    model=detector.model
    model.train(True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with torch.inference_mode():output=model(torch.zeros(1,3,64,64))
    assert output.shape==(1,runtime.DIMS[system],8,8) and torch.isfinite(output).all()
    if system!='global_sdpa':
        with torch.inference_mode():output=model(torch.zeros(1,3,640,640))
        assert output.shape==(1,runtime.DIMS[system],80,80)

def test_original_result_matrix_and_aggregation():
    assert summarize.validate()=={'accuracy_units':180,'timing_records':360,'status':'PASS'}

@pytest.mark.parametrize('script',['run.py','baseline.py','timing.py'])
def test_help_needs_no_data_weights_or_cuda(script,tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/script),'--help'],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode==0 and 'usage:' in result.stdout
    assert not list(tmp_path.iterdir())


def test_four_view_and_external_receipt_exports():
    for name,summary,key,n in [('lrsa_four_view_by_unit.csv','lrsa_view_comparison.csv','view',120),('external_baselines_by_unit.csv','external_baselines.csv','method',60)]:
        detail=summarize.rows('detail/'+name)
        assert len(detail)==n
        keys=[(r['category'],r[key],r['seed']) for r in detail]
        assert len(set(keys))==n
        for row in summarize.rows(summary):
            group=[r for r in detail if r[key]==row[key]]
            for metric in ('pixel_ap','pixel_auroc','aupro_30','image_auroc'):
                assert abs(sum(float(r[metric]) for r in group)/len(group)*100-float(row[metric+'_percent']))<1e-10


def test_native_evaluation_retains_gt_outside_valid(monkeypatch,tmp_path):
    from PIL import Image
    height=np.ones((8,9),np.float32);height[1,1]=0
    gt=np.zeros((8,9),bool);gt[1:3,1:3]=True
    Image.fromarray(gt.astype(np.uint8)*255).save(tmp_path/'gt.png')
    (tmp_path/'xyz').write_bytes(b'synthetic XYZ represented by patched height reader')
    xyz={'path':'xyz','sha256':runtime.sha(tmp_path/'xyz')}
    gtfile={'path':'gt.png','sha256':runtime.sha(tmp_path/'gt.png')}
    rows=[{'path':'normal','label':0,'shape':[8,9,3],'files':{'xyz':xyz}}, {'path':'anomaly','label':1,'shape':[8,9,3],'files':{'xyz':xyz,'gt':gtfile}}]
    score=gt.astype(np.float32);score[1,1]=0
    np.save(tmp_path/'0.npy',np.zeros((8,9),np.float32));np.save(tmp_path/'1.npy',score)
    entries=[{'path':'normal','map':'0.npy','image_score':0.}, {'path':'anomaly','map':'1.npy','image_score':1.}]
    monkeypatch.setattr(runtime,'_read_height',lambda path:height)
    cal={'threshold':.5,'image_threshold':.5}
    result=runtime.evaluate(tmp_path,rows,entries,tmp_path,cal)
    assert result['per_image'][1]['gt_outside_valid']==1
    assert result['metrics']['image_auroc']==1
    assert result['metrics']['pixel_ap']<1
    with pytest.raises(ValueError,match='pairing'):
        runtime.evaluate(tmp_path,rows,entries[::-1],tmp_path,cal)
