"""Frozen D1 metric definitions: strict calibration, native GT, exact ranks."""
import numpy as np
from scipy import ndimage

def calibrate(sorted_valid_scores, limit=.01):
    # Distances are nonnegative float32. Search the ordered float32 bit lattice.
    assert sorted_valid_scores and all(len(a) and np.isfinite(a).all() and a[0]>=0 for a in sorted_valid_scores)
    def fpr(t):
        return float(np.mean([(len(a)-np.searchsorted(a,t,side='right'))/len(a) for a in sorted_valid_scores]))
    lo=0; hi=int(np.float32(max(a[-1] for a in sorted_valid_scores)).view(np.uint32))
    while lo<hi:
        mid=(lo+hi)//2
        t=np.uint32(mid).view(np.float32)
        if fpr(t)<=limit: hi=mid
        else: lo=mid+1
    threshold=np.uint32(lo).view(np.float32)
    assert fpr(threshold)<=limit
    if lo: assert fpr(np.uint32(lo-1).view(np.float32))>limit
    return float(threshold),fpr(threshold)

def region_pro(raw, valid, score, threshold):
    labels,n=ndimage.label(raw & valid,structure=np.ones((3,3)))
    sizes=np.bincount(labels.ravel(),minlength=n+1)
    detected=np.bincount(labels[score>threshold],minlength=n+1)
    result={k:[] for k in ('small','medium','large','non_small')}
    for r in range(1,n+1):
        ratio=sizes[r]/valid.sum()
        kind='small' if ratio<=.001 else ('medium' if ratio<=.01 else 'large')
        pro=float(detected[r]/sizes[r]); result[kind].append(pro)
        if kind!='small': result['non_small'].append(pro)
    return {k:float(np.mean(v)) if v else None for k,v in result.items()}

def exact_metrics(truths,scores):
    # Raw full-frame GT; zeroed invalid scores remain part of AP/AUPRO.
    truth=np.concatenate([x.ravel() for x in truths]).astype(bool)
    values=np.concatenate([x.ravel() for x in scores]).astype(np.float32)
    assert len(truth)==len(values) and np.isfinite(values).all()
    positive=int(truth.sum()); negative=len(truth)-positive
    assert positive and negative
    weights=np.zeros(len(values),np.float64); offset=0; regions=0
    for raw in truths:
        lab,n=ndimage.label(raw,structure=np.ones((3,3)))
        count=np.bincount(lab.ravel()); lookup=np.zeros(len(count),np.float64)
        lookup[1:]=1/count[1:]; weights[offset:offset+raw.size]=lookup[lab].ravel()
        offset+=raw.size; regions+=n
    order=np.argsort(values,kind='stable')[::-1]
    ordered=values[order]; ends=np.r_[np.flatnonzero(ordered[:-1]!=ordered[1:]),len(order)-1]
    tp=np.cumsum(truth[order],dtype=np.int64)[ends].astype(np.float64)
    fp=(ends+1)-tp
    pro=np.cumsum(weights[order],dtype=np.float64)[ends]/regions
    recall=tp/positive; fpr=fp/negative
    ap=float(np.sum(np.diff(np.r_[0.,recall]) * (tp/(ends+1))))
    roc=float(np.trapezoid(np.r_[0.,recall],np.r_[0.,fpr]))
    fx=np.r_[0.,fpr]; py=np.r_[0.,pro]
    right=np.searchsorted(fx,.3,side='right')
    x=fx[:right]; y=py[:right]
    if x[-1]<.3:
        boundary=np.interp(.3,fx[right-1:right+1],py[right-1:right+1])
        x=np.r_[x,.3]; y=np.r_[y,boundary]
    return {'pixel_ap':ap,'pixel_auroc':roc,'aupro_30':float(np.trapezoid(y,x)/.3)}

def selftest():
    from sklearn.metrics import average_precision_score,roc_auc_score
    arrays=[np.array([0.,0.,1.,2.],np.float32),np.array([0.,1.],np.float32)]
    t,f=calibrate(arrays,.25)
    assert t==1 and f==.125
    t,f=calibrate([np.array([0.,1.],np.float32)],.5)
    assert t==0 and f==.5
    rng=np.random.default_rng(42)
    masks=[rng.random((8,9))>.8 for _ in range(3)]
    scores=[rng.integers(0,4,(8,9)).astype(np.float32) for _ in range(3)]
    result=exact_metrics(masks,scores)
    y=np.concatenate([a.ravel() for a in masks]); s=np.concatenate([a.ravel() for a in scores])
    assert abs(result['pixel_ap']-average_precision_score(y,s))<1e-12
    assert abs(result['pixel_auroc']-roc_auc_score(y,s))<1e-12
    assert abs(exact_metrics(masks,[x.astype(np.float32) for x in masks])['aupro_30']-1)<1e-12
    raw=np.zeros((100,100),bool); raw[1:3,1:3]=True
    assert region_pro(raw,np.ones_like(raw),raw.astype(float),.5)['small']==1
    return {'status':'PASS','tests':['strict weighted calibration and ties','AP and AUROC against sklearn','perfect AUPRO','small component coverage']}
