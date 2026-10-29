"""Exact image-weighted AP for paired image bootstrap; no pixel independence."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score
from core import paired_bootstrap_indices


class ImageWeightedAP:
    """Sort once; bootstrap multiplicities repeat whole images, including ties."""
    def __init__(self,truths,scores):
        if not truths or len(truths)!=len(scores):
            raise ValueError('Truth/score image lists do not align')
        if any(t.shape!=s.shape for t,s in zip(truths,scores)):
            raise ValueError('GT shape mismatch')
        self.n=len(truths)
        y=np.concatenate([np.asarray(t,bool).ravel() for t in truths])
        values=np.concatenate([np.asarray(s,np.float32).ravel() for s in scores])
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite prediction')
        image=np.repeat(np.arange(self.n,dtype=np.int32),[t.size for t in truths])
        order=np.argsort(-values,kind='stable')
        ranked=values[order]
        self.ends=np.r_[np.flatnonzero(ranked[1:]!=ranked[:-1]),len(ranked)-1]
        self.truth=y[order]
        self.image=image[order]

    def evaluate(self,image_weights):
        iw=np.asarray(image_weights,np.int64)
        if iw.shape!=(self.n,) or np.any(iw<0):
            raise ValueError('Invalid whole-image weights')
        weight=iw[self.image]
        tp=np.cumsum(weight*self.truth,dtype=np.int64)[self.ends]
        total=np.cumsum(weight,dtype=np.int64)[self.ends]
        if not len(tp) or tp[-1]==0 or total[-1]==tp[-1]:
            return float('nan')
        precision=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0)
        return float(np.sum(np.diff(np.r_[0,tp])/tp[-1]*precision))


def weighted_finite_mean(values,weights):
    x=np.array([np.nan if v is None else v for v in values],float)
    w=np.asarray(weights,float)
    good=np.isfinite(x)&(w>0)
    return float(np.average(x[good],weights=w[good])) if good.any() else float('nan')


def scalar_metrics(per_image,weights):
    labels=np.array([r['label'] for r in per_image],bool)
    image_scores=np.array([r['image_score'] for r in per_image],float)
    w=np.asarray(weights)
    image_auc=float(roc_auc_score(labels,image_scores,sample_weight=w)) if (w[labels].sum()>0 and w[~labels].sum()>0) else float('nan')
    return dict(image_auroc=image_auc,
        normal_fpr=weighted_finite_mean([r['normal_fpr'] for r in per_image],w),
        small_pro=weighted_finite_mean([r['pro']['small'] for r in per_image],w),
        non_small_pro=weighted_finite_mean([r['pro']['non_small'] for r in per_image],w))


def paired_category_bootstrap(truths,score_map,per_image,labels,has_small,repeats=10000,seed=20260920,progress=None):
    """Mappings keyed (arm, memory_seed); every key gets the SAME image weights.

    Returns per-key observed metrics and replicate arrays; caller combines fixed
    categories and seeds BEFORE taking intervals. Undefined repeats stay NaN.
    Sorting caches can be large: caller must qualify RAM on a resource pilot.
    """
    keys=sorted(score_map)
    if set(keys)!=set(per_image):
        raise ValueError('Score and per-image keys differ')
    n=len(truths)
    for key in keys:
        if len(per_image[key])!=n or len(score_map[key])!=n:
            raise ValueError('Incomplete paired predictions')
        if [r['label'] for r in per_image[key]]!=list(labels):
            raise ValueError('Pairing labels differ')
    paths=[[r['path'] for r in per_image[key]] for key in keys]
    if any(p!=paths[0] for p in paths[1:]):
        raise ValueError('Pairing paths differ')
    ranks={key:ImageWeightedAP(truths,score_map[key]) for key in keys}
    def evaluate(key,weights):
        return dict(pixel_ap=ranks[key].evaluate(weights),**scalar_metrics(per_image[key],weights))
    observed={key:evaluate(key,np.ones(n,dtype=int)) for key in keys}
    samples={key:{metric:np.empty(repeats) for metric in observed[key]} for key in keys}
    for b,index in enumerate(paired_bootstrap_indices(labels,has_small,repeats,seed)):
        weight=np.bincount(index,minlength=n)
        for key in keys:
            for metric,value in evaluate(key,weight).items():
                samples[key][metric][b]=value
        if progress and (b+1)%100==0: progress(b+1,repeats)
    return observed,samples


def interval(samples):
    a=np.asarray(samples,float)
    invalid=int((~np.isfinite(a)).sum())
    if invalid or not len(a):
        return dict(status='INCONCLUSIVE',invalid_repeats=invalid,low=None,high=None)
    lo,hi=np.percentile(a,[2.5,97.5],method='linear')
    return dict(status='COMPUTED_CONDITIONAL',invalid_repeats=0,low=float(lo),high=float(hi))


def matched_timing_ratio(global_p50,gl_p50):
    g=np.asarray(global_p50,float); f=np.asarray(gl_p50,float)
    if g.shape!=(6,3) or f.shape!=g.shape or not np.isfinite(g).all() or not np.isfinite(f).all() or np.any(g<=0) or np.any(f<=0):
        raise ValueError('Six complete matched process blocks x three categories required')
    ratios=g.mean(axis=1)/f.mean(axis=1)
    rng=np.random.default_rng(20260920)
    ci=interval(ratios[rng.integers(0,6,size=(10000,6))].mean(axis=1))
    estimate=float(ratios.mean())
    supported=ci['low']>=.90 and ci['high']<=1.10 and .90<=estimate<=1.10
    state='MATCHED_FORMAL' if supported else ('VIOLATED' if ci['high']<.90 or ci['low']>1.10 else 'INCONCLUSIVE')
    return dict(ratio=estimate,process_ratios=ratios.tolist(),interval=ci,state=state)
