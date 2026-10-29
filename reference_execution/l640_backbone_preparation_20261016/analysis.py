"""Complete-case, paired summaries; no model inference or post-hoc metric selection."""
from __future__ import annotations
import csv
import io
from pathlib import Path
import numpy as np
from common import (ROOT,STATE,read,write,sha,now,categories,units,get_unit,result,own_result,load_shared)


def interval(values,level=.95):
    values=np.asarray(values,float)
    if not len(values) or not np.isfinite(values).all():
        return dict(status='UNDEFINED',low=None,high=None,invalid=int((~np.isfinite(values)).sum()))
    lo,hi=np.quantile(values,[(1-level)/2,(1+level)/2])
    return dict(status='CONDITIONAL_FIXED_CATEGORIES',level=level,low=float(lo),high=float(hi))


def finite_mean(values):
    values=[x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


def write_csv(path,rows):
    stream=io.StringIO(newline=''); writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(stream.getvalue(),encoding='utf-8-sig')


def report_values(record):
    result=dict(record['metrics']); per=record['per_image']; cal=record['calibration']
    result['normal_fpr']=finite_mean([r['normal_fpr'] for r in per])
    for group in ('small','medium','large','non_small'):
        result[group+'_pro']=finite_mean([r['pro'][group] for r in per])
        result[group+'_images']=sum(r['pro'][group] is not None for r in per)
    normals=[r for r in per if not r['label']]; abnormal=[r for r in per if r['label']]
    result['test_image_fpr']=finite_mean([float(r['image_score']>cal['image_threshold']) for r in normals])
    result['test_image_recall']=finite_mean([float(r['image_score']>cal['image_threshold']) for r in abnormal])
    result['gt_outside_valid']=sum(r['gt_outside_valid'] for r in per)
    return result


def paired_samples(p,selected):
    cache={}; bindings={}; shared={}
    for unit in units(p,'all'):
        if unit['category'] not in selected:
            continue
        folder=result(p,unit,'bootstrap'); meta=read(folder/'bootstrap.json')
        identity={k:meta[k] for k in ('category_seed','paths','labels','has_small','repeats')}
        previous=shared.setdefault(unit['category'],identity)
        if identity!=previous or meta['repeats']!=p['settings']['bootstrap_repeats']:
            raise RuntimeError('Common whole-image bootstrap samples are not paired')
        with np.load(folder/'samples.npz',allow_pickle=False) as arrays:
            cache[unit['id']]={k:arrays[k].copy() for k in arrays.files}
        for file in (folder/'samples.npz',folder/'bootstrap.json'):
            bindings[file.relative_to(ROOT).as_posix()]=sha(file)
    return cache,bindings


def paired_contrasts(p,selected,samples,values):
    # Three predeclared primary AP contrasts; others remain descriptive.
    specs=[('C1_LRSA_L-G', [('lrsa_q16','L640',1),('lrsa_q16','G640',-1)]),
           ('C2_L_LRSA-SDPA',[('lrsa_q16','L640',1),('global_sdpa','L640',-1)]),
           ('C3_L_LRSA-Swin',[('lrsa_q16','L640',1),('swin_t','L640',-1)]),
           ('SDPA_L-G',[('global_sdpa','L640',1),('global_sdpa','G640',-1)]),
           ('Swin_L-G',[('swin_t','L640',1),('swin_t','G640',-1)]),
           ('Interaction_LRSA-SDPA',[('lrsa_q16','L640',1),('lrsa_q16','G640',-1),('global_sdpa','L640',-1),('global_sdpa','G640',1)]),
           ('Interaction_LRSA-Swin',[('lrsa_q16','L640',1),('lrsa_q16','G640',-1),('swin_t','L640',-1),('swin_t','G640',1)])]
    output=[]
    for label,terms in specs:
        for metric in ('pixel_ap','image_auroc','normal_fpr','small_pro','non_small_pro'):
            supporting=[]; cat_samples=[]; cat_points=[]
            for cat in selected:
                keys=[(cat+'/'+s+'/'+v+'/'+str(seed),sign) for s,v,sign in terms for seed in p['seeds']]
                if any(values[k].get(metric) is None for k,sign in keys):
                    continue  # Support is GT-defined and explicitly listed, never imputed as zero.
                supporting.append(cat)
                cat_samples.append(sum(sign*samples[k][metric] for k,sign in keys)/len(p['seeds']))
                cat_points.append(sum(sign*values[k][metric] for k,sign in keys)/len(p['seeds']))
            array=np.mean(cat_samples,axis=0) if cat_samples else np.array([])
            output.append(dict(contrast=label,metric=metric,delta=finite_mean(cat_points),
                unit='fraction; multiply by 100 for percentage points',categories=supporting,
                full_scope=len(supporting)==len(selected),ci95=interval(array),
                simultaneous_primary_ci=interval(array,1-.05/3) if label.startswith('C') and metric=='pixel_ap' else None,
                qualification='Fixed category macro, then memory-seed mean, common whole-image draws; no training-seed inference'))
    return output


def summarize_timing(p,selected,bindings):
    rows=[]; block_values={}
    for cat in selected:
        for block in range(p['timing']['blocks']):
            folder=own_result(p,cat+'/timing/block-%02d'%block)
            file=folder/'timing.json'; bindings[file.relative_to(ROOT).as_posix()]=sha(file)
            t=read(file)
            expected={(s,v) for s in p['systems'] for v in p['views']}
            if t['category']!=cat or t['block']!=block or {(r['system'],r['view']) for r in t['records']}!=expected:
                raise RuntimeError('Incomplete timing block')
            for r in t['records']:
                row={k:r[k] for k in ('system','view','seed','p50_seconds','p95_seconds','throughput_images_per_second',
                    'peak_allocated_bytes','peak_reserved_bytes','memory_bytes','parameter_count')}
                row.update(category=cat,block=block,images=len(r['samples']))
                rows.append(row); block_values[(cat,block,r['system'],r['view'])]=row
    comparisons=[]
    rng=np.random.default_rng(20261016); draws=rng.integers(0,6,size=(10000,6))
    for other in ('global_sdpa','swin_t'):
        for metric in ('p50_seconds','p95_seconds','peak_allocated_bytes','peak_reserved_bytes'):
            ratios=np.array([np.mean([block_values[c,b,other,'L640'][metric] for c in selected])/
                             np.mean([block_values[c,b,'lrsa_q16','L640'][metric] for c in selected]) for b in range(6)])
            comparisons.append(dict(numerator=other,denominator='lrsa_q16',view='L640',metric=metric,
                mean_block_ratio=float(ratios.mean()),ci95=interval(ratios[draws].mean(axis=1)),
                qualification='Six process blocks; categories fixed; order-balanced descriptive process uncertainty'))
    return rows,comparisons


def summarize(p,scope):
    selected=categories(p,scope); output=STATE/'summaries'/scope
    rows=[]; values={}; bindings={}; offline=[]
    for unit in units(p,scope):
        for stage in ('bank','calibrate','score-test','report'):
            artifact=result(p,unit,stage)  # Verify all outputs, not just the metric JSON.
            if stage in ('bank','calibrate'):
                cost_file=artifact/'RESULT.json'; cost=read(cost_file)
                offline.append(dict(unit_id=unit['id'],category=unit['category'],system=unit['system'],view=unit['view'],
                    seed=unit['seed'],stage=stage,task_wall_seconds=cost['seconds'],
                    qualification='Full task wall includes loading/checks and any kernel audit; not a matched pure-compute cost'))
                bindings[cost_file.relative_to(ROOT).as_posix()]=sha(cost_file)
        folder=result(p,unit,'report'); file=folder/'metrics.json'; report=read(file)
        v=report_values(report); values[unit['id']]=v
        row=dict(unit_id=unit['id'],category=unit['category'],system=unit['system'],view=unit['view'],seed=unit['seed'],
                 evidence='REUSED_HASH_BOUND' if unit['system']=='lrsa_q16' else 'NEW')
        row.update(v); rows.append(row); bindings[file.relative_to(ROOT).as_posix()]=sha(file)
    samples,bb=paired_samples(p,selected); bindings.update(bb)
    contrasts=paired_contrasts(p,selected,samples,values)
    macro=[]
    metric_names=('pixel_ap','pixel_auroc','aupro_30','image_auroc','normal_fpr','small_pro','medium_pro','large_pro',
                  'non_small_pro','test_image_fpr','test_image_recall')
    for system in p['systems']:
        for view in p['views']:
            for metric in metric_names:
                support=[cat for cat in selected if all(values[cat+'/'+system+'/'+view+'/'+str(seed)].get(metric) is not None for seed in p['seeds'])]
                by_seed=[finite_mean([values[c+'/'+system+'/'+view+'/'+str(seed)][metric] for c in support]) for seed in p['seeds']]
                macro.append(dict(system=system,view=view,metric=metric,mean=finite_mean(by_seed),
                    seed_sd=float(np.std(by_seed,ddof=1)) if all(x is not None for x in by_seed) else None,
                    seed_values=by_seed,support_categories=support,full_scope=len(support)==len(selected)))
    timing,ratios=summarize_timing(p,selected,bindings)
    write_csv(output/'accuracy_by_unit.csv',rows); write_csv(output/'timing_by_block.csv',timing)
    write_csv(output/'offline_stage_wall_times.csv',offline)
    write(output/'MACRO_METRICS.json',macro); write(output/'PAIRED_CONTRASTS.json',contrasts)
    write(output/'TIMING_RATIOS.json',ratios)
    write(output/'SUMMARY.json',dict(status='PASS_COMPLETE',scope=scope,categories=selected,
        created_at=now(),protocol_sha256=sha(STATE/'PROTOCOL.json'),accuracy_units=len(rows),
        source_bindings=bindings,outputs={f.name:sha(f) for f in output.iterdir() if f.is_file() and f.name!='SUMMARY.json'},
        primary_metric='pixel_ap',practical_margin_pp=p['settings']['practical_ap_margin_pp'],
        decision='No automatic positive claim or all-category expansion. Review all primary contrasts and costs.',
        limitations=['No noninferiority claim without a registered margin','Fixed categories and pretrained weights',
            'Seeds reflect memory sampling only','Swin dimension and weight pretraining differ',
            'Exact-global SDPA reuses LRFormer pretrained weights; it is not independently global-pretrained']))
    print('Complete verified summary:',output,flush=True)


def verify_summary(p,scope):
    file=STATE/'summaries'/scope/'SUMMARY.json'; summary=read(file)
    if (summary.get('status')!='PASS_COMPLETE' or summary.get('scope')!=scope or
        summary.get('protocol_sha256')!=sha(STATE/'PROTOCOL.json') or
        summary.get('categories')!=categories(p,scope) or summary.get('accuracy_units')!=len(units(p,scope))):
        raise RuntimeError('Complete matching scope summary required')
    from common import inside
    for name,digest in summary['source_bindings'].items():
        if sha(inside(ROOT,name))!=digest:
            raise RuntimeError('Summary source evidence changed: '+name)
    for name,digest in summary['outputs'].items():
        if sha(inside(file.parent,name))!=digest:
            raise RuntimeError('Summary output changed: '+name)
    return summary
