"""Post-run native-GT diagnostics and fixed-rule examples from existing maps."""
from __future__ import annotations
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage
from common import ROOT,STATE,read,write,sha,now,categories,get_unit,records,result,load_shared,checked_data
from engine import predictions,raw_truth
from analysis import write_csv,finite_mean,verify_summary


def tile_regions(shape,band=8):
    core,_,_=load_shared(); count=np.zeros(shape,np.uint8); edge=np.zeros(shape,bool)
    h,w=shape
    for tile in core.views(shape,'L640'):
        y,x=tile.y,tile.x; rh,rw=tile.real_height,tile.real_width
        count[y:y+rh,x:x+rw]+=1
        if y>0: edge[max(0,y-band):min(h,y+band),x:x+rw]=True
        if x>0: edge[y:y+rh,max(0,x-band):min(w,x+band)]=True
        if y+rh<h: edge[max(0,y+rh-band):min(h,y+rh+band),x:x+rw]=True
        if x+rw<w: edge[y:y+rh,max(0,x+rw-band):min(w,x+rw+band)]=True
    return dict(tile_edge_8px=edge,overlap=count>1,interior=~edge)


def component_counts(truth,settings):
    labels,n=ndimage.label(truth,structure=np.ones((3,3)))
    count=dict(small=0,medium=0,large=0)
    for size in np.bincount(labels.ravel(),minlength=n+1)[1:]:
        fraction=size/truth.size
        group='small' if fraction<=settings['small_fraction'] else ('medium' if fraction<=settings['medium_fraction'] else 'large')
        count[group]+=1
    return count


def preview_panel(p,cat,chosen,all_scores,out):
    columns=[('GT',None)]+[(s+' '+v,(s,v)) for s in p['systems'] for v in p['views']]
    panel=Image.new('RGB',(len(columns)*256,len(chosen)*280),'white'); draw=ImageDraw.Draw(panel)
    for row_number,(index,row,reason) in enumerate(chosen):
        truth=raw_truth(row,row['shape'][:2])
        for j,(label,key) in enumerate(columns):
            if key is None:
                arr=np.repeat((truth[:,:,None]*255).astype(np.uint8),3,axis=2)
            else:
                maps,threshold=all_scores[key]
                z=np.clip(np.asarray(maps[index],np.float32)/max(threshold,1e-8)/2,0,1)
                arr=np.stack([np.clip(z*2,0,1),np.clip(2-abs(z-.5)*4,0,1),np.clip(1-z*2,0,1)],axis=2)
                arr=np.asarray(arr*255,np.uint8)
                arr[ndimage.binary_dilation(truth)^truth]=[255,255,255]
            thumb=Image.fromarray(arr).resize((256,256),Image.Resampling.NEAREST if key is None else Image.Resampling.BILINEAR)
            panel.paste(thumb,(j*256,row_number*280+24)); draw.text((j*256+3,row_number*280+3),label,fill='black')
    panel.save(out/(cat+'_paired_examples.png'))
    return [dict(path=row['path'],reason=reason,seed=42,display='score/normal-validation threshold, clipped at 2; GT outline white')
            for index,row,reason in chosen]


def diagnose(p,scope):
    selected=categories(p,scope); out=STATE/'diagnostics'/scope
    verify_summary(p,scope)
    out.mkdir(parents=True,exist_ok=True); counts=[]; boundary=[]; examples={}; bindings={}
    for cat in selected:
        rows=records(p,cat,'test'); truth=[raw_truth(r,r['shape'][:2]) for r in rows]
        for row,gt in zip(rows,truth):
            counts.append(dict(category=cat,path=row['path'],label=row['label'],**component_counts(gt,p['settings'])))
        all_scores={}
        for system in p['systems']:
            for view in p['views']:
                for seed in p['seeds']:
                    unit=get_unit(p,cat+'/'+system+'/'+view+'/'+str(seed))
                    rr,index,scores=predictions(p,unit)
                    cal=read(result(p,unit,'calibrate')/'calibration.json'); threshold=cal['threshold']
                    if seed==42: all_scores[(system,view)]=(scores,threshold)
                    for row,gt,score in zip(rows,truth,scores):
                        for region,mask in tile_regions(gt.shape).items():
                            positive=gt&mask; negative=(~gt)&mask
                            # Pixel false positives here use full-frame negatives, unlike valid-only normal_fpr.
                            boundary.append(dict(category=cat,system=system,view=view,seed=seed,path=row['path'],region=region,
                                positive_pixels=int(positive.sum()),negative_pixels=int(negative.sum()),
                                pixel_recall=float(np.mean(score[positive]>threshold)) if positive.any() else None,
                                full_frame_negative_fpr=float(np.mean(score[negative]>threshold)) if negative.any() else None))
                    file=result(p,unit,'score-test')/'maps/INDEX.json'; bindings[file.relative_to(ROOT).as_posix()]=sha(file)
        chosen=[]; selected_indices=set()
        for label,name in [(0,'first_normal_manifest_order'),(1,'first_anomaly_manifest_order')]:
            index=next(i for i,r in enumerate(rows) if r['label']==label)
            chosen.append((index,rows[index],name)); selected_indices.add(index)
        ref=read(result(p,get_unit(p,cat+'/lrsa_q16/L640/42'),'report')/'metrics.json')
        candidates=[(finite_mean(list(r['pro'].values())),i) for i,r in enumerate(ref['per_image']) if r['label']]
        candidates=[(x,i) for x,i in candidates if x is not None]
        if candidates:
            value,index=min(candidates)
            if index not in selected_indices:
                chosen.append((index,rows[index],'lowest_LRSA_L640_seed42_fixed_threshold_region_recall; descriptive failure selection'))
        examples[cat]=preview_panel(p,cat,chosen,all_scores,out)
        print('diagnostics',cat,flush=True)
    write_csv(out/'gt_component_counts.csv',counts); write_csv(out/'tile_boundary_diagnostics.csv',boundary)
    write(out/'DIAGNOSTICS.json',dict(status='PASS',scope=scope,protocol_sha256=sha(STATE/'PROTOCOL.json'),created_at=now(),
          source_bindings=bindings,example_selection=examples,
          qualification='Descriptive evidence; edge band fixed at 8 native pixels; overlapping regions are not independent; no causal proof',
          sensitivity_evaluations='Cap512/valid-only are conditional follow-ups; primary metrics retain full native GT'))
    print('Diagnostics:',out)
