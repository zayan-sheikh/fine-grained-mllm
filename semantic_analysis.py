#!/usr/bin/env python3
"""Exploratory class-label semantic analysis of saved CUB/Qwen baselines.
No Qwen model, GPU or image inference is needed. Use the same class vocabulary
as the evidence-deletion experiment. MiniLM text embeddings are NOT a measure
of visual resemblance, taxonomic distance, or Qwen's internal representation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
STRATA = ['Q1: closest', 'Q2', 'Q3', 'Q4: farthest']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    scratch = Path(os.environ.get('SCRATCH', '/scratch/' + os.environ.get('USER', Path.home().name)))
    p.add_argument('--results', type=Path, help='Analysis directory containing predictions.jsonl')
    p.add_argument('--sample-size', type=int, default=3, help='Find the unique matching default experiment directory if --results is omitted')
    p.add_argument('--classes', type=Path, default=Path(os.environ.get('CUB_DIR', scratch/'CUB_200_2011'))/'classes.txt')
    p.add_argument('--model', default=str(scratch/'models/all-MiniLM-L6-v2') if (scratch/'models/all-MiniLM-L6-v2/config.json').exists() else MODEL_ID)
    p.add_argument('--cache-dir', type=Path, default=scratch/'results/evidence_deletion_v4/semantic_cache')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--bootstraps', type=int, default=2000)
    a = p.parse_args()
    if a.bootstraps < 100: p.error('Use at least 100 bootstrap draws')
    if a.results is None:
        paths = list((scratch/'results/evidence_deletion_v4/qwen').glob(f'*/n{a.sample_size}_k3_r0.15_area_matched-circle/predictions.jsonl'))
        if len(paths) != 1: p.error(f'Expected one n={a.sample_size} result; specify --results explicitly (found {len(paths)}).')
        a.results = paths[0].parent
    return a


def load_classes(path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        cid, name = line.split(maxsplit=1)
        rows.append((int(cid), name.split('.',1)[-1].replace('_',' ')))
    rows.sort()
    if len(rows) != 200 or len({i for i,_ in rows}) != 200 or len({n for _,n in rows}) != 200:
        raise ValueError('Expected 200 unique canonical CUB class IDs and names.')
    return rows


def encode_classes(classes, model_name, cache_dir):
    # The same text for every image in a class, using only the canonical label.
    texts = [name for _,name in classes]
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Local checkpoints get an additional metadata fingerprint, preventing an
    # accidental cache reuse after replacing a model directory.
    local = Path(model_name)
    model_files = []
    if local.is_dir():
        for f in sorted(local.iterdir()):
            if f.is_file() and f.suffix in ('.json','.txt','.safetensors','.bin'):
                model_files.append((f.name, f.stat().st_size, f.stat().st_mtime_ns))
    identity = {'model':str(model_name), 'classes':classes, 'local_files':model_files, 'pooling':'attention-mask mean; L2 normalization; raw canonical common names'}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    npz = cache_dir/f'{key}.npz'; meta_path=cache_dir/f'{key}.json'
    if npz.exists() and meta_path.exists():
        a = np.load(npz,allow_pickle=False)['vectors']; meta=json.loads(meta_path.read_text())
        if a.shape[0] != len(classes) or not np.isfinite(a).all(): raise ValueError('Invalid cached embeddings')
        print('Using cached label embeddings:',npz,flush=True)
        return a,meta
    print('Loading text encoder:',model_name,flush=True)
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(min(4,int(os.environ.get('SLURM_CPUS_PER_TASK','4'))))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to('cpu').eval()
    batches = []
    with torch.inference_mode():
        for start in range(0,len(texts),32):
            tokens = tokenizer(texts[start:start+32],padding=True,truncation=True,return_tensors='pt')
            hidden = model(**tokens).last_hidden_state
            weights=tokens.attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            pooled=(hidden*weights).sum(dim=1)/weights.sum(dim=1).clamp_min(1e-9)
            batches.append(torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy())
    vec=np.concatenate(batches).astype(np.float64)
    if not np.isfinite(vec).all(): raise ValueError('Nonfinite embeddings')
    meta={**identity,'resolved_revision':getattr(model.config,'_commit_hash',None),'torch':torch.__version__,'transformers':transformers.__version__,'dimensions':int(vec.shape[1]),'embedding_sha256':hashlib.sha256(vec.tobytes()).hexdigest()}
    np.savez_compressed(npz,vectors=vec);meta_path.write_text(json.dumps(meta,indent=2))
    print('Encoded all',len(texts),'class labels',flush=True)
    return vec,meta


def wilson(success,total,z=1.959963984540054):
    if not total: return np.nan,np.nan
    p=success/total; den=1+z*z/total
    center=(p+z*z/(2*total))/den; span=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return max(0.,center-span),min(1.,center+span)


def analyze(classes,vectors,records,out,metadata,requested_n,seed=42,bootstraps=2000,synthetic=False):
    out.mkdir(parents=True,exist_ok=True)
    v=np.asarray(vectors,dtype=float)
    if v.ndim!=2 or v.shape[0]!=len(classes) or not np.isfinite(v).all(): raise ValueError('Unexpected embedding matrix')
    norms=np.linalg.norm(v,axis=1,keepdims=True)
    if (norms<=0).any(): raise ValueError('Zero-length embedding')
    v=v/norms; similarity=np.clip(v@v.T,-1,1); distance=1-similarity
    np.fill_diagonal(distance,0.0)
    ids=[x[0] for x in classes];names=dict(classes);ix={c:j for j,c in enumerate(ids)}
    nearest_matrix=distance.copy();np.fill_diagonal(nearest_matrix,np.inf)
    nearest_ix=nearest_matrix.argmin(axis=1); nearest=nearest_matrix[np.arange(len(ids)),nearest_ix]
    # Quartiles are determined across the fixed 200-class vocabulary, BEFORE
    # observing any classification outcomes. Same strata across model runs.
    cuts=np.quantile(nearest,[.25,.5,.75]); bins=np.searchsorted(cuts,nearest,side='right')
    pd.DataFrame(distance,index=ids,columns=ids).rename_axis('class_id').to_csv(out/'label_cosine_distance.csv')
    pd.DataFrame([{'class_id':c,'species':names[c],'nearest_other_id':ids[nearest_ix[j]],'nearest_other_species':names[ids[nearest_ix[j]]],'nearest_distance':nearest[j],'distance_quartile':STRATA[bins[j]]} for j,c in enumerate(ids)]).to_csv(out/'nearest_competitors.csv',index=False)
    baselines=[r for r in records if r.get('strategy')=='baseline']
    if len({r['image_id'] for r in baselines})!=len(baselines): raise ValueError('Duplicate baseline image IDs')
    statuses=pd.Series([r.get('status','unknown') for r in baselines],dtype=str).value_counts().to_dict()
    all_rows=[]; observed=[]; controls=[]
    for r in sorted(baselines,key=lambda q:int(q['image_id'])):
        truth=int(r['ground_truth_id']);t=ix[truth]
        row={'image_id':int(r['image_id']),'truth_id':truth,'truth_species':names[truth],'status':r['status'],'nearest_other_species':names[ids[nearest_ix[t]]],'nearest_distance':nearest[t],'distance_quartile':STRATA[bins[t]],'prediction_id':None,'prediction_species':None,'correct':None,'truth_prediction_distance':None,'random_wrong_mean_distance':None,'observed_minus_random_distance':None,'name_id_agree':r.get('name_id_agree')}
        if r['status']=='success':
            pred=int(r['class_id']);j=ix[pred];correct=truth==pred
            row.update(prediction_id=pred,prediction_species=names[pred],correct=correct,truth_prediction_distance=float(distance[t,j]))
            if not correct:
                # Exactly average all 199 alternative incorrect labels instead
                # of drawing one arbitrary random class per error.
                alternatives=np.delete(distance[t,:],t)
                actual=float(distance[t,j]);null_mean=float(alternatives.mean())
                row.update(random_wrong_mean_distance=null_mean,observed_minus_random_distance=actual-null_mean)
                observed.append(actual);controls.append(alternatives)
        all_rows.append(row)
    frame=pd.DataFrame(all_rows)
    if frame.empty: raise ValueError('No saved baseline predictions found')
    frame.to_csv(out/'baseline_semantic_results.csv',index=False)
    valid=frame[frame.status=='success'];n=len(valid);errors=valid[valid.correct==False];correct=int(valid.correct.sum()) if n else 0
    invalid=len(frame)-n; missing=max(0,requested_n-len(frame))
    points=[]
    for label in STRATA:
        s=valid[valid.distance_quartile==label]; total=len(s); num=int(s.correct.sum()) if total else 0
        lo,hi=wilson(num,total)
        points.append({'distance_quartile':label,'n_classes':int(np.sum(bins==STRATA.index(label))),'n_valid_images':total,'n_correct':num,'mean_nearest_distance':s.nearest_distance.mean() if total else np.nan,'accuracy':num/total if total else np.nan,'ci_low':lo,'ci_high':hi})
    summary=pd.DataFrame(points);summary.to_csv(out/'accuracy_by_distance.csv',index=False)
    title_prefix='SYNTHETIC SOFTWARE TEST | ' if synthetic else ''
    fig,ax=plt.subplots(figsize=(7.4,4.6)); shown=summary[summary.n_valid_images>0].copy()
    if len(shown):
        x=shown.mean_nearest_distance.to_numpy(); y=shown.accuracy.to_numpy()*100
        yerr=np.maximum(0,np.vstack([y-shown.ci_low.to_numpy()*100,shown.ci_high.to_numpy()*100-y]))
        ax.errorbar(x,y,yerr=yerr,fmt='o',color='#2166ac',ecolor='#7399c6',capsize=4,markersize=7,lw=1.6)
        for xx,yy,nn,label in zip(x,y,shown.n_valid_images,shown.distance_quartile):
            ax.annotate(f'{label.split(":")[0]} (n={nn})',(xx,yy),xytext=(0,12 if yy<82 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xlabel='Mean cosine distance to nearest competing class label',ylabel='Baseline classification accuracy (%)',ylim=(-6,106),title=title_prefix+f'Accuracy by label-neighborhood distance (valid N={n})')
    ax.grid(alpha=.22); fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'accuracy_vs_label_distance.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    obs=np.asarray(observed,dtype=float); null=np.asarray(controls,dtype=float);m=len(obs)
    if m:
        gap=obs-null.mean(axis=1);rng=np.random.default_rng(seed+1)
        ci=np.quantile(gap[rng.integers(0,m,size=(bootstraps,m))].mean(axis=1),[.025,.975]) if m>=2 else [float('nan'),float('nan')]
        vals=np.sort(np.unique(np.concatenate([obs,null.ravel()])))
        emp=np.searchsorted(np.sort(obs),vals,side='right')/m
        uniform=np.searchsorted(np.sort(null.ravel()),vals,side='right')/null.size
        pd.DataFrame({'cosine_distance':vals,'actual_error_cdf':emp,'uniform_wrong_label_cdf':uniform}).to_csv(out/'error_distance_cdf.csv',index=False)
        fig,ax=plt.subplots(figsize=(7.4,4.6));ax.step(vals,100*emp,where='post',color='#2166ac',lw=2,label=f'Qwen classification errors (n={m})');ax.step(vals,100*uniform,where='post',color='#b35806',lw=2,ls='--',label='Uniform incorrect-label reference')
        ax.set(xlabel='Cosine distance: true class label to incorrect label',ylabel='Cumulative percentage (%)',ylim=(0,102),title=title_prefix+'Semantic proximity of classification errors')
        ax.legend(loc='lower right',fontsize=9);ax.grid(alpha=.22);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(out/f'error_distance_cdf.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
        error_summary={'n_errors':m,'mean_observed_error_distance':float(obs.mean()),'mean_uniform_wrong_distance':float(null.mean()),'mean_paired_gap':float(gap.mean()),'paired_bootstrap_ci_low':float(ci[0]),'paired_bootstrap_ci_high':float(ci[1])}
    else:
        error_summary={'n_errors':0,'mean_observed_error_distance':None,'mean_uniform_wrong_distance':None,'mean_paired_gap':None,'paired_bootstrap_ci_low':None,'paired_bootstrap_ci_high':None}
    pd.DataFrame([error_summary]).to_csv(out/'error_distance_summary.csv',index=False)
    config={**metadata,'experiment':'CUB class-name semantic proximity; baseline predictions only','distance':'1 - cosine similarity','quartile_cutpoints_all_200_classes':cuts.tolist(),'seed':seed,'bootstrap_draws':bootstraps,'n_requested':requested_n,'n_saved_baselines':len(frame),'n_missing_baselines':missing,'n_valid_baselines':n,'n_invalid_or_failed_baselines':invalid,'status_counts':statuses,'software_test_only':synthetic}
    (out/'semantic_config.json').write_text(json.dumps(config,indent=2,default=str))
    summary_lines=[f'# {title_prefix}CUB class-label semantic analysis','',f'Requested images: {requested_n}; valid baselines: {n}; invalid/failed: {invalid}; missing: {missing}.',f'Correct valid baselines: {correct}/{n}.', '', 'Metric: cosine distance between attention-mask mean-pooled and L2-normalized text embeddings of the canonical class names. Quartiles defined over all 200 classes before looking at predictions.', '', '| Distance group | N | Accuracy | 95% Wilson CI |', '|---|---:|---:|---:|']
    for r in points:
        summary_lines.append(f'| {r["distance_quartile"]} | {r["n_valid_images"]} | {r["accuracy"]:.3f} | [{r["ci_low"]:.3f}, {r["ci_high"]:.3f}] |')
    summary_lines.extend(['',f'Classification errors: {m}. The uniform reference enumerates all 199 incorrect labels for each error\'s true class, weighting error images equally. A negative paired mean gap indicates that predicted wrong class labels were closer in the embedding space than a uniform incorrect class.', '', 'Error-distance summary: '+str(error_summary), '', 'These exploratory graphs assess lexical/semantic similarity of class names, not visual or taxonomic similarity. The reference is a descriptive comparator, not a competing classifier or proof of reasoning. Small groups and invalid outputs limit interpretation. No probability distribution over all classes is estimated.'])
    (out/'semantic_summary.md').write_text('\n'.join(summary_lines)+'\n',encoding='utf-8')
    print(summary.to_string(index=False));print(error_summary);print('Results:',out,flush=True)
    return summary,error_summary


def main():
    a=parse_args();classes=load_classes(a.classes)
    records=[json.loads(line) for line in (a.results/'predictions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    config_path=a.results/'analysis_config.json';cfg=json.loads(config_path.read_text()) if config_path.exists() else {}
    if cfg.get('backend')=='mock' or any(r.get('model')=='synthetic-only' for r in records): raise RuntimeError('Mock predictions are not real experimental evidence')
    vectors,meta=encode_classes(classes,a.model,a.cache_dir)
    meta={**meta,'source_analysis':str(a.results),'classification_model':cfg.get('model'),'prediction_file_sha256':hashlib.sha256((a.results/'predictions.jsonl').read_bytes()).hexdigest()}
    analyze(classes,vectors,records,a.results/'semantic',meta,int(cfg.get('num_samples',a.sample_size)),a.seed,a.bootstraps)


if __name__=='__main__':main()
