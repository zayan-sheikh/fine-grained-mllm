#!/usr/bin/env python3
"""Render cached evidence-deletion conditions. CPU only, no model/API inference.

Run in the repo containing the experiment notebook, e.g.:
  python visualize_pilot.py /scratch/$USER/results/evidence_deletion_v4/qwen/<run>/<analysis>
The default locates the unique 3-image pilot, if available.
"""
import argparse
import ast
import json
import os
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    scratch = Path(os.environ.get('SCRATCH', '/scratch/' + os.environ.get('USER', Path.home().name)))
    p.add_argument('results', nargs='?', type=Path, help='Analysis directory containing predictions.jsonl')
    p.add_argument('--cub-dir', type=Path, default=Path(os.environ.get('CUB_DIR', scratch / 'CUB_200_2011')))
    p.add_argument('--notebook', type=Path, default=Path('02_evidence_deletion_ready.ipynb'))
    p.add_argument('--max-images', type=int, default=3)
    a = p.parse_args()
    if a.results is None:
        hits = list((scratch / 'results/evidence_deletion_v4/qwen').glob('*/n3_k3_r0.15_area_matched-circle/predictions.jsonl'))
        if len(hits) != 1:
            p.error('Specify the analysis directory explicitly (unique 3-image pilot not found).')
        a.results = hits[0].parent
    if a.max_images < 1:
        p.error('--max-images must be positive')
    return a


def load_mask_functions(notebook, namespace):
    """Use the exact experiment functions; never execute notebook inference cells."""
    required = {'get_ranking', 'make_mask'}
    found = {}
    for cell in json.loads(notebook.read_text(encoding='utf-8'))['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.FunctionDef) and node.name in required:
                found[node.name] = node
    if set(found) != required:
        raise ValueError('The expected masking functions are absent from the experiment notebook.')
    module = ast.Module(body=[found[k] for k in sorted(required)], type_ignores=[])
    exec(compile(module, str(notebook), 'exec'), namespace)
    return namespace['get_ranking'], namespace['make_mask']


def main():
    a = arguments(); d = a.cub_dir
    def read(name, cols):
        return pd.read_csv(d / name, sep=r'\s+', names=cols)
    images = read('images.txt', ['image_id', 'path']).set_index('image_id')
    boxes = read('bounding_boxes.txt', ['image_id', 'x', 'y', 'width', 'height']).set_index('image_id')
    parts = read('parts/part_locs.txt', ['image_id', 'part_id', 'x', 'y', 'visible'])
    names = pd.DataFrame([s.split(maxsplit=1) for s in (d/'parts/parts.txt').read_text().splitlines() if s.strip()], columns=['part_id','name'])
    names['part_id'] = names.part_id.astype(int); names['name'] = names.name.str.strip().str.lower()
    parts = parts.merge(names, on='part_id')
    visible = {int(i): {r.name:(float(r.x),float(r.y)) for r in group.itertuples()} for i, group in parts[parts.visible==1].groupby('image_id')}
    species = read('classes.txt', ['class_id','species'])
    class_map = {int(r.class_id):r.species.split('.',1)[-1].replace('_',' ') for r in species.itertuples()}
    get_ranking, make_mask = load_mask_functions(a.notebook, dict(np=np, Image=Image, ImageDraw=ImageDraw, boxes=boxes, visible_parts=visible))
    recs = [json.loads(l) for l in (a.results/'predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    baselines = {r['image_id']:r for r in recs if r['strategy']=='baseline' and r['status']=='success'}
    # Show correctly predicted images first, then errors in stable ID order.
    selected = sorted(baselines, key=lambda i:(not baselines[i]['correct'], i))[:a.max_images]
    out = a.results/'qualitative'; out.mkdir(exist_ok=True)
    labels = {'high_importance':'High-first','low_importance':'Low-first','random_order':'Random order'}
    audit = []
    for i in selected:
        b = baselines[i]; ranked, excluded, omitted = get_ranking(i,b)
        rank_no = {r:k for k,r in enumerate(ranked,1)}
        with Image.open(d/'images'/images.loc[i,'path']) as im:
            image = im.convert('RGB')
        conditions = [r for r in recs if r['image_id']==i and r['strategy'] in labels]
        pairs = sorted({(r['mask_mode'],r['radius_ratio']) for r in conditions})
        for mode,radius in pairs:
            rows = [r for r in conditions if r['mask_mode']==mode and r['radius_ratio']==radius]
            lookup = {(r['strategy'],r['k']):r for r in rows}
            max_k = max(r['k'] for r in rows)
            fig, axes = plt.subplots(3,max_k+1,figsize=(3.2*(max_k+1),9.8),squeeze=False)
            fig.patch.set_facecolor('white')
            for row,(strategy,label) in enumerate(labels.items()):
                ax=axes[row,0]; ax.imshow(image); ax.set_axis_off()
                ax.set_title(f'{label}\nOriginal image + rank numbers',fontsize=10,fontweight='bold',pad=8)
                for region,k in rank_no.items():
                    x,y=visible[i][region]
                    ax.scatter([x],[y],s=15,c='#ffb536',edgecolors='black',linewidths=.5,zorder=2)
                    ax.annotate(str(k),(x,y),xytext=(3,3),textcoords='offset points',fontsize=7,color='white',bbox=dict(boxstyle='round,pad=.1',fc='#1f2937',ec='none',alpha=.92),zorder=3)
                for k in range(1,max_k+1):
                    ax=axes[row,k]; ax.set_axis_off()
                    r=lookup.get((strategy,k))
                    if r is None:
                        ax.text(.5,.5,'No saved condition',ha='center',va='center',transform=ax.transAxes); continue
                    masked, stats=make_mask(image,i,r['masked_regions'],radius,mode)
                    if stats['masked_pixels']!=r['masked_pixels']:
                        raise RuntimeError(f'Mask reconstruction does not match checkpoint: {i}, {mode}, {strategy}, {k}')
                    ax.imshow(masked)
                    pred=class_map[r['class_id']] if r['status']=='success' else r['status']
                    correct=r.get('correct'); color='#146b3a' if correct is True else '#9c2828' if correct is False else '#585858'
                    # Rank numbers correspond to markers in the original image.
                    reg=', '.join(f'{rank_no.get(x,"?")}: {x}' for x in r['masked_regions'])
                    ax.set_title(f'Step {k} · {stats["bbox_coverage"]:.1%} box masked\n'+textwrap.fill(reg,width=29),fontweight='medium',fontsize=9,pad=7)
                    ax.text(.5,-.045,textwrap.fill(('Correct: ' if correct is True else 'Wrong: ' if correct is False else '')+pred,width=32),ha='center',va='top',transform=ax.transAxes,color=color,fontsize=9,fontweight='bold')
                    audit.append({'image_id':i,'mask_mode':mode,'radius_ratio':radius,'strategy':strategy,'step':k,'truth':b['ground_truth'],'baseline_prediction':class_map[b['class_id']],'prediction':pred,'correct':correct,'regions':reg,'masked_pixels':stats['masked_pixels'],'bbox_coverage':stats['bbox_coverage'],'name_id_agree':r.get('name_id_agree')})
            rank_text='  |  '.join(f'{n}. {r}' for r,n in rank_no.items())
            title=f'CUB image {i} · {mode.replace("_"," ")} · radius {radius:.0%}'
            subtitle=f'True species: {b["ground_truth"]}  ·  Original prediction: {class_map[b["class_id"]]}  ({"correct" if b["correct"] else "wrong"})'
            fig.suptitle(title+'\n'+subtitle,y=.99,fontsize=15,fontweight='bold')
            fig.text(.035,.025,textwrap.fill('Model ranking (1 = highest): '+rank_text,width=135),ha='left',va='bottom',fontsize=9,color='#283444')
            fig.subplots_adjust(left=.04,right=.98,top=.87,bottom=.10,wspace=.15,hspace=.47)
            for ext in ('png','pdf'):
                fig.savefig(out/f'image_{i}_{mode}_r{radius:.2f}.{ext}',dpi=220,bbox_inches='tight')
            plt.close(fig)
            print(f'Rendered {i} {mode} r={radius}: all saved mask sizes verified',flush=True)
    if audit:
        pd.DataFrame(audit).to_csv(out/'visual_audit.csv',index=False)
    else:
        print('No valid baselines or masked conditions found.')
    print(f'Visual review: {out}')


if __name__=='__main__': main()
