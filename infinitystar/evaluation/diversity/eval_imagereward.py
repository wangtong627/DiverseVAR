# -*- coding: utf-8 -*-
"""ImageReward (v1.0) for multi-seed generations: {dir}/{image_id}_{ann_id}_{seed}.jpg, prompt = original COCO caption.
Compatibility shim: ImageReward's BLIP code imports helpers from transformers.modeling_utils that moved in newer
transformers; we re-export them instead of installing another transformers version."""
import os, sys, json, csv, argparse
import numpy as np, torch
import transformers.modeling_utils as mu, transformers.pytorch_utils as pu
for n in ('apply_chunking_to_forward', 'find_pruneable_heads_and_indices', 'prune_linear_layer'):
    if not hasattr(mu, n) and hasattr(pu, n):
        setattr(mu, n, getattr(pu, n))
import ImageReward as RM

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True)
p.add_argument('--captions', required=True)
p.add_argument('--out', required=True)
p.add_argument('--ir_ckpt', required=True)
p.add_argument('--med_config', required=True)
p.add_argument('--n_prompts', type=int, default=200)
p.add_argument('--seeds', default='0-9')
a = p.parse_args()
lo, hi = (a.seeds.split('-') + [None])[:2]
seeds = list(range(int(lo), int(hi) + 1)) if hi is not None else [int(lo)]
tag = os.path.basename(os.path.normpath(a.dir))

coco = json.load(open(a.captions, encoding='utf-8'))
cap = {ann['id']: ann['caption'] for ann in coco['annotations']}
first = {}
for ann in coco['annotations']:
    first.setdefault(ann['image_id'], ann)
keys = [(iid, ann['id']) for iid, ann in first.items()][:a.n_prompts]

model = RM.load(a.ir_ckpt, device='cuda' if torch.cuda.is_available() else 'cpu', med_config=a.med_config)
rows = []
with torch.no_grad():
    for iid, aid in keys:
        files = [f'{a.dir}/{iid}_{aid}_{s}.jpg' for s in seeds if os.path.exists(f'{a.dir}/{iid}_{aid}_{s}.jpg')]
        if not files:
            continue
        sc = model.score(cap[aid], files)
        sc = [sc] if isinstance(sc, float) else list(sc)
        rows.append((f'{iid}_{aid}', float(np.mean(sc)), len(sc)))
os.makedirs(a.out, exist_ok=True)
with open(f'{a.out}/{tag}_ir_perprompt.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['prompt', 'imagereward', 'n_images']); w.writerows(rows)
m = np.array([r[1] for r in rows])
summ = dict(tag=tag, n_prompts=len(rows), n_images=sum(r[2] for r in rows), imagereward=round(float(m.mean()), 5),
            imagereward_se=round(float(m.std(ddof=1) / np.sqrt(len(m))), 5))
sp = f'{a.out}/ir_summary.csv'
new = not os.path.exists(sp)
with open(sp, 'a', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ))
    if new: w.writeheader()
    w.writerow(summ)
print(json.dumps(summ), flush=True)
