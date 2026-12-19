# -*- coding: utf-8 -*-
"""CLIP score (ViT-B/32, cosine similarity of normalised image/text embeddings, no x100) for multi-seed generations.
Same definition as evaluation/coco_bench/run_clip_score_coco2017val.py (images resized to 256 first).
Images: {dir}/{image_id}_{ann_id}_{seed}.jpg ; caption = the COCO annotation with that ann_id.
Appends one row to {out}/clip_summary.csv and writes {out}/{tag}_clip_perprompt.csv
"""
import os, sys, json, csv, argparse
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
import clip

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True)
p.add_argument('--captions', required=True)
p.add_argument('--out', required=True)
p.add_argument('--clip_ckpt', required=True)        # ViT-B-32.pt
p.add_argument('--n_prompts', type=int, default=200)
p.add_argument('--seeds', default='0-9')
p.add_argument('--bs', type=int, default=64)
a = p.parse_args()

lo, hi = (a.seeds.split('-') + [None])[:2]
seeds = list(range(int(lo), int(hi) + 1)) if hi is not None else [int(lo)]
tag = os.path.basename(os.path.normpath(a.dir))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

coco = json.load(open(a.captions, encoding='utf-8'))
cap = {ann['id']: ann['caption'] for ann in coco['annotations']}
first = {}
for ann in coco['annotations']:
    first.setdefault(ann['image_id'], ann)
keys = [(iid, ann['id']) for iid, ann in first.items()][:a.n_prompts]

model, preprocess = clip.load(a.clip_ckpt, device=dev)
model.eval()

per = {}
batch_i, batch_t, batch_k = [], [], []
def flush():
    global batch_i, batch_t, batch_k
    if not batch_i:
        return
    with torch.no_grad():
        im = F.normalize(model.encode_image(torch.stack(batch_i).to(dev)).float(), dim=-1)
        tx = F.normalize(model.encode_text(clip.tokenize(batch_t, truncate=True).to(dev)).float(), dim=-1)
        sims = (im * tx).sum(-1).cpu().tolist()
    for k, s in zip(batch_k, sims):
        per.setdefault(k, []).append(s)
    batch_i, batch_t, batch_k = [], [], []

for iid, aid in keys:
    for s in seeds:
        f = f'{a.dir}/{iid}_{aid}_{s}.jpg'
        if not os.path.exists(f):
            continue
        img = Image.open(f).convert('RGB').resize((256, 256), Image.BICUBIC)
        batch_i.append(preprocess(img)); batch_t.append(cap[aid]); batch_k.append(f'{iid}_{aid}')
        if len(batch_i) >= a.bs:
            flush()
flush()

os.makedirs(a.out, exist_ok=True)
rows = [(k, float(np.mean(v)), len(v)) for k, v in per.items()]
with open(f'{a.out}/{tag}_clip_perprompt.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['prompt', 'clip', 'n_images']); w.writerows(rows)
m = np.array([r[1] for r in rows])
summ = dict(tag=tag, n_prompts=len(rows), n_images=sum(r[2] for r in rows), clip=round(float(m.mean()), 5),
            clip_se=round(float(m.std(ddof=1) / np.sqrt(len(m))), 5))
sp = f'{a.out}/clip_summary.csv'
new = not os.path.exists(sp)
with open(sp, 'a', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ));
    if new: w.writeheader()
    w.writerow(summ)
print(json.dumps(summ), flush=True)
