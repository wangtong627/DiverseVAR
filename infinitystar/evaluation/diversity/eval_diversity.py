# -*- coding: utf-8 -*-
"""Per-prompt diversity evaluation (CADS-style protocol) for multi-seed generations.

Images: {dir}/{image_id}_{ann_id}_{seed}.jpg   Prompt order = first appearance in captions_val2017.json.
Metrics (all computed within one prompt, over its seeds, then averaged over prompts):
  lpips : mean pairwise LPIPS (AlexNet, 256x256, inputs in [-1,1])      -> LPIPS-MPD       (higher = more diverse)
  mss   : mean of the cosine-similarity matrix of SSCD embeddings         -> CADS MSS        (lower  = more diverse)
  vendi : Vendi score of that similarity matrix                           -> CADS Vendi      (higher = more diverse)
  dino  : mean pairwise distance between DINO patch self-similarity maps  -> structure diversity (higher = more diverse)
Outputs: {out}/{tag}_perprompt.csv and a row appended to {out}/summary.csv
"""
import os, sys, json, csv, argparse, itertools, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True, help='folder with the generated images of ONE experiment tag')
p.add_argument('--captions', required=True)
p.add_argument('--out', required=True)
p.add_argument('--n_prompts', type=int, default=1000)
p.add_argument('--seeds', default='0-9')
p.add_argument('--metrics', default='lpips', help='comma list from: lpips,sscd,dino')
p.add_argument('--sscd', default='', help='path to sscd_disc_mixup.torchscript.pt')
p.add_argument('--dino', default='', help='HF dino model dir/name, e.g. facebook/dino-vitb16 (local path preferred)')
p.add_argument('--device', default='cuda')
a = p.parse_args()

lo, hi = (a.seeds.split('-') + [None])[:2]
seeds = list(range(int(lo), int(hi) + 1)) if hi is not None else [int(lo)]
tag = os.path.basename(os.path.normpath(a.dir))
metrics = a.metrics.split(',')
dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

# ---- prompt list (same rule as the generation script) ----
coco = json.load(open(a.captions, encoding='utf-8'))
first = {}
for ann in coco['annotations']:
    first.setdefault(ann['image_id'], ann)
keys = [f"{iid}_{ann['id']}" for iid, ann in first.items()][:a.n_prompts]
complete, skipped = [], 0
for k in keys:
    if all(os.path.exists(f'{a.dir}/{k}_{s}.jpg') for s in seeds):
        complete.append(k)
    else:
        skipped += 1
print(f'[{tag}] prompts with all {len(seeds)} seeds: {len(complete)} (incomplete skipped: {skipped})', flush=True)
if not complete:
    sys.exit(1)

# ---- models ----
if 'lpips' in metrics:
    import lpips
    lp = lpips.LPIPS(net='alex', verbose=False).to(dev).eval()
if 'sscd' in metrics:
    sscd = torch.jit.load(a.sscd, map_location=dev).eval()
if 'dino' in metrics:
    from transformers import ViTModel
    dino = ViTModel.from_pretrained(a.dino, add_pooling_layer=False).to(dev).eval()

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def load(paths, size):
    ims = []
    for q in paths:
        im = Image.open(q).convert('RGB').resize((size, size), Image.BICUBIC)
        ims.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
    return torch.stack(ims).to(dev).float() / 255.0          # [n,3,H,W] in [0,1]

def vendi(K):
    n = K.shape[0]
    w = torch.linalg.eigvalsh(K.double() / n).clamp_min(0)
    w = w[w > 1e-12]
    return float(torch.exp(-(w * torch.log(w)).sum()))

iu = torch.triu_indices(len(seeds), len(seeds), offset=1)
rows = []
t0 = time.time()
with torch.no_grad():
    for n, k in enumerate(complete):
        paths = [f'{a.dir}/{k}_{s}.jpg' for s in seeds]
        r = {'prompt': k}
        if 'lpips' in metrics:
            x = load(paths, 256) * 2 - 1
            d = lp(x[iu[0]], x[iu[1]]).flatten()
            r['lpips'] = float(d.mean())
        if 'sscd' in metrics:
            x = load(paths, 288)
            x = (x - IM_MEAN) / IM_STD
            e = F.normalize(sscd(x), dim=1)
            K = e @ e.T
            r['mss'] = float(K.mean())
            r['vendi'] = vendi(K)
        if 'dino' in metrics:
            x = (load(paths, 224) - IM_MEAN) / IM_STD
            h = dino(pixel_values=x).last_hidden_state[:, 1:]            # patch tokens [n,196,768]
            h = F.normalize(h, dim=-1)
            S = h @ h.transpose(1, 2)                                     # self-similarity [n,196,196]
            dd = (S[iu[0]] - S[iu[1]]).flatten(1).norm(dim=1) / S.shape[1]
            r['dino'] = float(dd.mean())
        rows.append(r)
        if (n + 1) % 50 == 0:
            print(f'  {n+1}/{len(complete)}  {(time.time()-t0)/(n+1):.2f}s/prompt', flush=True)

os.makedirs(a.out, exist_ok=True)
cols = ['prompt'] + [c for c in ['lpips', 'mss', 'vendi', 'dino'] if c in rows[0]]
with open(f'{a.out}/{tag}_perprompt.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

summ = {'tag': tag, 'n_prompts': len(rows), 'n_seeds': len(seeds)}
for c in cols[1:]:
    v = np.array([r[c] for r in rows])
    summ[c] = round(float(v.mean()), 5)
    summ[c + '_se'] = round(float(v.std(ddof=1) / np.sqrt(len(v))), 5)
sp = f'{a.out}/summary.csv'
new = not os.path.exists(sp)
allcols = ['tag', 'n_prompts', 'n_seeds'] + [x for c in ['lpips', 'mss', 'vendi', 'dino'] for x in (c, c + '_se')]
with open(sp, 'a', newline='') as f:
    w = csv.DictWriter(f, fieldnames=allcols, extrasaction='ignore', restval='')
    if new: w.writeheader()
    w.writerow(summ)
print(json.dumps(summ), flush=True)
