"""Generate the COCO benchmarks used for FID / Recall / Coverage / CLIP Score (one image per caption, g_seed=None).

  --split 2014: COCO2014-30K, captions from a text file with one caption per line -> {outdir}/{line_idx:05d}.jpg (1-based)
  --split 2017: COCO2017-5K, the first caption of each of the 5000 val2017 images  -> {outdir}/{image_id}_{ann_id}.jpg

Use --start / --end (1-based, inclusive) to shard the 30K prompts over several GPUs. Existing images are skipped.
"""
import argparse
import json
import os
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
import cv2
from tqdm import tqdm

from tools.infinity_cli import add_model_arguments, load_models, generate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--split", choices=["2014", "2017"], required=True)
    p.add_argument("--captions", required=True, help="2014: captions_val2014.txt; 2017: captions_val2017.json")
    p.add_argument("--outdir", required=True)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=None)
    a = p.parse_args()

    if a.split == "2014":
        lines = [l.strip() for l in open(a.captions, encoding="utf-8") if l.strip()]
        items = [(f"{i:05d}.jpg", c) for i, c in enumerate(lines, start=1)]
    else:
        coco = json.load(open(a.captions, encoding="utf-8"))
        first = {}
        for ann in coco["annotations"]:
            first.setdefault(ann["image_id"], ann)
        items = [(f"{iid}_{ann['id']}.jpg", ann["caption"]) for iid, ann in first.items()][:5000]
    items = items[a.start - 1:a.end]

    os.makedirs(a.outdir, exist_ok=True)
    models = load_models(a)
    for name, caption in tqdm(items):
        path = osp.join(a.outdir, name)
        if osp.exists(path):
            continue
        img = generate(a, models, prompt=caption, g_seed=None)
        cv2.imwrite(path, img.cpu().numpy())
