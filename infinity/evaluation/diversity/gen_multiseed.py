"""Per-prompt diversity protocol (CADS): N COCO 2017 prompts x S seeds, identical seeds for vanilla and DiverseVAR.

Prompts: the first caption of each image in captions_val2017.json, in order of first appearance (first 1000 images).
Output: {outdir}/{image_id}_{ann_id}_{seed}.jpg   (resumable: existing files are skipped)

Example (DiverseVAR, paper setting):
  python evaluation/diversity/gen_multiseed.py --model_path weights/infinity_2b_reg.pth --vae_type 32 \
      --vae_path weights/infinity_vae_d32reg.pth --text_encoder_ckpt weights/flan-t5-xl \
      --captions data/coco/annotations/captions_val2017.json --outdir outputs/diversity/diversevar --diversevar 1
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
import cv2
import torch

from tools.infinity_cli import add_model_arguments, load_models, generate
from tools.run_infinity import encode_prompt


def coco2017_prompts(captions, n):
    coco = json.load(open(captions, encoding="utf-8"))
    first = {}
    for ann in coco["annotations"]:
        first.setdefault(ann["image_id"], ann)  # keep the first caption of each image
    return [(iid, ann["id"], ann["caption"]) for iid, ann in first.items()][:n]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--captions", required=True, help="annotations/captions_val2017.json")
    p.add_argument("--outdir", required=True)
    p.add_argument("--n_prompts", type=int, default=1000)
    p.add_argument("--seeds", default="0-9", help="inclusive range a-b")
    p.add_argument("--start", type=int, default=0, help="prompt range [start, end) for sharding")
    p.add_argument("--end", type=int, default=None)
    a = p.parse_args()

    lo, hi = a.seeds.split("-")
    seeds = list(range(int(lo), int(hi) + 1))
    items = coco2017_prompts(a.captions, a.n_prompts)[a.start:a.end]
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(vars(a), open(osp.join(a.outdir, "config.json"), "w"), indent=1)

    models = load_models(a)
    t0, done = time.time(), 0
    for k, (iid, aid, caption) in enumerate(items):
        todo = [s for s in seeds if not osp.exists(f"{a.outdir}/{iid}_{aid}_{s}.jpg")]
        if not todo:
            continue
        cond = encode_prompt(models[0], models[1], caption, False)
        for s in todo:
            img = generate(a, models, cond=cond, g_seed=s)
            cv2.imwrite(f"{a.outdir}/{iid}_{aid}_{s}.jpg", img.cpu().numpy())
            done += 1
        if (k + 1) % 10 == 0:
            print(f"[{k + 1}/{len(items)}] {(time.time() - t0) / max(done, 1):.2f}s/img", flush=True)
    print("done", flush=True)
