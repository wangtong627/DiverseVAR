"""DPG-Bench inference: 4 samples per prompt saved as a 2x2 grid {outdir}/{prompt_name}.jpg (ELLA protocol).

Prompts: the DPG-Bench prompt folder from https://github.com/TencentQQGYLab/ELLA (dpg_bench/prompts/*.txt).
"""
import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "../.."))
import cv2
import torch
from pytorch_lightning import seed_everything
from tqdm import tqdm

from tools.infinity_cli import add_model_arguments, load_models, generate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--prompt_path", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--n_samples", type=int, default=4)
    a = p.parse_args()
    assert a.n_samples == 4, "DPG-Bench expects a 2x2 grid"

    prompts = []
    for f in sorted(os.listdir(a.prompt_path)):
        with open(osp.join(a.prompt_path, f), encoding="utf-8") as fh:
            prompts.append((f.split(".")[0], fh.read()))

    os.makedirs(a.outdir, exist_ok=True)
    models = load_models(a)
    seed_everything(a.seed)
    for name, prompt in tqdm(prompts):
        save_file = osp.join(a.outdir, f"{name}.jpg")
        if osp.exists(save_file):
            continue
        imgs = [generate(a, models, prompt=prompt, g_seed=None) for _ in range(a.n_samples)]
        grid = torch.cat([torch.cat(imgs[:2], dim=0), torch.cat(imgs[2:], dim=0)], dim=1)
        cv2.imwrite(save_file, grid.cpu().numpy())
