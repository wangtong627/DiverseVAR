"""Shared helpers for the DiverseVAR inference / evaluation scripts of Infinity.

`add_model_arguments` adds the official Infinity model flags plus the DiverseVAR flags; `load_models` returns
(text_tokenizer, text_encoder, vae, infinity); `generate` produces one image with the official sampling settings.
"""
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))  # repository root (infinity/)

import torch

from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from infinity.utils.diversevar import config_from_args
from tools.run_infinity import add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt


def add_model_arguments(parser):
    add_common_arguments(parser)  # official Infinity flags + DiverseVAR flags (--diversevar, --dv_beta, ...)
    parser.add_argument("--top_k", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=0.97)
    return parser


def load_models(args):
    if isinstance(args.cfg, str):
        args.cfg = float(args.cfg.split(",")[0])
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    return text_tokenizer, text_encoder, vae, infinity


def scale_schedule_for(args, h_div_w=1.0):
    return [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w][args.pn]["scales"]]


@torch.no_grad()
def generate(args, models, prompt=None, cond=None, g_seed=None, diversevar="from_args", scale_schedule=None):
    """Generate one image (uint8 BGR tensor [H, W, 3]). Pass a pre-encoded `cond` to reuse it across seeds."""
    text_tokenizer, text_encoder, vae, infinity = models
    if cond is None:
        cond = encode_prompt(text_tokenizer, text_encoder, prompt, False)
    if diversevar == "from_args":
        diversevar = config_from_args(args)
    scale_schedule = scale_schedule or scale_schedule_for(args)
    n = len(scale_schedule)
    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        _, _, img = infinity.autoregressive_infer_cfg(
            vae=vae, scale_schedule=scale_schedule, label_B_or_BLT=cond, g_seed=g_seed, B=1,
            negative_label_B_or_BLT=None, force_gt_Bhw=None, cfg_sc=3, cfg_list=[args.cfg] * n,
            tau_list=[args.tau] * n, top_k=args.top_k, top_p=args.top_p, returns_vemb=1, ratio_Bl1=None,
            gumbel=0, norm_cfg=False, cfg_exp_k=0.0, cfg_insertion_layer=[args.cfg_insertion_layer],
            vae_type=args.vae_type, softmax_merge_topk=-1, ret_img=True, trunk_scale=1000, gt_leak=0,
            gt_ls_Bl=None, inference_mode=True, sampling_per_bits=args.sampling_per_bits, diversevar=diversevar)
    return img[0]
