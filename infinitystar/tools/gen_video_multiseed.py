"""Multi-seed InfinityStar-8B 480p text-to-video generation, vanilla vs. DiverseVAR (Appendix, Extension to Video Generation).

Uses the official 480p inference settings of tools/infer_video_480p.py. DiverseVAR uses the normalized operators
(sigma / sigma_max) with beta = 0.80 and beta_hat = 0.040 at scales 2-6 of the first clip (paper setting).

Prompts: a JSON list of {"idx": int, "refined": str, ...} (see evaluation/make_vbench_subset.py).
Output:  {outdir}/p{idx:03d}_s{seed}.mp4   (resumable)

Example:
  python tools/gen_video_multiseed.py --checkpoints_dir weights --prompts outputs/vbench50.json \
      --outdir outputs/video/diversevar --diversevar 1
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
import torch

from infinity.utils.arg_util import Args
from infinity.utils.diversevar import DiverseVARConfig
from tools.infer_video_480p import InferencePipe, perform_inference
from tools.run_infinity import save_video


def build_args(checkpoints_dir, duration):
    """Official 480p settings (identical to the __main__ block of tools/infer_video_480p.py)."""
    args = Args()
    args.pn = '0.40M'
    args.fps = 16
    args.video_frames = duration * 16 + 1
    args.model_path = osp.join(checkpoints_dir, 'infinitystar_8b_480p_weights')
    args.checkpoint_type = 'torch_shard'
    args.vae_path = osp.join(checkpoints_dir, 'infinitystar_videovae.pth')
    args.text_encoder_ckpt = osp.join(checkpoints_dir, 'text_encoder/flan-t5-xl-official/')
    args.videovae = 10
    args.model_type = 'infinity_qwen8b'
    args.text_channels = 2048
    args.dynamic_scale_schedule = 'infinity_elegant_clip20frames_v2'
    args.bf16 = 1
    args.use_apg = 1
    args.use_cfg = 0
    args.cfg = 34
    args.tau_image = 1
    args.tau_video = 0.4
    args.apg_norm_threshold = 0.05
    args.image_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]'
    args.video_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1]'
    args.append_duration2caption = 1
    args.use_two_stage_lfq = 1
    args.detail_scale_min_tokens = 350
    args.semantic_scales = 11
    args.max_repeat_times = 10000
    args.enable_rewriter = 0
    return args


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoints_dir', required=True)
    p.add_argument('--prompts', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--seeds', default='0,1,2,3')
    p.add_argument('--duration', type=int, default=5, choices=[5, 10])
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=None)
    g = p.add_argument_group('DiverseVAR (names follow the paper)')
    g.add_argument('--diversevar', type=int, default=0, choices=[0, 1])
    g.add_argument('--dv_alpha', type=float, default=1.0)
    g.add_argument('--dv_beta', type=float, default=0.80)
    g.add_argument('--dv_alpha_hat', type=float, default=1.0)
    g.add_argument('--dv_beta_hat', type=float, default=0.040)
    g.add_argument('--dv_scales', default='2,3,4,5,6', help='0-based scale indices within the first clip')
    g.add_argument('--dv_normalize', type=int, default=1, choices=[0, 1])
    g.add_argument('--dv_all_clips', action='store_true', help='also regularize the later clips (default: first clip only)')
    a = p.parse_args()

    args = build_args(a.checkpoints_dir, a.duration)
    args.diversevar = None
    if a.diversevar:
        args.diversevar = DiverseVARConfig(
            alpha=a.dv_alpha, beta=a.dv_beta, alpha_hat=a.dv_alpha_hat, beta_hat=a.dv_beta_hat,
            scale_indices=tuple(int(v) for v in a.dv_scales.split(',')), normalize=bool(a.dv_normalize),
            first_clip_only=not a.dv_all_clips)
    print('DiverseVAR:', args.diversevar, flush=True)

    pipe = InferencePipe(args)
    prompts = json.load(open(a.prompts, encoding='utf-8'))[a.start:a.end]
    seeds = [int(s) for s in a.seeds.split(',')]
    os.makedirs(a.outdir, exist_ok=True)
    t0, n = time.time(), 0
    for e in prompts:
        for s in seeds:
            f = osp.join(a.outdir, f"p{e['idx']:03d}_s{s}.mp4")
            if osp.exists(f):
                continue
            out = perform_inference(pipe, {'seed': s, 'image_path': None, 'video_path': None,
                                           'prompt': e['refined'], 'duration': a.duration}, args)
            save_video(out['output'], fps=args.fps, save_filepath=f)
            n += 1
            print(f"{osp.basename(f)} {out['elapsed_time']:.1f}s (avg {(time.time() - t0) / n:.1f}s)", flush=True)
            del out
            torch.cuda.empty_cache()
