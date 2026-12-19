# DiverseVAR on Infinity (text-to-image)

This folder is the official [Infinity](https://github.com/FoundationVision/Infinity) inference code (commit `9f9fcd1`)
with DiverseVAR added. The original Infinity README is kept as [README_Infinity.md](README_Infinity.md).

Changed / added files:

| File | Change |
|---|---|
| `infinity/utils/diversevar.py` | new: SSR / SAR operators and `DiverseVARConfig` (paper notation) |
| `infinity/models/infinity.py` | `autoregressive_infer_cfg(..., diversevar=None)`: SSR before and SAR after each block chunk |
| `tools/run_infinity.py` | DiverseVAR command-line flags (`--diversevar 1`, `--dv_beta`, ...) |
| `tools/infinity_cli.py` | new: shared model loading / generation helper for the evaluation scripts |
| `evaluation/gen_eval/infer4eval.py` | passes the DiverseVAR flags |
| `evaluation/coco_bench/` | new: COCO2014-30K / COCO2017-5K generation, FID / PRDC, CLIP Score |
| `evaluation/dpg_bench/` | new: DPG-Bench inference and scoring |
| `evaluation/diversity/` | new: per-prompt diversity (LPIPS, MS-SSIM via SSCD, Vendi Score, DINO) and per-prompt CLIP / ImageReward |
| `scripts/eval_diversevar.sh` | new: end-to-end evaluation |

## Installation

```bash
conda create -n diversevar python=3.10 -y && conda activate diversevar
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# evaluation only
pip install lpips image-reward git+https://github.com/openai/CLIP.git accelerate modelscope
```

## Checkpoints

Download into `weights/` (not included in this repository):

* Infinity-2B: `infinity_2b_reg.pth`, VAE `infinity_vae_d32reg.pth` from [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity)
* Text encoder: [google/flan-t5-xl](https://huggingface.co/google/flan-t5-xl) -> `weights/flan-t5-xl`
* GenEval detector: Mask2Former, see `evaluation/README.md`
* Per-prompt diversity: SSCD `sscd_disc_mixup.torchscript.pt` from [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection), DINO `facebook/dino-vitb16`, ImageReward-v1.0

## Quick start

```bash
# vanilla Infinity-2B
python tools/run_infinity.py --pn 1M --model_type infinity_2b --model_path weights/infinity_2b_reg.pth \
  --vae_type 32 --vae_path weights/infinity_vae_d32reg.pth --text_encoder_ckpt weights/flan-t5-xl \
  --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
  --use_scale_schedule_embedding 0 --use_bit_label 1 --cfg 4 --tau 1 --cfg_insertion_layer 0 \
  --prompt "a photo of a corgi on the beach" --seed 0 --save_file outputs/vanilla.jpg
# DiverseVAR (paper setting): add
  --diversevar 1 --save_file outputs/diversevar.jpg
```

In Python:

```python
from infinity.utils.diversevar import DiverseVARConfig
cfg = DiverseVARConfig(alpha=1.0, beta=0.01, alpha_hat=1.0, beta_hat=0.001, scale_indices=(2, 3))
_, _, img = infinity.autoregressive_infer_cfg(..., diversevar=cfg)   # diversevar=None -> vanilla
```

For Infinity-8B use `--model_type infinity_8b --model_path weights/infinity_8b_weights --checkpoint_type torch_shard
--vae_type 14 --vae_path weights/infinity_vae_d56_f8_14_patchify.pth --apply_spatial_patchify 1`, as in the official
Infinity code; the DiverseVAR flags are unchanged.

## Evaluation

`scripts/eval_diversevar.sh` runs all benchmarks of the paper (set `DV=0` for vanilla Infinity):

| Benchmark | Script | Data (not included) |
|---|---|---|
| GenEval | `evaluation/gen_eval/infer4eval.py` | prompts in `evaluation/gen_eval/prompts` |
| DPG-Bench | `evaluation/dpg_bench/run_dpg.sh` | `dpg_bench/` of [ELLA](https://github.com/TencentQQGYLab/ELLA) |
| COCO2014-30K, COCO2017-5K (FID, Recall, Coverage, CLIP) | `evaluation/coco_bench/` | COCO captions and images; FID / PRDC via [PyTorch-StudioGAN](https://github.com/POSTECH-CVLab/PyTorch-StudioGAN) |
| Per-prompt diversity (1000 prompts x 10 seeds) | `evaluation/diversity/` | `annotations/captions_val2017.json` |

Per-prompt diversity follows CADS: the first caption of the first 1000 COCO 2017 images, seeds 0 to 9, identical
seeds for vanilla and DiverseVAR; LPIPS / MS-SSIM / Vendi Score / DINO are computed among the 10 images of each
prompt and averaged over prompts.
