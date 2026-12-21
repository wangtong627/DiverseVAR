

https://github.com/user-attachments/assets/b1773fd7-4913-40f7-a3c8-1191b8ee935e

<div align="center">
<h1> 🌟 DiverseVAR </h1>
<h3>Hidden in Plain Sight: Recovering Latent Generative Diversity in Visual Autoregressive Models</h3>

[Tong Wang](https://wangtong627.github.io/)<sup>1,2,†</sup>, [Senmao Li](https://sen-mao.github.io/)<sup>2,3,†</sup>, [Guanyu Yang](https://cs.seu.edu.cn/gyyang/main.htm)<sup>1,&#42;</sup>, [Nian Liu](https://sites.google.com/site/liunian228/)<sup>4</sup>, [Kai Wang](https://wangkai930418.github.io/)<sup>5,6</sup>,
<br>
[Yaxing Wang](https://yaxingwang.github.io/)<sup>7,&#42;</sup>, [Abdelrahman M Shaker](https://amshaker.github.io/)<sup>2</sup>, [Salman Khan](https://salman-h-khan.github.io/)<sup>2,8</sup>, [Fahad Shahbaz Khan](https://sites.google.com/view/fahadkhans/home)<sup>2,9</sup>

<sup>1</sup> Southeast University, <sup>2</sup> MBZUAI, <sup>3</sup> Nankai University, <sup>4</sup> WiSOMNi Co., LTD, <sup>5</sup> City University of Hong Kong (Dongguan), <sup>6</sup> City University of Hong Kong, <sup>7</sup> Jilin University, <sup>8</sup> Australian National University, <sup>9</sup> Linköping University

<sup>†</sup> Equal contribution &nbsp; <sup>&#42;</sup> Corresponding authors

**ICLR 2027**

[![arXiv](assets/badges/arxiv.svg)](https://arxiv.org/abs/2511.17074)
[![Website](assets/badges/website.svg)](https://wangtong627.github.io/DiverseVAR)
</div>

<p align="center">
    <img src="https://i.imgur.com/waxVImv.png" alt="DiverseVAR">
</p>

## 📣 Announcement

* **[2026/12]** DiverseVAR is accepted to **ICLR 2027**. The code for Infinity (text-to-image) and InfinityStar (text-to-video) is released, together with all evaluation scripts. 🚀
* **[2026/12]** Released a 1-minute overview video of DiverseVAR.


## 🎬 Video


https://github.com/user-attachments/assets/fbcf213f-1652-48ac-b04d-3fb31e093f0e


<p align="center">
    <a href="assets/video/DiverseVAR_promo_60s_16x9.mp4">
        <img src="assets/video/poster.jpg" alt="DiverseVAR overview video (click to play)" width="80%">
    </a>
</p>
<p align="center"><em>A 1-minute overview of DiverseVAR (click to play).</em></p>


## 💡 Introduction

We introduce **DiverseVAR**, a simple yet highly effective approach to restore the **generative diversity** of **Visual Autoregressive (VAR)** models **without any additional training**.

Despite their advantages in inference efficiency and image quality, VAR models frequently suffer from the well-known "**diversity collapse**," leading to a reduction in output variability, analogous to that observed in few-step distilled diffusion models. Through a thorough analysis of pre-trained VAR models, we found that:

* **Structure formation predominantly occurs in the early scales**.
* **Diversity is primarily governed by a "pivotal component" within these early scales**.

DiverseVAR leverages these findings by strategically intervening on the pivotal components during the inference process to unlock the inherent generative potential of VAR models.



## 🛠️ Method Overview

The DiverseVAR framework introduces two complementary, training-free regularization steps during inference, both focusing on the manipulation of the pivotal components:

1.  **Soft-Suppression Regularization (SSR):**
    * Applied to the model's **input feature map ($\tilde{F}_{k-1}$)** at early scales.
    * Mitigates diversity collapse by suppressing the dominant singular values (our proxy for the pivotal component).

2.  **Soft-Amplification Regularization (SAR):**
    * Applied to the model's **output feature map ($\hat{F}_{k}^{o}$)**.
    * Aims to further promote controlled diversity and improve image-text alignment, especially for numerical attributes.

This training-free framework effectively boosts generative diversity while maintaining high-fidelity synthesis and faithful semantic alignment.

<div align="center">
    <img src="Framework_DiverseVAR.png" alt="Overall Framework of DiverseVAR">
    <br>
    <em>Figure 1. The overall framework of DiverseVAR. Diversity is encouraged at early scales while the standard VAR inference is preserved at later scales.</em>
</div>


## 🖼️ Qualitative Results

The figure below illustrates the enhanced generative diversity achieved by our DiverseVAR (2nd and 4th rows) compared to the vanilla VAR models (1st and 3rd rows). Our method produces a wider variety of realistic images while preserving high-quality and strong text-image alignment.

<div align="center">
    <img src="DiverseVAR.png" alt="DiverseVAR Qualitative Results">
    <br>
    <em>Figure 2. Multiple generation samples from the vanilla VAR models (1st and 3rd rows) and our DiverseVAR (2nd and 4th rows).</em>
</div>

The text prompts used are: "A man in a clown mask eating a donut", "A cat wearing a Halloween costume", "Golden Gate Bridge at sunset, glowing sky, .", "A palace under the sunset", "A cool astronaut floating in space", and "A cat riding a skateboard down a hill".



## 📊 Quantitative Results (COCO Benchmarks)

The table below demonstrates that our DiverseVAR significantly improves diversity metrics ($\text{Recall} \uparrow$, $\text{Cov.} \uparrow$, $\text{FID} \downarrow$) while maintaining comparable $\text{CLIPScore} (\text{CLIP} \uparrow)$ on the COCO2014-30K and COCO2017-5K benchmarks.

| Dataset | Method | Recall $\uparrow$ | Cov. $\uparrow$ | FID $\downarrow$ | CLIP $\uparrow$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **COCO2014-30K** | Infinity-2B | 0.316 | 0.651 | 28.48 | 0.313 |
| | **+Ours (DiverseVAR)** | **0.385** | **0.690** | **22.96** | 0.313 |
| | Infinity-8B | 0.451 | 0.740 | 18.79 | 0.319 |
| | **+Ours (DiverseVAR)** | **0.497** | **0.748** | **14.26** | 0.315 |
| **COCO2017-5K** | Infinity-2B | 0.408 | 0.832 | 39.01 | 0.313 |
| | **+Ours (DiverseVAR)** | **0.480** | **0.860** | **33.39** | 0.313 |
| | Infinity-8B | 0.563 | 0.892 | 29.47 | 0.319 |
| | **+Ours (DiverseVAR)** | **0.585** | 0.892 | **25.01** | 0.316 |

$\uparrow$: Higher is better. $\downarrow$: Lower is better.


## 🚀 Code

### 📂 Repository Structure

| Folder | Model | Task | Based on |
| :---: | :---: | :---: | :---: |
| [`infinity/`](infinity/) | Infinity-2B / 8B | text-to-image (main paper) | [FoundationVision/Infinity](https://github.com/FoundationVision/Infinity) |
| [`infinitystar/`](infinitystar/) | InfinityStar-8B 480p | text-to-video (Appendix) | [FoundationVision/InfinityStar](https://github.com/FoundationVision/InfinityStar) |

Each folder is a self-contained copy of the official inference code with DiverseVAR added. Only a few files change:

```
DiverseVAR/
├── infinity/
│   ├── infinity/utils/diversevar.py        # SSR / SAR operators + DiverseVARConfig (paper notation)
│   ├── infinity/models/infinity.py         # autoregressive_infer_cfg(..., diversevar=None)
│   ├── tools/run_infinity.py               # --diversevar / --dv_* command-line flags
│   ├── tools/infinity_cli.py               # shared loading / generation helper
│   ├── evaluation/gen_eval/                # GenEval
│   ├── evaluation/dpg_bench/               # DPG-Bench
│   ├── evaluation/coco_bench/              # COCO2014-30K / COCO2017-5K: FID, Recall, Coverage, CLIP
│   ├── evaluation/diversity/               # per-prompt LPIPS, MSS, Vendi, DINO, CLIP, ImageReward
│   └── scripts/eval_diversevar.sh          # end-to-end evaluation
└── infinitystar/
    ├── infinity/utils/diversevar.py        # same operators
    ├── infinity/models/infinity.py         # ar_infer_infinity_elegant: DiverseVAR via args.diversevar
    ├── tools/gen_video_multiseed.py        # multi-seed 480p text-to-video generation
    └── evaluation/diversity/               # VBench subset, frame extraction, per-prompt metrics
```

With DiverseVAR disabled, the code reproduces the official Infinity / InfinityStar outputs exactly. We verified that this
release produces pixel-identical images and videos to the code used for the paper.

### 🔧 Installation

```bash
git clone https://github.com/wangtong627/DiverseVAR.git
cd DiverseVAR/infinity            # or DiverseVAR/infinitystar

conda create -n diversevar python=3.10 -y
conda activate diversevar
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt   # includes flash_attn

# only for evaluation
pip install lpips image-reward accelerate modelscope pytorch_lightning
pip install git+https://github.com/openai/CLIP.git
```

We tested the code with Python 3.10 and PyTorch 2.5.1 on NVIDIA A100 (40 GB) GPUs.

### 📦 Model Weights

Weights are **not** included in this repository. Download them into `weights/` (Infinity) or a checkpoint folder passed
via `--checkpoints_dir` (InfinityStar):

| Model | File | Source |
| :---: | :---: | :---: |
| Infinity-2B | `infinity_2b_reg.pth` | [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/blob/main/infinity_2b_reg.pth) |
| Infinity-2B VAE | `infinity_vae_d32reg.pth` | [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/blob/main/infinity_vae_d32reg.pth) |
| Infinity-8B | `infinity_8b_weights/` | [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/tree/main/infinity_8b_weights) |
| Infinity-8B VAE | `infinity_vae_d56_f8_14_patchify.pth` | [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/tree/main) |
| Text encoder (Infinity) | `flan-t5-xl/` | [google/flan-t5-xl](https://huggingface.co/google/flan-t5-xl) |
| InfinityStar-8B 480p | `infinitystar_8b_480p_weights/`, `infinitystar_videovae.pth`, `text_encoder/flan-t5-xl-official/` | [FoundationVision/InfinityStar](https://huggingface.co/FoundationVision/InfinityStar) |

Evaluation models:

| Metric | Model | Source |
| :---: | :---: | :---: |
| GenEval | Mask2Former (Swin-S) | see [`infinity/evaluation/README.md`](infinity/evaluation/README.md) |
| DPG-Bench | mPLUG-large VQA | `damo/mplug_visual-question-answering_coco_large_en` (ModelScope) |
| FID / Recall / Coverage | Inception-V3 | [PyTorch-StudioGAN](https://github.com/POSTECH-CVLab/PyTorch-StudioGAN) |
| CLIP Score | ViT-B/32 | [openai/CLIP](https://github.com/openai/CLIP) |
| MSS / Vendi Score | SSCD `sscd_disc_mixup.torchscript.pt` | [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection) |
| DINO structural distance | `facebook/dino-vitb16` | [Hugging Face](https://huggingface.co/facebook/dino-vitb16) |
| ImageReward | ImageReward-v1.0 | [THUDM/ImageReward](https://github.com/THUDM/ImageReward) |
| LPIPS | AlexNet | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) |

### ⚡ Quick Start (Text-to-Image)

```bash
cd infinity
MODEL="--pn 1M --model_type infinity_2b --model_path weights/infinity_2b_reg.pth \
  --vae_type 32 --vae_path weights/infinity_vae_d32reg.pth --text_encoder_ckpt weights/flan-t5-xl \
  --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
  --use_scale_schedule_embedding 0 --use_bit_label 1 --cfg 4 --tau 1 --cfg_insertion_layer 0"

# vanilla Infinity-2B
python tools/run_infinity.py $MODEL --prompt "A cat wearing a Halloween costume" --seed 0 --save_file outputs/vanilla.jpg
# DiverseVAR (paper setting)
python tools/run_infinity.py $MODEL --prompt "A cat wearing a Halloween costume" --seed 0 --save_file outputs/diversevar.jpg --diversevar 1
```

For Infinity-8B, replace the model flags with
`--model_type infinity_8b --model_path weights/infinity_8b_weights --checkpoint_type torch_shard --vae_type 14 --vae_path weights/infinity_vae_d56_f8_14_patchify.pth --apply_spatial_patchify 1`.

In Python:

```python
from infinity.utils.diversevar import DiverseVARConfig

dv = DiverseVARConfig(alpha=1.0, beta=0.01, alpha_hat=1.0, beta_hat=0.001, scale_indices=(2, 3))
_, _, img = infinity.autoregressive_infer_cfg(..., diversevar=dv)   # diversevar=None -> vanilla Infinity
```

The operators can also be used on any `[B, L, C]` feature map:

```python
from infinity.utils.diversevar import ssr, sar
x = ssr(x, alpha=1.0, beta=0.01)           # sigma_hat   = alpha     * exp(-beta     * sigma)     * sigma
x = block(x)
x = sar(x, alpha_hat=1.0, beta_hat=0.001)  # sigma_tilde = alpha_hat * exp( beta_hat * sigma_hat) * sigma_hat
```

### 🎛️ Hyper-parameters

The code uses the notation of the paper: SSR $\hat{\sigma}=\alpha e^{-\beta\sigma}\sigma$ on the input and SAR $\tilde{\sigma}=\hat{\alpha} e^{\hat{\beta}\hat{\sigma}}\hat{\sigma}$ on the output of every block chunk.

| Paper | Code (`DiverseVARConfig` / flag) | Infinity default | InfinityStar default |
| :---: | :---: | :---: | :---: |
| $\alpha$ (SSR) | `alpha` / `--dv_alpha` | 1.0 | 1.0 |
| $\beta$ (SSR) | `beta` / `--dv_beta` | 0.01 | 0.80 (normalized) |
| $\hat{\alpha}$ (SAR) | `alpha_hat` / `--dv_alpha_hat` | 1.0 | 1.0 |
| $\hat{\beta}$ (SAR) | `beta_hat` / `--dv_beta_hat` | 0.001 | 0.040 (normalized) |
| scales $l_i$ | `scale_indices` / `--dv_scales` (0-based) | 2, 3 (the 4×4 and 6×6 scales) | 2 to 6 of the first clip |
| blocks $b_i$ | `block_chunks` / `--dv_blocks` | all 8 chunks | all chunks |
| $\sigma/\sigma_{\max}$ | `normalize` / `--dv_normalize` | off | on |
| Top-$K$ (ablation) | `top_k` / `--dv_top_k` | all singular values | all singular values |
| SSR / SAR only (ablation) | `use_ssr`, `use_sar` / `--dv_no_ssr`, `--dv_no_sar` | both on | both on |

A larger $\beta$ gives more diversity at a small cost in quality (e.g. $\beta=0.007$ is a milder setting, see the paper).
Use `--dv_normalize 1` for models whose early-scale singular values are much larger than those of Infinity.

### 📊 Evaluation (Text-to-Image)

`infinity/scripts/eval_diversevar.sh` runs every benchmark of the paper; `DV=0` evaluates vanilla Infinity:

```bash
cd infinity
WEIGHTS=weights COCO=data/coco DV=1 bash scripts/eval_diversevar.sh
```

The individual steps are:

| Benchmark | Protocol | Command |
| :---: | :---: | :---: |
| GenEval | 553 prompts × 4 samples, rewritten prompts | `evaluation/gen_eval/infer4eval.py` + `evaluate_images.py` + `summary_scores.py` |
| DPG-Bench | 1065 prompts × 4 samples (2×2 grid), mPLUG VQA | `evaluation/dpg_bench/run_dpg.sh <out_dir> --diversevar 1` |
| COCO2014-30K | 30K captions, 1 image each | `evaluation/coco_bench/gen_coco.py --split 2014` |
| COCO2017-5K | first caption of 5K val2017 images | `evaluation/coco_bench/gen_coco.py --split 2017` |
| FID / Recall / Coverage | StudioGAN `fid prdc` | `evaluation/coco_bench/run_eval_fid.sh <real> <fake> <out.txt>` |
| CLIP Score | ViT-B/32, images resized to 256 | `evaluation/coco_bench/run_clip_score_coco201{4,7}val.py` |
| Per-prompt diversity | 1000 COCO2017 prompts × seeds 0–9 | `evaluation/diversity/gen_multiseed.py` + `eval_diversity.py` |
| Per-prompt quality | same images | `evaluation/diversity/eval_clip.py`, `eval_imagereward.py` |

Example of the per-prompt protocol (CADS):

```bash
python evaluation/diversity/gen_multiseed.py $MODEL --diversevar 1 \
  --captions data/coco/annotations/captions_val2017.json --outdir outputs/multiseed/diversevar --n_prompts 1000 --seeds 0-9
python evaluation/diversity/eval_diversity.py --dir outputs/multiseed/diversevar \
  --captions data/coco/annotations/captions_val2017.json --out outputs/metrics \
  --metrics lpips,sscd,dino --sscd weights/sscd_disc_mixup.torchscript.pt --dino facebook/dino-vitb16
```

`eval_diversity.py` computes, among the 10 images of each prompt, the mean pairwise LPIPS, the mean SSCD cosine
similarity (MSS), the Vendi Score of the SSCD similarity matrix, and the mean pairwise distance of DINO patch
self-similarity maps (structure), then averages over prompts and writes per-prompt CSV files and a summary.
`gen_multiseed.py` and `gen_coco.py` support `--start / --end` for sharding over GPUs and skip images that already exist.

Datasets (not included): COCO 2014 / 2017 captions and validation images from [cocodataset.org](https://cocodataset.org),
the DPG-Bench prompts from [ELLA](https://github.com/TencentQQGYLab/ELLA), and the GenEval prompts shipped in
`infinity/evaluation/gen_eval/prompts`.

### 🎬 Text-to-Video (InfinityStar)

DiverseVAR is applied to the early scales of the **first clip** only; later clips are generated by the unchanged model.

```bash
cd infinitystar
# 50 VBench prompts (official refined prompts)
python evaluation/diversity/make_vbench_subset.py evaluation/VBench_rewrited_prompt.json outputs/vbench50.json outputs/vbench50_caps.json
# 4 videos per prompt (seeds 0-3), 480p, 5 s
python tools/gen_video_multiseed.py --checkpoints_dir weights --prompts outputs/vbench50.json --outdir outputs/video/vanilla
python tools/gen_video_multiseed.py --checkpoints_dir weights --prompts outputs/vbench50.json --outdir outputs/video/diversevar --diversevar 1
# per-prompt metrics on frames 0, 40, 80
python evaluation/diversity/extract_frames.py outputs/video/diversevar outputs/frames 0,40,80
python evaluation/diversity/eval_diversity.py --dir outputs/frames/diversevar_f0 --captions outputs/vbench50_caps.json \
  --out outputs/metrics --n_prompts 50 --seeds 0-3 --metrics lpips,sscd,dino \
  --sscd weights/sscd_disc_mixup.torchscript.pt --dino facebook/dino-vitb16
```

CLIP Score and ImageReward are computed on the middle frame (`*_f40`) with `eval_clip.py` and `eval_imagereward.py`.
See [`infinitystar/README.md`](infinitystar/README.md) for details.


## 📄 Citation


Please cite our paper if you find this work useful for your research:

```bibtex
@inproceedings{wang2027hidden,
  title={Hidden in Plain Sight: Recovering Latent Generative Diversity in Visual Autoregressive Models},
  author={Wang, Tong and Li, Senmao and Yang, Guanyu and Liu, Nian and Wang, Kai and Wang, Yaxing and Shaker, Abdelrahman M and Khan, Salman and Khan, Fahad Shahbaz},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## 📜 License

MIT (see [LICENSE](LICENSE)). `infinity/` and `infinitystar/` contain code from Infinity and InfinityStar (MIT, Copyright (c) 2025 FoundationVision).
