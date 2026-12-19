<div align="center">
<h1> 🌟 DiverseVAR </h1>
<h3>Hidden in Plain Sight: Recovering Latent Generative Diversity in Visual Autoregressive Models</h3>

[Tong Wang](https://wangtong627.github.io/)<sup>1,2,†</sup>, [Senmao Li](https://sen-mao.github.io/)<sup>2,3,†</sup>, [Guanyu Yang](https://cs.seu.edu.cn/gyyang/main.htm)<sup>1,*</sup>, [Nian Liu](https://sites.google.com/site/liunian228/)<sup>2</sup>, [Kai Wang](https://wangkai930418.github.io/)<sup>4,5</sup>,
<br>
[Yaxing Wang](https://yaxingwang.github.io/)<sup>6,*</sup>, [Abdelrahman M Shaker](https://amshaker.github.io/)<sup>2</sup>, [Salman Khan](https://salman-h-khan.github.io/)<sup>2,7</sup>, [Fahad Shahbaz Khan](https://sites.google.com/view/fahadkhans/home)<sup>2,8</sup>

<sup>1</sup> Southeast University, <sup>2</sup> MBZUAI, <sup>3</sup> Nankai University, <sup>4</sup> City University of Hong Kong (Dongguan), <sup>5</sup> City University of Hong Kong,
<br>
<sup>6</sup> Jilin University, <sup>7</sup> Australian National University, <sup>8</sup> Linköping University

<sup>†</sup> Equal contribution &nbsp; <sup>*</sup> Corresponding authors

**ICLR 2027**

[![arXiv](assets/badges/arxiv.svg)](https://arxiv.org/abs/2511.17074)
[![Website](assets/badges/website.svg)](https://wangtong627.github.io/DiverseVAR)
</div>

<p align="center">
    <img src="https://i.imgur.com/waxVImv.png" alt="DiverseVAR">
</p>

## 📣 Announcement

* **[2026/12]** DiverseVAR is accepted to **ICLR 2027**. The code for Infinity (text-to-image) and InfinityStar (text-to-video) is released, together with all evaluation scripts. 🚀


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

| Folder | Model | Task | Based on |
| :---: | :---: | :---: | :---: |
| [`infinity/`](infinity/) | Infinity-2B / 8B | text-to-image (main paper) | [FoundationVision/Infinity](https://github.com/FoundationVision/Infinity) |
| [`infinitystar/`](infinitystar/) | InfinityStar-8B 480p | text-to-video (Appendix) | [FoundationVision/InfinityStar](https://github.com/FoundationVision/InfinityStar) |

Each folder is a self-contained copy of the official inference code with DiverseVAR added; see its README for the
environment, checkpoints, and commands (checkpoints are not included in this repository). The operators are in
`infinity/utils/diversevar.py`, and the model changes only in a few lines marked `DiverseVAR` in
`infinity/models/infinity.py`. With DiverseVAR disabled, the code reproduces the official outputs exactly.

```bash
cd infinity
python tools/run_infinity.py --pn 1M --model_type infinity_2b --model_path weights/infinity_2b_reg.pth \
  --vae_type 32 --vae_path weights/infinity_vae_d32reg.pth --text_encoder_ckpt weights/flan-t5-xl \
  --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
  --use_scale_schedule_embedding 0 --use_bit_label 1 --cfg 4 --tau 1 --cfg_insertion_layer 0 \
  --prompt "a photo of a corgi on the beach" --seed 0 --save_file outputs/diversevar.jpg --diversevar 1
```

The code uses the notation of the paper: SSR $\hat{\sigma}=\alpha e^{-\beta\sigma}\sigma$ and SAR $\tilde{\sigma}=\hat{\alpha} e^{\hat{\beta}\hat{\sigma}}\hat{\sigma}$.

| Paper | Code (`DiverseVARConfig` / flag) | Infinity default | InfinityStar default |
| :---: | :---: | :---: | :---: |
| $\alpha$ (SSR) | `alpha` / `--dv_alpha` | 1.0 | 1.0 |
| $\beta$ (SSR) | `beta` / `--dv_beta` | 0.01 | 0.80 (normalized) |
| $\hat{\alpha}$ (SAR) | `alpha_hat` / `--dv_alpha_hat` | 1.0 | 1.0 |
| $\hat{\beta}$ (SAR) | `beta_hat` / `--dv_beta_hat` | 0.001 | 0.040 (normalized) |
| scales $l_i$ | `scale_indices` / `--dv_scales` (0-based) | 2, 3 (the 4×4 and 6×6 scales) | 2 to 6 of the first clip |
| blocks $b_i$ | `block_chunks` / `--dv_blocks` | all 8 chunks | all chunks |
| $\sigma/\sigma_{\max}$ | `normalize` / `--dv_normalize` | off | on |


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
