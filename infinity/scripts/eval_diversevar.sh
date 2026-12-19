#!/bin/bash
# End-to-end evaluation of Infinity-2B, vanilla vs. DiverseVAR.
#   bash scripts/eval_diversevar.sh            # DiverseVAR (paper setting)
#   DV=0 bash scripts/eval_diversevar.sh       # vanilla Infinity
# Paths below are placeholders; see README.md for how to obtain each asset.
set -e
DV=${DV:-1}
WEIGHTS=${WEIGHTS:-weights}
COCO=${COCO:-data/coco}                    # annotations/captions_val2017.json, captions_val2014.txt, reference images
OUT=${OUT:-outputs/infinity_2b_dv${DV}}
MODEL="--pn 1M --model_type infinity_2b --model_path $WEIGHTS/infinity_2b_reg.pth --vae_type 32 \
  --vae_path $WEIGHTS/infinity_vae_d32reg.pth --text_encoder_ckpt $WEIGHTS/flan-t5-xl \
  --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
  --use_scale_schedule_embedding 0 --use_bit_label 1 --text_channels 2048 --apply_spatial_patchify 0 \
  --cfg 4 --tau 1 --cfg_insertion_layer 0 --checkpoint_type torch"
# DiverseVAR, paper setting: SSR (alpha=1, beta=0.01) and SAR (alpha_hat=1, beta_hat=0.001) on all 8 block chunks
# of the 4x4 and 6x6 scales (scale indices 2, 3).
DVARGS="--diversevar $DV --dv_alpha 1.0 --dv_beta 0.01 --dv_alpha_hat 1.0 --dv_beta_hat 0.001 --dv_scales 2,3"

# 1) GenEval (official Infinity protocol: rewritten prompts, 4 samples per prompt)
python3 evaluation/gen_eval/infer4eval.py $MODEL $DVARGS --outdir $OUT/gen_eval/images --rewrite_prompt 1
python3 evaluation/gen_eval/evaluate_images.py $OUT/gen_eval/images --outfile $OUT/gen_eval/results/det.jsonl \
  --model-config evaluation/gen_eval/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py \
  --model-path $WEIGHTS/mask2former
python3 evaluation/gen_eval/summary_scores.py $OUT/gen_eval/results/det.jsonl > $OUT/gen_eval/results/res.txt

# 2) DPG-Bench
WEIGHTS=$WEIGHTS bash evaluation/dpg_bench/run_dpg.sh $OUT/dpg $DVARGS

# 3) COCO2014-30K / COCO2017-5K: FID, Recall, Coverage, CLIP Score
python3 evaluation/coco_bench/gen_coco.py $MODEL $DVARGS --split 2014 --captions $COCO/captions_val2014.txt --outdir $OUT/coco2014/fake/0
python3 evaluation/coco_bench/gen_coco.py $MODEL $DVARGS --split 2017 --captions $COCO/annotations/captions_val2017.json --outdir $OUT/coco2017/fake/0
bash evaluation/coco_bench/run_eval_fid.sh $COCO/val2014_30k $OUT/coco2014/fake $OUT/coco2014/fid_prdc.txt
bash evaluation/coco_bench/run_eval_fid.sh $COCO/val2017_5k $OUT/coco2017/fake $OUT/coco2017/fid_prdc.txt
python3 evaluation/coco_bench/run_clip_score_coco2014val.py --img_folder $OUT/coco2014/fake/0 --txt_file $COCO/captions_val2014.txt --output_dir $OUT/coco2014
python3 evaluation/coco_bench/run_clip_score_coco2017val.py --img_folder $OUT/coco2017/fake/0 --json_file $COCO/annotations/captions_val2017.json --output_dir $OUT/coco2017

# 4) Per-prompt diversity (1000 COCO2017 prompts x 10 seeds) + per-prompt quality
python3 evaluation/diversity/gen_multiseed.py $MODEL $DVARGS --captions $COCO/annotations/captions_val2017.json --outdir $OUT/multiseed
python3 evaluation/diversity/eval_diversity.py --dir $OUT/multiseed --captions $COCO/annotations/captions_val2017.json \
  --out $OUT/diversity --metrics lpips,sscd,dino --sscd $WEIGHTS/sscd_disc_mixup.torchscript.pt --dino facebook/dino-vitb16
python3 evaluation/diversity/eval_clip.py --dir $OUT/multiseed --captions $COCO/annotations/captions_val2017.json \
  --out $OUT/diversity --clip_ckpt ViT-B/32 --n_prompts 1000
python3 evaluation/diversity/eval_imagereward.py --dir $OUT/multiseed --captions $COCO/annotations/captions_val2017.json \
  --out $OUT/diversity --ir_ckpt ImageReward-v1.0 --med_config $WEIGHTS/ImageReward/med_config.json --n_prompts 1000
