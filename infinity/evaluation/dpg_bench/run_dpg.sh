#!/bin/bash
# DPG-Bench: inference (2x2 grids) + mPLUG-large VQA scoring.
# usage: bash evaluation/dpg_bench/run_dpg.sh <out_dir> [extra flags for infer4eval_dpg.py, e.g. --diversevar 1]
# needs: DPG_DIR = ELLA's dpg_bench folder (prompts/ and dpg_bench.csv); weights in WEIGHTS (see README)
set -e
OUT=$1; shift
DPG_DIR=${DPG_DIR:-third_party/ELLA/dpg_bench}
WEIGHTS=${WEIGHTS:-weights}
python3 evaluation/dpg_bench/infer4eval_dpg.py \
    --pn 1M --model_type infinity_2b --model_path $WEIGHTS/infinity_2b_reg.pth \
    --vae_type 32 --vae_path $WEIGHTS/infinity_vae_d32reg.pth --text_encoder_ckpt $WEIGHTS/flan-t5-xl \
    --add_lvl_embeding_only_first_block 1 --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
    --use_scale_schedule_embedding 0 --use_bit_label 1 --text_channels 2048 --apply_spatial_patchify 0 \
    --cfg 4 --tau 1 --cfg_insertion_layer 0 --checkpoint_type torch \
    --prompt_path $DPG_DIR/prompts --outdir $OUT/images "$@"
accelerate launch --num_machines 1 --num_processes ${PROCESSES:-1} --mixed_precision fp16 --main_process_port ${PORT:-29500} \
    evaluation/dpg_bench/compute_dpg_bench.py --image-root-path $OUT/images --resolution 1024 \
    --csv $DPG_DIR/dpg_bench.csv --res-path $OUT/results.txt --pic-num 4 --vqa-model mplug
