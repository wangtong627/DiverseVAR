#!/bin/bash
# FID / Precision / Recall / Density / Coverage with PyTorch-StudioGAN (https://github.com/POSTECH-CVLab/PyTorch-StudioGAN).
# usage: bash evaluation/coco_bench/run_eval_fid.sh <real_image_dir> <generated_image_dir> <result_txt>
#   real images: COCO2014-30K or COCO2017-5K reference images (StudioGAN expects <dir>/<class>/*.jpg, use one class folder)
#   StudioGAN:   set STUDIOGAN to the cloned repository
set -e
STUDIOGAN=${STUDIOGAN:-third_party/PyTorch-StudioGAN}
REAL=$1; FAKE=$2; OUT=$3
mkdir -p "$(dirname "$OUT")"
python3 $STUDIOGAN/src/evaluate.py -metrics fid prdc --dset1 "$REAL" --dset2 "$FAKE" --save_result_path "$OUT"
