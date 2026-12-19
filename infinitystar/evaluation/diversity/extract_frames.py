"""Extract frames (default: first, middle, last = 0, 40, 80) from {video_dir}/p{idx}_s{seed}.mp4 into
{frames_root}/{tag}_f{t}/{idx}_{idx}_{seed}.jpg, the file layout expected by eval_diversity.py / eval_clip.py /
eval_imagereward.py (with the caption file written by make_vbench_subset.py).

  python evaluation/diversity/extract_frames.py outputs/video/diversevar outputs/video_frames 0,40,80
"""
import glob
import os
import re
import sys

import cv2

if __name__ == "__main__":
    vid_dir, frames_root = sys.argv[1:3]
    frame_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,40,80").split(",")]
    tag = os.path.basename(os.path.normpath(vid_dir))
    n = 0
    for f in sorted(glob.glob(f"{vid_dir}/p*_s*.mp4")):
        idx, seed = map(int, re.match(r"p(\d+)_s(\d+)\.mp4", os.path.basename(f)).groups())
        cap, frames = cv2.VideoCapture(f), []
        while True:
            ok, x = cap.read()
            if not ok:
                break
            frames.append(x)
        for t in frame_ids:
            d = f"{frames_root}/{tag}_f{t}"
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(f"{d}/{idx}_{idx}_{seed}.jpg", frames[min(t, len(frames) - 1)], [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    print(f"{tag}: {n} videos")
