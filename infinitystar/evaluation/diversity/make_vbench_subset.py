"""Sample N unique VBench prompts (official refined prompt for generation, short prompt for scoring).

  python evaluation/diversity/make_vbench_subset.py evaluation/VBench_rewrited_prompt.json outputs/vbench50.json outputs/vbench50_caps.json

The second output is a COCO-style caption file, so the image metrics in this folder can be reused on video frames.
"""
import json
import random
import sys

if __name__ == "__main__":
    src, out_json, caps_json = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    seen, uniq = set(), []
    for e in json.load(open(src, encoding="utf-8")):
        if e["prompt_en"] not in seen:
            seen.add(e["prompt_en"])
            uniq.append(e)
    random.Random(0).shuffle(uniq)
    sel = [{"idx": i, "prompt_en": e["prompt_en"], "refined": e["refined_prompt"], "dimension": e["dimension"]}
           for i, e in enumerate(uniq[:n])]
    json.dump(sel, open(out_json, "w", encoding="utf-8"), indent=1)
    json.dump({"annotations": [{"image_id": e["idx"], "id": e["idx"], "caption": e["prompt_en"]} for e in sel]},
              open(caps_json, "w", encoding="utf-8"))
    print(f"{len(uniq)} unique prompts -> {len(sel)} selected")
