"""B0 / B1: Qwen2.5-VL on raw video frames (official-style video input), scored by our metrics.

    python -m memtok.eval.baseline_zeroshot --frames 16 --run_name b0-16
    python -m memtok.eval.baseline_zeroshot --frames 96 --run_name b0-96
    python -m memtok.eval.baseline_zeroshot --frames 96 --run_name b1 \
        --model yali30/findingdory-qwen2.5-VL-3B-finetuned --prompt_file prompts/official.txt

For B1 the prompt must be the authors' training prompt (copy it from findingdory-train into
prompts/official.txt, with {question} where the question goes); otherwise B1 is under-reported.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from memtok import paths
from memtok.data.dataset import read_jsonl
from memtok.data.video import find_video, read_frames
from memtok.eval.evaluate import append_runs_csv, split_name, split_path
from memtok.eval.metrics import score_rows

DEFAULT_PROMPT = (
    "These are {n} frames from a video recorded by a robot yesterday while it navigated a house and picked "
    "and placed objects. The frames shown have indices {indices} (out of 0-95); each frame's index is also "
    "printed in its top-left corner.\nQuestion: {question}\nAnswer only with the list of frame indices the robot "
    "should move to, in the format [[i, j], [k]] with one inner list per goal."
)
MAX_PIXELS = 360 * 420


def main():
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--split", default="val_eval_1k")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--prompt_file", default=None)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    a = ap.parse_args()
    prompt = Path(a.prompt_file).read_text() if a.prompt_file else DEFAULT_PROMPT
    run_dir = paths.runs_dir() / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                               attn_implementation="sdpa").cuda().eval()
    proc = AutoProcessor.from_pretrained(a.model)
    rows = read_jsonl(split_path(a.split))
    if a.max_rows:
        rows = rows[: a.max_rows]
    idx = np.linspace(0, 95, a.frames).round().astype(int).tolist()
    preds, ctx, vis, cache = [], 0, 0, {}
    t0 = time.time()
    for i, r in enumerate(rows):
        key = (r["split"], r["ep_id"])
        if key not in cache:
            cache.clear()
            cache[key] = [Image.fromarray(f) for f in read_frames(find_video(r["split"], r["ep_id"], r.get("video")), idx)]
        text = prompt.format(question=r["question"], n=a.frames, indices=idx)
        msgs = [{"role": "user", "content": [{"type": "video", "video": cache[key], "max_pixels": MAX_PIXELS},
                                              {"type": "text", "text": text}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        _, videos = process_vision_info(msgs)
        inp = proc(text=[chat], videos=videos, return_tensors="pt").to("cuda")
        ctx += inp["input_ids"].shape[1]
        vis += int((inp["input_ids"] == model.config.video_token_id).sum())
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False)
        ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        preds.append({"uid": r["uid"], "task_id": r.get("task_id"), "category": r.get("category"),
                      "ground_truth": r["answer"], "model_output": ans, "question": r["question"], "ep_id": r["ep_id"]})
        if (i + 1) % 50 == 0:
            print(f"[{a.run_name}] {i+1}/{len(rows)} {time.time()-t0:.0f}s last={ans!r}", flush=True)
    m = score_rows(preds)
    n = max(len(rows), 1)
    m.update(visual_tokens=vis / n, total_context_tokens=ctx / n, model=a.model, frames=a.frames)
    name = split_name(a.split)
    with open(run_dir / f"preds_{name}.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    json.dump(m, open(run_dir / f"eval_{name}.json", "w"), indent=2)
    print(json.dumps(m, indent=2))
    append_runs_csv({"run_name": a.run_name, "config": a.model, "seed": "", "M": "", "compressor": f"video-{a.frames}f",
                     "stage": "", "train_rows": 0, "split": name, **{k: m[k] for k in
                     ("exact_acc", "relaxed_acc", "parse_fail_rate", "visual_tokens", "total_context_tokens")}})


if __name__ == "__main__":
    main()
