"""Run a trained MemTok checkpoint on a split: writes preds_<split>.jsonl + eval_<split>.json.

    python -m memtok.eval.evaluate --run_name main-s0 --split val_eval_1k
"""
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from memtok import paths
from memtok.data.dataset import MemTokDataset
from memtok.eval.generate import greedy_answers
from memtok.eval.metrics import score_rows

RUNS_COLS = ["run_name", "branch", "git_sha", "config", "seed", "M", "compressor", "stage", "train_rows", "split",
             "exact_acc", "relaxed_acc", "parse_fail_rate", "visual_tokens", "total_context_tokens", "train_hours", "gpu"]


def split_path(split: str) -> Path:
    p = Path(split)
    if p.suffix == ".jsonl":
        return p if p.is_absolute() else paths.REPO / p
    return paths.splits_dir() / f"{split}.jsonl"


def split_name(split: str) -> str:
    return Path(split).stem


@torch.no_grad()
def run_eval(model, split, out_dir, max_new_tokens=64, max_rows=0, log_every=100, batch_size=32):
    model.eval()
    ds = MemTokDataset(split_path(split), model.builder, model.cfg["data"]["num_frames"], with_answer=False, max_rows=max_rows)
    name = split_name(split)
    out_dir = Path(out_dir)
    preds, ctx = [], 0
    t0 = time.time()
    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        ctx += sum(len(x["input_ids"]) for x in items)
        outputs = greedy_answers(model, model.builder.collate(items), max_new_tokens)
        for i, out in zip(range(start, start + len(items)), outputs):
            r = ds.rows[i]
            preds.append({"uid": r["uid"], "task_id": r.get("task_id"), "category": r.get("category"),
                          "ground_truth": r["answer"], "model_output": out, "question": r["question"], "ep_id": r["ep_id"]})
        if log_every and len(preds) // log_every != (len(preds) - len(items)) // log_every:
            print(f"[eval {name}] {len(preds)}/{len(ds)}  {time.time()-t0:.0f}s  last={out!r}", flush=True)
    metrics = score_rows(preds)
    metrics["visual_tokens"] = model.builder.n_mem
    metrics["total_context_tokens"] = ctx / max(len(ds), 1)
    metrics["eval_seconds"] = time.time() - t0
    with open(out_dir / f"preds_{name}.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    with open(out_dir / f"eval_{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[eval {name}] {json.dumps(metrics)}", flush=True)
    model.train()
    return metrics


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=paths.REPO, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def append_runs_csv(row: dict):
    path = paths.REPO / "results" / "runs.csv"
    new = not path.exists() or path.stat().st_size == 0
    row = {**row, "branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "git_sha": _git("rev-parse", "--short", "HEAD"),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    from memtok.config import load_config
    from memtok.models.memtok_model import MemTokModel, load_qwen

    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--split", default="val_eval_1k")
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--no_csv", action="store_true")
    a = ap.parse_args()
    run_dir = paths.runs_dir() / a.run_name
    cfg = load_config(run_dir / "config.yaml")
    dec, head, tok = load_qwen(cfg)
    model = MemTokModel(cfg, dec, head, tok).to(dec.device if hasattr(dec, "device") else "cuda")
    model.load(run_dir / "ckpt")
    model.encoder.to(model.device)
    m = run_eval(model, a.split, run_dir, cfg["eval"]["max_new_tokens"], a.max_rows)
    if not a.no_csv:
        meta = json.load(open(run_dir / "run_meta.json")) if (run_dir / "run_meta.json").exists() else {}
        append_runs_csv({**meta, "split": split_name(a.split), **{k: m[k] for k in
                         ("exact_acc", "relaxed_acc", "parse_fail_rate", "visual_tokens", "total_context_tokens")}})


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
