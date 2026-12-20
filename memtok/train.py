"""Two-stage training from one script.

    python -m memtok.train --config configs/gate.yaml --seed 0 --run_name gate-s0

Stage 1: compressor (+ timestep emb, aux heads) only, LLM frozen.
Stage 2: compressor + LoRA on the LLM.
Writes $MEMTOK_ROOT/runs/<run_name>/{config.yaml, train_log.jsonl, ckpt/, preds_*.jsonl, eval_*.json}
and appends one row to results/runs.csv.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from memtok import paths
from memtok.config import load_config
from memtok.data.dataset import MemTokDataset
from memtok.eval.evaluate import append_runs_csv, run_eval, split_name, split_path
from memtok.models.memtok_model import MemTokModel, load_qwen


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


@torch.no_grad()
def heldout_loss(model, loader, max_batches=0):
    model.eval()
    tot, n = 0.0, 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        out = model(b)
        tot += float(out["lm_loss"]) * out["n_tokens"]
        n += out["n_tokens"]
    model.train()
    return tot / max(n, 1)


def make_loader(ds, builder, bs, shuffle, seed, workers):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=g, num_workers=workers,
                      collate_fn=builder.collate, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, worker_init_fn=lambda w: np.random.seed(seed + w))


def train(cfg, seed, run_name, model=None, device=None, init_from=None):
    set_seed(seed)
    run_dir = paths.runs_dir() / run_name
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "seed": seed, "run_name": run_name}, f, sort_keys=False)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        dec, head, tok = load_qwen(cfg, device)
        model = MemTokModel(cfg, dec, head, tok)
    model.to(device)
    if init_from:
        model.load(init_from, load_lora=False)
    if cfg["model"].get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()
    model.train()

    d = cfg["data"]
    workers = d.get("num_workers", 4) if device != "cpu" else 0
    ds = MemTokDataset(split_path(d["train_split"]), model.builder, d["num_frames"], max_rows=d.get("max_train_rows", 0),
                       features_root=None)
    loader = make_loader(ds, model.builder, cfg["batch"]["per_device"], True, seed, workers)
    ev_loader = None
    if cfg["eval"].get("heldout_loss", True) and d.get("eval_split"):
        ev_ds = MemTokDataset(split_path(d["eval_split"]), model.builder, d["num_frames"])
        ev_loader = make_loader(ev_ds, model.builder, cfg["batch"]["per_device"], False, seed, workers)

    # data-dependent gain init: output RMS = raw feature RMS
    if not init_from:
        first = next(iter(make_loader(ds, model.builder, cfg["batch"]["per_device"], False, seed, 0)))
        with model._autocast():
            f0 = first["feats"].to(device)
            g = model.encoder.compressor.init_gain_(f0.float() if device == "cpu" else f0.to(torch.bfloat16))
        print(f"[init] compressor gain = {g:.4f}", flush=True)

    log_f = open(run_dir / "train_log.jsonl", "a")
    accum = cfg["batch"]["grad_accum"]
    o = cfg["optim"]
    t_start = time.time()
    global_step = 0
    summary = {}
    stages = cfg.get("stages", [1, 2])
    for stage in stages:
        sc = cfg[f"stage{stage}"]
        if stage == 1:
            groups = [{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": sc["lr"]}]
        else:
            if not model.lora:
                n = model.add_lora(**sc["lora"])
                print(f"[stage2] LoRA on {n} modules", flush=True)
                model.to(device)
                if cfg["model"].get("gradient_checkpointing", True):
                    model.decoder.enable_input_require_grads() if hasattr(model.decoder, "enable_input_require_grads") else None
            lora_params = [p for n_, p in model.decoder.named_parameters() if p.requires_grad]
            groups = [{"params": list(model.encoder.parameters()), "lr": sc["lr_compressor"]},
                      {"params": lora_params, "lr": sc["lr_lora"]}]
        n_train = sum(p.numel() for g_ in groups for p in g_["params"])
        print(f"[stage{stage}] trainable params: {n_train/1e6:.2f}M", flush=True)
        opt = torch.optim.AdamW(groups, betas=tuple(o["betas"]), weight_decay=o["weight_decay"])
        steps_per_epoch = math.ceil(len(loader) / accum)
        total = steps_per_epoch * sc["epochs"]
        warm = int(o["warmup_ratio"] * total)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warm, total))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        tok_count, t0 = 0, time.time()
        micro, acc_loss, acc_aux, acc_n = 0, 0.0, 0.0, 0
        step = 0
        for ep in range(sc["epochs"]):
            for b in loader:
                out = model(b)
                (out["loss"] / accum).backward()
                acc_loss += float(out["lm_loss"])
                acc_aux += float(out["aux_loss"]) if out["aux_loss"] is not None else 0.0
                acc_n += 1
                tok_count += int(b["attention_mask"].sum())
                micro += 1
                if micro % accum == 0:
                    params = [p for g_ in groups for p in g_["params"]]
                    gn = torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    global_step += 1
                    el = time.time() - t0
                    rec = {"stage": stage, "epoch": ep, "step": step, "global_step": global_step,
                           "loss": acc_loss / acc_n, "aux_loss": acc_aux / acc_n, "lr": sched.get_last_lr()[0],
                           "grad_norm": float(gn), "tokens_per_s": tok_count / max(el, 1e-6), "elapsed_s": el,
                           "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    if step % cfg["log"]["every_n_steps"] == 0 or step == 1:
                        print(json.dumps(rec), flush=True)
                    acc_loss, acc_aux, acc_n = 0.0, 0.0, 0
        if ev_loader is not None:
            hl = heldout_loss(model, ev_loader)
            rec = {"stage": stage, "heldout_loss": hl, "split": split_name(d["eval_split"])}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(json.dumps(rec), flush=True)
            summary[f"stage{stage}_heldout_loss"] = hl
        model.save(run_dir / "ckpt")
    log_f.close()
    train_hours = (time.time() - t_start) / 3600

    meta = {"run_name": run_name, "config": cfg.get("_config_path", ""), "seed": seed,
            "M": cfg["compressor"]["num_queries"], "compressor": cfg["compressor"]["type"] + ("-blind" if cfg.get("blind") else ""),
            "stage": max(stages), "train_rows": len(ds), "train_hours": round(train_hours, 3)}
    json.dump({**meta, **summary}, open(run_dir / "run_meta.json", "w"), indent=2)
    if cfg["eval"].get("generate", True) and d.get("eval_split"):
        m = run_eval(model, d["eval_split"], run_dir, cfg["eval"]["max_new_tokens"])
        append_runs_csv({**meta, "split": split_name(d["eval_split"]),
                         **{k: m[k] for k in ("exact_acc", "relaxed_acc", "parse_fail_rate", "visual_tokens", "total_context_tokens")}})
    return model, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--init_from", default=None, help="ckpt dir whose memory_encoder.pt initialises the compressor")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["_config_path"] = a.config
    train(cfg, a.seed, a.run_name, init_from=a.init_from)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
