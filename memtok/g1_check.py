"""Gate G1 on the real Qwen2.5-VL-3B with random features shaped like real ones ([96, 64, 2048]).

    python -m memtok.g1_check --config configs/gate.yaml
"""
import argparse
import json
import math

import torch

from memtok.config import load_config
from memtok.models.memtok_model import MemTokModel, load_qwen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gate.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dec, head, tok = load_qwen(cfg, "cuda")
    model = MemTokModel(cfg, dec, head, tok).to("cuda")
    model.enable_gradient_checkpointing()
    T = cfg["data"]["num_frames"]
    items = []
    for q, ans in [("Where did you put the red mug?", "[[12, 13], [40]]"), ("Which frame shows the sofa?", "[[5]]")]:
        x = model.builder.encode(q, ans)
        x["feats"] = (torch.randn(T, 64, 2048) * 0.5).half()
        items.append(x)
    batch = model.builder.collate(items)
    torch.cuda.reset_peak_memory_stats()
    out = model(batch)
    out["loss"].backward()
    gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in model.encoder.parameters() if p.grad is not None))
    frozen = all(not p.requires_grad for p in model.decoder.parameters()) and all(not p.requires_grad for p in model.lm_head.parameters())
    res = {"loss": float(out["loss"]), "loss_finite": bool(torch.isfinite(out["loss"])), "compressor_grad_norm": gn,
           "grad_ok": gn > 0 and math.isfinite(gn), "qwen_frozen": frozen, "seq_len": int(batch["input_ids"].shape[1]),
           "placeholders_per_row": model.builder.n_mem, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
    res["G1_pass"] = res["loss_finite"] and res["grad_ok"] and res["qwen_frozen"]
    print(json.dumps(res, indent=2))
    if not res["G1_pass"]:
        raise SystemExit("G1 FAILED")


if __name__ == "__main__":
    main()
