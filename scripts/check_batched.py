import time
import torch
from memtok import paths
from memtok.config import load_config
from memtok.data.dataset import MemTokDataset
from memtok.eval.evaluate import split_path
from memtok.eval.generate import greedy_answer, greedy_answers
from memtok.models.memtok_model import MemTokModel, load_qwen

run_dir = paths.runs_dir() / "gate-s0"
cfg = load_config(run_dir / "config.yaml")
dec, head, tok = load_qwen(cfg)
model = MemTokModel(cfg, dec, head, tok).to(dec.device if hasattr(dec, "device") else "cuda")
model.load(run_dir / "ckpt")
model.encoder.to(model.device)
model.eval()
ds = MemTokDataset(split_path("data/splits/gate_heldout_200.jsonl"), model.builder, cfg["data"]["num_frames"], with_answer=False, max_rows=32)
items = [ds[i] for i in range(len(ds))]
t0 = time.time()
singles = [greedy_answer(model, model.builder.collate([x]), 320) for x in items]
t_single = time.time() - t0
t0 = time.time()
batched = greedy_answers(model, model.builder.collate(items), 320)
t_batched = time.time() - t0
same = sum(a == b for a, b in zip(singles, batched))
print(f"identical {same}/{len(items)}  single {t_single:.0f}s  batched {t_batched:.0f}s  speedup {t_single / t_batched:.1f}x")
for a, b in zip(singles, batched):
    if a != b:
        print("DIFF single:", a[:90], "\n     batched:", b[:90])
        break
