"""End-to-end: train() stage 1 + stage 2 + eval on tiny fake data (CPU)."""
import json

import torch

from tests.fakes import tiny_cfg, tiny_model


def test_train_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMTOK_ROOT", str(tmp_path))
    import memtok.eval.evaluate as ev
    monkeypatch.setattr(ev, "append_runs_csv", lambda row: (tmp_path / "runs.csv").write_text(json.dumps(row)))
    import memtok.train as tr
    monkeypatch.setattr(tr, "append_runs_csv", ev.append_runs_csv)
    (tmp_path / "features" / "train").mkdir(parents=True)
    rows = []
    for ep in range(3):
        torch.save({"feats": torch.randn(6, 64, 64).half(), "ep_id": ep}, tmp_path / "features" / "train" / f"ep_id_{ep}.pt")
        for q in range(4):
            rows.append({"uid": f"train_{ep}_{q}", "split": "train", "ep_id": ep, "question": f"q{q}?",
                         "answer": f"[[{ep}, {q}]]", "task_id": "t", "category": "c"})
    sp = tmp_path / "s.jsonl"
    sp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = tiny_cfg(**{"data.train_split": str(sp), "data.eval_split": str(sp), "stages": [1, 2],
                      "batch.per_device": 2, "batch.grad_accum": 2, "eval.max_new_tokens": 8,
                      "stage1.epochs": 1, "stage2.epochs": 1})
    cfg["stage2"]["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0}
    m = tiny_model(cfg)
    tr.train(cfg, 0, "smoke", model=m, device="cpu")
    rd = tmp_path / "runs" / "smoke"
    log = [json.loads(l) for l in open(rd / "train_log.jsonl")]
    assert any(r.get("stage") == 2 and "loss" in r for r in log)
    assert (rd / "ckpt" / "memory_encoder.pt").exists() and (rd / "ckpt" / "lora").exists()
    assert json.load(open(rd / "eval_s.json"))["n"] == len(rows)
