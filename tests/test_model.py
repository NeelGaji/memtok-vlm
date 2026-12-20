import math

import torch

from memtok.eval.generate import greedy_answer
from tests.fakes import random_batch, tiny_cfg, tiny_model


def test_placeholders_and_labels():
    cfg = tiny_cfg()
    m = tiny_model(cfg)
    b = random_batch(m)
    T, M = cfg["data"]["num_frames"], cfg["compressor"]["num_queries"]
    assert int((b["input_ids"][0] == m.builder.mem_id).sum()) == T * M
    # only answer tokens + <|im_end|> carry labels
    ans = m.builder.answer_ids("[[1, 2], [4]]")
    lab = b["labels"][0][b["labels"][0] != -100].tolist()
    assert lab == ans


def test_no_tags_variant():
    m = tiny_model(tiny_cfg(**{"temporal.text_tags": False}))
    assert "0:" not in m.builder.tok.decode(m.builder.memory)


def test_g1_forward_backward_frozen_llm():
    """Gate G1 on a tiny random Qwen: finite loss, grads reach compressor, LLM frozen."""
    m = tiny_model(tiny_cfg())
    out = m(random_batch(m))
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    gn = math.sqrt(sum(p.grad.pow(2).sum().item() for p in m.encoder.parameters() if p.grad is not None))
    assert gn > 0 and math.isfinite(gn)
    assert all(not p.requires_grad for p in m.decoder.parameters())
    assert all(not p.requires_grad for p in m.lm_head.parameters())


def test_blind_ignores_features():
    m = tiny_model(tiny_cfg(blind=True))
    m.eval()
    b1 = random_batch(m)
    b2 = dict(b1)
    b2["feats"] = torch.randn_like(b1["feats"].float()).half()
    with torch.no_grad():
        assert torch.allclose(m(b1)["loss"], m(b2)["loss"])


def test_lora_regex_and_generate():
    m = tiny_model(tiny_cfg())
    n = m.add_lora(r=4, alpha=8, dropout=0.0)
    assert n == 2 * 7  # 2 layers x (q,k,v,o,gate,up,down)
    trainable = [k for k, p in m.decoder.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in k for k in trainable)
    m.eval()
    b = m.builder.collate([{**m.builder.encode("q?", None), "feats": random_batch(m, 1)["feats"][0]}])
    s = greedy_answer(m, b, max_new_tokens=5)
    assert isinstance(s, str)


def test_kv_decode_matches_full_forward():
    """Greedy KV-cache decode must equal argmax of a fresh full forward at each step."""
    m = tiny_model(tiny_cfg())
    m.eval()
    feats = random_batch(m, 1)["feats"][0]
    b = m.builder.collate([{**m.builder.encode("q?", None), "feats": feats}])
    s = greedy_answer(m, b, max_new_tokens=6)
    gen_ids = m.builder.tok(s)["input_ids"]
    # recompute step by step without cache
    ids = b["input_ids"][0].tolist()
    ref = []
    with torch.no_grad():
        for _ in range(len(gen_ids)):
            bb = m.builder.collate([{"input_ids": ids, "labels": [-100] * len(ids), "question_ids": b["question_ids"][0].tolist(),
                                     "feats": feats}])
            emb, pos, _ = m.build_inputs(bb)
            h = m.decoder(inputs_embeds=emb, position_ids=pos, attention_mask=bb["attention_mask"], use_cache=False).last_hidden_state
            nxt = int(m.lm_head(h[:, -1]).argmax(-1))
            ref.append(nxt)
            ids = ids + [nxt]
    assert ref == gen_ids


def test_batched_decode_matches_single():
    """Batched left-aligned decoding must reproduce one-at-a-time greedy outputs, despite different prompt lengths."""
    from memtok.eval.generate import greedy_answers

    m = tiny_model(tiny_cfg())
    m.eval()
    feats = random_batch(m, 3)["feats"]
    questions = ["q?", "a much longer question about the kettle?", "where?"]
    items = [{**m.builder.encode(q, None), "feats": feats[i]} for i, q in enumerate(questions)]
    singles = [greedy_answer(m, m.builder.collate([x]), max_new_tokens=8) for x in items]
    assert greedy_answers(m, m.builder.collate(items), max_new_tokens=8) == singles
