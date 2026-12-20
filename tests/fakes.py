"""Tiny random Qwen2.5-VL + char tokenizer so the pipeline can be tested on CPU without HF downloads."""
import copy
import re

import torch

from memtok.config import load_config

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|endoftext|>"]


class CharTokenizer:
    def __init__(self):
        self.special = {s: i for i, s in enumerate(SPECIALS)}
        self.inv = {i: s for s, i in self.special.items()}
        self.offset = len(SPECIALS)
        self.pad_token_id = self.special["<|endoftext|>"]
        self.eos_token_id = self.special["<|im_end|>"]
        self._re = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")
        self.vocab_size = self.offset + 128

    def convert_tokens_to_ids(self, t):
        return self.special[t]

    def __call__(self, s, add_special_tokens=False):
        ids = []
        for part in self._re.split(s):
            if part in self.special:
                ids.append(self.special[part])
            else:
                ids.extend(self.offset + (ord(c) % 128) for c in part)
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            if i in self.inv:
                if not skip_special_tokens:
                    out.append(self.inv[i])
            else:
                out.append(chr(i - self.offset))
        return "".join(out)


def tiny_qwen(vocab_size, hidden=64):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    cfg = Qwen2_5_VLConfig(
        vocab_size=vocab_size, hidden_size=hidden, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": hidden},
        torch_dtype="float32",
    )
    m = Qwen2_5_VLForConditionalGeneration(cfg)
    return m.model, m.lm_head


def tiny_cfg(path="configs/gate.yaml", num_frames=6, **over):
    cfg = copy.deepcopy(load_config(path))
    cfg["data"]["num_frames"] = num_frames
    cfg["compressor"]["width"] = 32
    cfg["compressor"]["heads"] = 4
    cfg["model"]["gradient_checkpointing"] = False
    for k, v in over.items():
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d[kk]
        d[ks[-1]] = v
    return cfg


def tiny_model(cfg, hidden=64):
    from memtok.models.memtok_model import MemTokModel

    tok = CharTokenizer()
    dec, head = tiny_qwen(tok.vocab_size, hidden)
    return MemTokModel(cfg, dec, head, tok)


def random_batch(model, n=2, hidden=64, answer="[[1, 2], [4]]"):
    T = model.cfg["data"]["num_frames"]
    items = []
    for i in range(n):
        x = model.builder.encode(f"Where is object {i}?", answer)
        x["feats"] = torch.randn(T, 64, hidden).half()
        items.append(x)
    return model.builder.collate(items)
