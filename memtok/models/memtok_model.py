"""MemTokModel: prompt building, embedding splice, text-style M-RoPE positions, answer-only loss.

The Qwen2.5-VL vision tower is never used here (features are precomputed); we keep only the
LLM decoder (`Qwen2_5_VLModel`) and `lm_head`. Because of that, PEFT module names are relative
to the decoder: `layers.<i>.self_attn.q_proj`, not `model.layers...`. LORA_REGEX reflects this.
"""
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from memtok.models.compressor import MemoryEncoder

SYSTEM = (
    "You are a memory assistant. You are given compressed memory of a video recorded by a robot "
    "yesterday while it navigated a house and picked and placed objects. Each frame's memory is "
    "preceded by its frame index. Answer with the list of frame indices the robot should move to, "
    "in the format [[i, j], [k]] with one inner list per goal."
)
MEM_TOKEN = "<|image_pad|>"  # reserved id used as the memory placeholder
# Relative to the decoder module (see module docstring). Vision blocks are not part of it.
LORA_REGEX = r"^layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


class PromptBuilder:
    """Tokenizes prompts in fixed pieces so train and eval see identical ids."""

    def __init__(self, tokenizer, num_frames: int, num_queries: int, text_tags: bool):
        self.tok = tokenizer
        self.mem_id = tokenizer.convert_tokens_to_ids(MEM_TOKEN)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.n_mem = num_frames * num_queries
        enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
        self.prefix = enc(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nVideo memory:\n")
        frames = []
        for t in range(num_frames):
            tag = f"{t}:" if text_tags else ""
            frames.append(tag + MEM_TOKEN * num_queries)
        self.memory = enc(" ".join(frames))
        got = sum(1 for i in self.memory if i == self.mem_id)
        assert got == self.n_mem, f"placeholder count {got} != {num_frames}x{num_queries}"
        assert self.mem_id not in self.prefix
        self._enc = enc

    def prompt_ids(self, question: str):
        q = self._enc(f"\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n")
        return self.prefix + self.memory + q

    def answer_ids(self, answer: str):
        return self._enc(f"{answer}<|im_end|>")

    def question_ids(self, question: str):
        return self._enc(question)

    def encode(self, question: str, answer: str | None):
        p = self.prompt_ids(question)
        a = self.answer_ids(answer) if answer is not None else []
        return {"input_ids": p + a, "labels": [-100] * len(p) + a, "prompt_len": len(p),
                "question_ids": self.question_ids(question)}

    def collate(self, items):
        """items: list of encode() dicts (+ 'feats' tensor [T,64,D]). Right-padded batch."""
        L = max(len(x["input_ids"]) for x in items)
        Lq = max(len(x["question_ids"]) for x in items)
        B = len(items)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        lab = torch.full((B, L), -100, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        qids = torch.full((B, Lq), self.pad_id, dtype=torch.long)
        qmask = torch.zeros((B, Lq), dtype=torch.long)
        for i, x in enumerate(items):
            n = len(x["input_ids"])
            ids[i, :n] = torch.tensor(x["input_ids"])
            lab[i, :n] = torch.tensor(x["labels"])
            att[i, :n] = 1
            m = len(x["question_ids"])
            qids[i, :m] = torch.tensor(x["question_ids"])
            qmask[i, :m] = 1
        out = {"input_ids": ids, "labels": lab, "attention_mask": att, "question_ids": qids, "question_mask": qmask}
        if "feats" in items[0]:
            out["feats"] = torch.stack([x["feats"] for x in items])
        for k in ("uid", "task_id", "category", "answer", "ep_id"):
            if k in items[0]:
                out[k] = [x[k] for x in items]
        return out


def load_qwen(cfg: dict, device="cuda"):
    """Load Qwen2.5-VL-3B, drop the vision tower, return (decoder, lm_head, tokenizer)."""
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    m = cfg["model"]
    dtype = getattr(torch, m["dtype"])
    full = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        m["name"], torch_dtype=dtype, attn_implementation=m.get("attn_implementation", "sdpa"))
    tok = AutoTokenizer.from_pretrained(m["name"])
    decoder, lm_head = full.model, full.lm_head
    del full  # frees the vision tower
    return decoder.to(device), lm_head.to(device), tok


class MemTokModel(nn.Module):
    def __init__(self, cfg: dict, decoder: nn.Module, lm_head: nn.Module, tokenizer):
        super().__init__()
        self.cfg = cfg
        self.decoder = decoder
        self.lm_head = lm_head
        dim = decoder.config.hidden_size
        self.encoder = MemoryEncoder(cfg, dim)
        nq = cfg["compressor"]["num_queries"]
        self.builder = PromptBuilder(tokenizer, cfg["data"]["num_frames"], nq, cfg["temporal"]["text_tags"])
        self.blind = bool(cfg.get("blind", False))
        self.query_aware = bool(cfg["compressor"].get("query_aware", False))
        for p in self.decoder.parameters():
            p.requires_grad_(False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)
        self.lora = False

    # ---- setup -------------------------------------------------------------------------
    def enable_gradient_checkpointing(self):
        self.decoder.config.use_cache = False
        self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def add_lora(self, r=16, alpha=32, dropout=0.05):
        from peft import LoraConfig, get_peft_model

        names = [n for n, _ in self.decoder.named_modules()]
        import re
        hits = [n for n in names if re.match(LORA_REGEX, n)]
        assert hits, f"LoRA regex matched nothing; first module names: {names[:50]}"
        lc = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_REGEX, bias="none")
        self.decoder = get_peft_model(self.decoder, lc)
        self.lora = True
        return len(hits)

    def embed_tokens(self):
        return self.decoder.get_input_embeddings()

    @property
    def device(self):
        return self.lm_head.weight.device

    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    # ---- core --------------------------------------------------------------------------
    def build_inputs(self, batch):
        """Returns inputs_embeds [B,L,D] (bf16), position_ids [3,B,L], aux loss or None."""
        dev = self.device
        ids = batch["input_ids"].to(dev)
        emb_layer = self.embed_tokens()
        emb = emb_layer(ids)
        qbias = None
        if self.query_aware:
            q = emb_layer(batch["question_ids"].to(dev)).float()
            m = batch["question_mask"].to(dev).float()[..., None]
            qbias = (q * m).sum(1) / m.sum(1).clamp_min(1.0)
        feats = batch["feats"].to(dev, non_blocking=True)
        if self.blind:
            feats = torch.zeros_like(feats)
        with self._autocast():
            mem, aux = self.encoder(feats.float() if dev.type != "cuda" else feats.to(torch.bfloat16), qbias)
        B, T, M, D = mem.shape
        mem = mem.reshape(B, T * M, D).to(emb.dtype)
        mask = ids == self.builder.mem_id
        assert int(mask.sum()) == B * T * M, f"placeholders {int(mask.sum())} != {B}x{T}x{M}"
        emb = emb.masked_scatter(mask[..., None], mem)
        L = ids.shape[1]
        pos = torch.arange(L, device=dev)[None, None, :].expand(3, B, L)
        return emb, pos, aux

    def forward(self, batch):
        """Returns dict(loss, lm_loss, aux_loss, n_tokens)."""
        emb, pos, aux = self.build_inputs(batch)
        dev = self.device
        att = batch["attention_mask"].to(dev)
        labels = batch["labels"].to(dev)
        out = self.decoder(inputs_embeds=emb, attention_mask=att, position_ids=pos, use_cache=False, return_dict=True)
        h = out.last_hidden_state[:, :-1]
        tgt = labels[:, 1:]
        sel = tgt != -100
        logits = self.lm_head(h[sel]).float()  # lm_head only on answer positions
        lm_loss = F.cross_entropy(logits, tgt[sel])
        loss = lm_loss
        aw = self.encoder.aux_weight
        if aux is not None and aw > 0:
            loss = loss + aw * aux
        return {"loss": loss, "lm_loss": lm_loss.detach(), "aux_loss": None if aux is None else aux.detach(),
                "n_tokens": int(sel.sum())}

    # ---- io ----------------------------------------------------------------------------
    def save(self, ckpt_dir):
        ckpt_dir = Path(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.state_dict(), ckpt_dir / "memory_encoder.pt")
        if self.lora:
            self.decoder.save_pretrained(str(ckpt_dir / "lora"))

    def load(self, ckpt_dir, load_lora=True):
        ckpt_dir = Path(ckpt_dir)
        sd = torch.load(ckpt_dir / "memory_encoder.pt", map_location="cpu")
        self.encoder.load_state_dict(sd)
        lora_dir = ckpt_dir / "lora"
        if load_lora and lora_dir.exists():
            from peft import PeftModel
            self.decoder = PeftModel.from_pretrained(self.decoder, str(lora_dir))
            self.lora = True
