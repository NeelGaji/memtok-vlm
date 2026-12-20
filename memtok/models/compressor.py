"""Frame compressors: [B, T, 64, D] frame features -> [B, T, M, D] memory tokens.

All variants share one output contract: the last op is a learned scalar gain, which
`init_gain_` sets once from data so the output RMS matches the RMS of the raw features
(the scale the LLM already expects from Qwen's own patch merger).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 8          # 224x224 frame -> 8x8 merged tokens
TOKENS = GRID * GRID


class _Block(nn.Module):
    """Pre-norm [cross-attn(queries -> frame tokens), self-attn(queries), MLP]."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_s = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_m = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, q, kv):
        kvn = self.ln_kv(kv)
        qn = self.ln_q(q)
        q = q + self.cross(qn, kvn, kvn, need_weights=False)[0]
        qn = self.ln_s(q)
        q = q + self.self_attn(qn, qn, qn, need_weights=False)[0]
        q = q + self.mlp(self.ln_m(q))
        return q


class _Base(nn.Module):
    def __init__(self, dim: int, num_queries: int):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        self.gain = nn.Parameter(torch.ones(()))

    def _compress(self, x, qbias=None):  # x: [N, 64, D] -> [N, M, D]
        raise NotImplementedError

    def forward(self, feats, qbias=None):
        """feats: [B, T, 64, D]; qbias: [B, width] or None. Returns [B, T, M, D]."""
        B, T, N, D = feats.shape
        assert N == TOKENS, f"expected {TOKENS} tokens per frame, got {N}"
        x = feats.reshape(B * T, N, D)
        if qbias is not None:
            qbias = qbias[:, None, :].expand(B, T, qbias.shape[-1]).reshape(B * T, -1)
        out = self._compress(x, qbias)
        return out.reshape(B, T, self.num_queries, -1)

    @torch.no_grad()
    def init_gain_(self, feats):
        """Set gain so RMS(output) == RMS(raw features) on this batch."""
        self.gain.fill_(1.0)
        out = self.forward(feats)
        target = feats.float().pow(2).mean().sqrt()
        cur = out.float().pow(2).mean().sqrt().clamp_min(1e-6)
        self.gain.fill_((target / cur).item())
        return self.gain.item()


class PerceiverCompressor(_Base):
    def __init__(self, dim=2048, num_queries=4, width=1024, depth=2, heads=8, query_aware=False):
        super().__init__(dim, num_queries)
        self.ln_in = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.randn(TOKENS, width) * 0.02)  # learned 2D position (8x8 cells)
        self.queries = nn.Parameter(torch.randn(num_queries, width) * 0.02)
        self.blocks = nn.ModuleList([_Block(width, heads) for _ in range(depth)])
        self.ln_out = nn.LayerNorm(width)
        self.proj_out = nn.Linear(width, dim)
        self.query_aware = query_aware
        if query_aware:
            self.q_proj = nn.Linear(dim, width)

    def _compress(self, x, qbias=None):
        kv = self.proj_in(self.ln_in(x)) + self.pos
        q = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        if self.query_aware:
            assert qbias is not None, "query_aware compressor needs the question embedding"
            q = q + self.q_proj(qbias)[:, None, :]
        for blk in self.blocks:
            q = blk(q, kv)
        return self.proj_out(self.ln_out(q)) * self.gain


class MeanPoolCompressor(_Base):
    """Adaptive average pool of the 8x8 grid to sqrt(M) x sqrt(M), then LN + Linear + gain."""

    def __init__(self, dim=2048, num_queries=4, **_):
        super().__init__(dim, num_queries)
        s = int(round(math.sqrt(num_queries)))
        assert s * s == num_queries, "meanpool needs a square M (1, 4, 16, 64)"
        self.side = s
        self.ln = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def _compress(self, x, qbias=None):
        n, _, d = x.shape
        g = x.reshape(n, GRID, GRID, d).permute(0, 3, 1, 2)
        p = F.adaptive_avg_pool2d(g.float(), self.side).to(x.dtype)
        p = p.permute(0, 2, 3, 1).reshape(n, self.side * self.side, d)
        return self.proj(self.ln(p)) * self.gain


class IdentityCompressor(_Base):
    """Uncompressed control: all 64 tokens through LN + Linear + gain (M = 64)."""

    def __init__(self, dim=2048, num_queries=64, **_):
        assert num_queries == TOKENS, "identity compressor requires num_queries = 64"
        super().__init__(dim, num_queries)
        self.ln = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def _compress(self, x, qbias=None):
        return self.proj(self.ln(x)) * self.gain


def build_compressor(cfg: dict, dim: int = 2048) -> _Base:
    c = cfg["compressor"]
    kind = c["type"]
    if kind == "perceiver":
        return PerceiverCompressor(dim, c["num_queries"], c["width"], c["depth"], c["heads"], c.get("query_aware", False))
    if c.get("query_aware", False):
        raise ValueError("query_aware is only implemented for the perceiver")
    if kind == "meanpool":
        return MeanPoolCompressor(dim, c["num_queries"])
    if kind == "identity":
        return IdentityCompressor(dim, c["num_queries"])
    raise ValueError(f"unknown compressor type {kind}")


class MemoryEncoder(nn.Module):
    """Compressor + learned timestep embedding + auxiliary contrastive heads."""

    def __init__(self, cfg: dict, dim: int = 2048):
        super().__init__()
        self.compressor = build_compressor(cfg, dim)
        self.num_frames = cfg["data"]["num_frames"]
        self.use_ts = cfg["temporal"]["timestep_embedding"]
        if self.use_ts:
            self.ts = nn.Embedding(self.num_frames, dim)
            nn.init.normal_(self.ts.weight, std=0.02)
        a = cfg["aux"]
        self.aux_weight = a["weight"]
        if self.aux_weight > 0:
            self.head_mem = nn.Linear(dim, a["proj_dim"])
            self.head_src = nn.Linear(dim, a["proj_dim"])
            self.temperature = a["temperature"]

    def forward(self, feats, qbias=None):
        """feats [B, T, 64, D] -> (memory [B, T, M, D], aux_loss scalar or None)."""
        mem = self.compressor(feats, qbias)
        if self.use_ts:
            T = mem.shape[1]
            mem = mem + self.ts.weight[:T].to(mem.dtype)[None, :, None, :]
        aux = None
        if self.aux_weight > 0:
            z_mem = F.normalize(self.head_mem(mem.mean(2).flatten(0, 1).float()), dim=-1)
            z_src = F.normalize(self.head_src(feats.mean(2).flatten(0, 1).float()), dim=-1)
            logits = z_mem @ z_src.t() / self.temperature
            aux = F.cross_entropy(logits, torch.arange(logits.shape[0], device=logits.device))
        return mem, aux
