"""Greedy decoding with KV cache over custom inputs_embeds (no model.generate; spec 'Decoding')."""
import torch
from transformers import DynamicCache


@torch.no_grad()
def greedy_answer(model, item_batch, max_new_tokens=64):
    """item_batch: collate() output for ONE example built with answer=None. Returns decoded string."""
    tok = model.builder.tok
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    emb, pos, _ = model.build_inputs(item_batch)
    dev = model.device
    L = emb.shape[1]
    cache = DynamicCache()
    out = model.decoder(inputs_embeds=emb, position_ids=pos, attention_mask=torch.ones(1, L, dtype=torch.long, device=dev),
                        past_key_values=cache, use_cache=True, return_dict=True)
    cache = out.past_key_values
    nxt = int(model.lm_head(out.last_hidden_state[:, -1]).argmax(-1))
    gen = []
    emb_layer = model.embed_tokens()
    for i in range(max_new_tokens):
        if nxt == eos:
            break
        gen.append(nxt)
        e = emb_layer(torch.tensor([[nxt]], device=dev))
        p = torch.full((3, 1, 1), L + i, dtype=torch.long, device=dev)
        out = model.decoder(inputs_embeds=e, position_ids=p,
                            attention_mask=torch.ones(1, L + i + 1, dtype=torch.long, device=dev),
                            past_key_values=cache, use_cache=True, return_dict=True,
                            cache_position=torch.tensor([L + i], device=dev))
        cache = out.past_key_values
        nxt = int(model.lm_head(out.last_hidden_state[:, -1]).argmax(-1))
    return tok.decode(gen, skip_special_tokens=True).strip()


def left_align(emb, attention_mask):
    """Move each row's real tokens to the right edge so every prompt ends at the last column."""
    lengths = attention_mask.sum(1)
    batch, width = attention_mask.shape
    aligned = torch.zeros_like(emb)
    positions = torch.zeros(batch, width, dtype=torch.long, device=emb.device)
    mask = torch.zeros_like(attention_mask)
    for row, length in enumerate(lengths.tolist()):
        aligned[row, width - length:] = emb[row, :length]
        positions[row, width - length:] = torch.arange(length, device=emb.device)
        mask[row, width - length:] = 1
    return aligned, positions, mask, lengths


@torch.no_grad()
def greedy_answers(model, item_batch, max_new_tokens=64):
    """Batched version of greedy_answer: same outputs, one decoder call per new token for the whole batch."""
    tok = model.builder.tok
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    dev = model.device
    emb, _, _ = model.build_inputs(item_batch)
    emb, positions, mask, lengths = left_align(emb, item_batch["attention_mask"].to(dev))
    batch, width = mask.shape
    cache = DynamicCache()
    out = model.decoder(inputs_embeds=emb, position_ids=positions[None].expand(3, batch, width), attention_mask=mask,
                        past_key_values=cache, use_cache=True, return_dict=True)
    cache = out.past_key_values
    next_ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
    generated = [[] for _ in range(batch)]
    finished = torch.zeros(batch, dtype=torch.bool, device=dev)
    emb_layer = model.embed_tokens()
    for step in range(max_new_tokens):
        finished |= next_ids == eos
        if bool(finished.all()):
            break
        for row in (~finished).nonzero().flatten().tolist():
            generated[row].append(int(next_ids[row]))
        mask = torch.cat([mask, torch.ones(batch, 1, dtype=mask.dtype, device=dev)], dim=1)
        step_positions = (lengths + step).view(1, batch, 1).expand(3, batch, 1)
        out = model.decoder(inputs_embeds=emb_layer(next_ids[:, None]), position_ids=step_positions, attention_mask=mask,
                            past_key_values=cache, use_cache=True, return_dict=True,
                            cache_position=torch.tensor([width + step], device=dev))
        cache = out.past_key_values
        next_ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
    return [tok.decode(ids, skip_special_tokens=True).strip() for ids in generated]
