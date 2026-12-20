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
