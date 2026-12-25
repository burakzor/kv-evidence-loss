from __future__ import annotations
import contextlib
import time
from collections.abc import Iterable
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, PreTrainedModel, PreTrainedTokenizerBase
from hold_press import kv_cache_mb

def get_stop_ids(model: PreTrainedModel, tok: PreTrainedTokenizerBase) -> set[int]:
    stop = set()
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        stop.add(eos)
    elif isinstance(eos, (list, tuple, set)):
        stop.update(int(x) for x in eos)
    if tok.eos_token_id is not None:
        stop.add(int(tok.eos_token_id))
    return stop

def load_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, float]:
    # the last value is the GPU memory of the weights in MiB
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
    return model, tok, torch.cuda.memory_allocated() / (1024 ** 2)

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

@torch.inference_mode()
def generate_hold(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompt: str, press: Any, stop_ids: set[int], max_new_tokens: int = 64, record_masks: bool = True, base_vram_mb: float = 0.0, return_layer_lens: bool = False, add_special_tokens: bool = False, not_first: Iterable[int] = ()) -> dict[str, Any]:
    # press is a HoldPress or a KvpressAdapter, None = full cache
    device = model.device
    input_ids = tok(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)["input_ids"].to(device)
    n = input_ids.shape[1]
    n_layers = model.config.num_hidden_layers
    n_kv_heads = model.config.num_key_value_heads

    cache = DynamicCache()
    if press is not None:
        press.record_masks = record_masks
        press.start_question(n)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    t0 = time.perf_counter()

    generated = []
    pre_y1_lens, post_y1_lens = [], []
    ctx = press(model) if press is not None else contextlib.nullcontext()
    with ctx:
        # prefill: layers outside the band are pruned inside their attention hook
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        sync(device)
        t_prefill = time.perf_counter()
        kv_pre_y1_mb = kv_cache_mb(cache)
        if return_layer_lens:
            pre_y1_lens = [int(cl.keys.shape[2]) for cl in cache.layers]
        y1_logits = out.logits[0, -1].clone()
        y1_logits[list(not_first)] = float("-inf")
        y1 = y1_logits.argmax()
        generated.append(int(y1.item()))

        if generated[-1] not in stop_ids and max_new_tokens > 1:
            # feeding y1: band layers are pruned with the y1 query
            if press is not None:
                press.phase = "first_decode"
            out = model(input_ids=y1.view(1, 1), past_key_values=cache, position_ids=torch.tensor([[n]], device=device), use_cache=True, logits_to_keep=1)
            sync(device)
            t_y1 = time.perf_counter()
            kv_post_y1_mb = kv_cache_mb(cache)
            if return_layer_lens:
                post_y1_lens = [int(cl.keys.shape[2]) for cl in cache.layers]
            next_tok = out.logits[0, -1].argmax()
            generated.append(int(next_tok.item()))
        else:
            t_y1 = t_prefill
            kv_post_y1_mb = kv_pre_y1_mb
            post_y1_lens = list(pre_y1_lens)
            next_tok = y1

    # plain decoding, hooks removed
    decode_passes = 1 if len(generated) >= 2 else 0
    position = n + 1
    while generated[-1] not in stop_ids and len(generated) < max_new_tokens:
        out = model(input_ids=next_tok.view(1, 1), past_key_values=cache, position_ids=torch.tensor([[position]], device=device), use_cache=True, logits_to_keep=1)
        next_tok = out.logits[0, -1].argmax()
        generated.append(int(next_tok.item()))
        position += 1
        decode_passes += 1
    sync(device)
    t_end = time.perf_counter()

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else float("nan")
    # the masks are moved to the CPU after the timed part
    kept_mask = None
    prompt_kept_fraction = 1.0
    if record_masks:
        kept_mask = press.kept_mask(n_layers, n_kv_heads) if press is not None else np.ones((n_layers, n_kv_heads, n), dtype=bool)
        prompt_kept_fraction = float(kept_mask.mean())
    if press is not None:
        press.reset()
    del cache

    stopped = generated[-1] in stop_ids
    answer_ids = generated[:-1] if stopped else generated
    result = {
        "answer": tok.decode(answer_ids, skip_special_tokens=True).strip(),
        "generated_ids": generated,
        "prompt_tokens": n,
        "new_tokens": len(answer_ids),
        "truncated": not stopped,
        "prompt_kept_fraction": prompt_kept_fraction,
        "kv_pre_y1_mb": kv_pre_y1_mb,
        "kv_post_y1_mb": kv_post_y1_mb,
        "peak_mem_mb": peak_mem_mb,
        "peak_mem_gb": peak_mem_mb / 1024.0,
        "delta_peak_vram_mb": (peak_mem_mb - base_vram_mb) if device.type == "cuda" else float("nan"),
        "prefill_s": t_prefill - t0,
        "first_decode_s": t_y1 - t_prefill,
        "decode_s_per_token": ((t_end - t_prefill) / decode_passes) if decode_passes > 0 else 0.0,
        "total_s": t_end - t0,
        "kept_mask": kept_mask,
    }
    if return_layer_lens:
        result["pre_y1_lens"] = pre_y1_lens
        result["post_y1_lens"] = post_y1_lens
    return result
