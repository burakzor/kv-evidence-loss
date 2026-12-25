from __future__ import annotations
import contextlib
from collections.abc import Iterable, Iterator, Sequence
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache, PreTrainedModel
from transformers.cache_utils import DynamicLayer
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

def get_decoder_layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    return model.model.layers

def rope_queries(module: torch.nn.Module, hidden: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    # query states after RoPE: (batch, n_heads, q_len, head_dim)
    bsz, q_len, _ = hidden.shape
    n_heads = module.config.num_attention_heads
    q = module.q_proj(hidden)
    q = q.view(bsz, q_len, n_heads, module.head_dim).transpose(1, 2)
    if hasattr(module, "q_norm"):  # Qwen3 normalizes the queries (QK-norm); Llama, Mistral and Qwen2.5 do not
        q = module.q_norm(q)
    cos, sin = position_embeddings
    cos = cos[:, -q_len:]
    sin = sin[:, -q_len:]
    return (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))

def query_scores(module: torch.nn.Module, hidden: torch.Tensor, keys: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], prefix_len: int, causal: bool = True, kernel_size: int = 5, query_weights: torch.Tensor | None = None) -> torch.Tensor:
    # attention of the given queries to keys[:prefix_len], smoothed and averaged per KV head: (batch, n_kv_heads, prefix_len)
    bsz, n_kv_heads, k_len, _ = keys.shape
    n_heads = module.config.num_attention_heads
    n_groups = n_heads // n_kv_heads
    q_len = hidden.shape[1]

    q = rope_queries(module, hidden, position_embeddings)
    k_rep = repeat_kv(keys, n_groups)
    logits = torch.matmul(q, k_rep.transpose(2, 3)) * module.scaling
    if causal and q_len > 1:
        # the window queries are the last q_len prompt tokens: query i only sees keys up to its own position
        mask = torch.full((q_len, k_len), float("-inf"), device=logits.device, dtype=logits.dtype)
        mask = torch.triu(mask, diagonal=k_len - q_len + 1)
        logits = logits + mask
    attn = F.softmax(logits, dim=-1, dtype=torch.float32)
    attn_prefix = attn[..., :prefix_len]

    if query_weights is None:
        scores = attn_prefix.mean(dim=-2)
    else:
        w = query_weights.to(device=attn_prefix.device, dtype=torch.float32)
        w = (w / w.sum().clamp_min(1e-12)).view(1, 1, q_len, 1)
        scores = (attn_prefix * w).sum(dim=-2)

    if kernel_size > 1 and prefix_len >= kernel_size:
        scores = F.avg_pool1d(scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    return scores.view(bsz, n_kv_heads, n_groups, prefix_len).mean(dim=2)

def n_kept_for_budget(n_tokens: int, budget: float) -> int:
    # same rule as n_kept_total in run_kvpress.py
    if budget >= 1.0:
        return n_tokens
    # round() guards against float noise such as 0.1 * 1380 = 137.99999...
    return min(n_tokens, max(int(round(n_tokens * budget, 6)), 2))

def protect_window(n_tokens: int, n_kept: int, window: int) -> int:
    # at most n_kept - 1, so at least one token is chosen by its score
    if n_kept >= n_tokens:
        return 0
    return min(window, max(1, n_kept - 1), n_tokens - 1)

def kv_cache_mb(cache: DynamicCache) -> float:
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers) / (1024 ** 2)

def gather_kv(cache_layer: DynamicLayer, idx: torch.Tensor) -> None:
    g = idx.unsqueeze(-1).expand(-1, -1, -1, cache_layer.keys.shape[-1])
    cache_layer.keys = cache_layer.keys.gather(2, g).contiguous()
    cache_layer.values = cache_layer.values.gather(2, g).contiguous()

def prune_keep_new(cache_layer: DynamicLayer, idx: torch.Tensor, n_old: int) -> None:
    # keep idx among the first n_old positions, and every position after them (y1)
    g = idx.unsqueeze(-1).expand(-1, -1, -1, cache_layer.keys.shape[-1])
    kept_k = cache_layer.keys[:, :, :n_old, :].gather(2, g)
    kept_v = cache_layer.values[:, :, :n_old, :].gather(2, g)
    cache_layer.keys = torch.cat([kept_k, cache_layer.keys[:, :, n_old:, :]], dim=2).contiguous()
    cache_layer.values = torch.cat([kept_v, cache_layer.values[:, :, n_old:, :]], dim=2).contiguous()

class HoldPress:
    # prunes most layers at prefill and the deferred layers when the first answer token y1 is fed
    def __init__(self, budget: float = 0.10, defer_layers: Iterable[int] = (), window_layers: Iterable[int] = (), y1_layers: Iterable[int] | None = None, pool: float | None = None, pool_min: int = 1, non_band_mode: str = "s_last", snapkv_window: int = 64, prefill_window: int = 31, protect: int = 64, kernel_size: int = 5, weighting_mode: str = "balanced", y1_weight: float = 0.50, decay_gamma: float = 0.90, record_masks: bool = True) -> None:
        assert 0.0 < budget <= 1.0, budget
        # the candidate pool was only used with plain bands
        assert pool is None or (not window_layers and y1_layers is None)
        self.budget = budget  # share of the prompt that every layer and KV head keeps in the end
        self.defer_set = set(int(l) for l in defer_layers)  # layers that wait for y1
        self.window_set = set(int(l) for l in window_layers) - self.defer_set  # pruned at prefill with the window score (nodefer)
        self.y1_set = None if y1_layers is None else set(int(l) for l in y1_layers)  # deferred layers that use the y1 query
        self.pool = pool  # deferred layers keep only this share of the prompt until y1 (None = whole prompt)
        self.pool_min = pool_min  # and at least pool_min * n_kept tokens. FocalKV uses 2
        self.non_band_mode = non_band_mode  # score of the other layers: s_last or snapkv
        self.snapkv_window = snapkv_window
        self.prefill_window = prefill_window
        self.protect = protect
        self.kernel_size = kernel_size
        self.weighting_mode = weighting_mode  # balanced, prefill_only, y1_only, l1_balanced or deferkv_decay
        self.y1_weight = y1_weight
        self.decay_gamma = decay_gamma
        self.record_masks = record_masks
        self.phase = "idle"
        self.n = 0
        self.n_kept = 0
        self.n_protect = 0
        self.n_pool = 0
        self.prefill_scores = {}
        self.pool_idx = {}
        self.kept_masks = {}

    def start_question(self, n_tokens: int) -> None:
        self.reset()
        self.n = int(n_tokens)
        self.n_kept = n_kept_for_budget(self.n, self.budget)
        self.n_protect = protect_window(self.n, self.n_kept, self.protect)
        if self.pool is not None:
            self.n_pool = max(min(self.pool_min * self.n_kept, self.n), n_kept_for_budget(self.n, self.pool))
        self.phase = "prefill"

    def reset(self) -> None:
        self.phase = "idle"
        self.prefill_scores.clear()
        self.pool_idx.clear()
        self.kept_masks.clear()

    def kept_mask(self, n_layers: int, n_kv_heads: int) -> np.ndarray:
        per_layer = []
        for layer in range(n_layers):
            if layer in self.kept_masks:
                per_layer.append(self.kept_masks[layer].cpu())
            else:
                per_layer.append(torch.ones(n_kv_heads, self.n, dtype=torch.bool))
        return torch.stack(per_layer, dim=0).numpy()

    def decay_weights(self, w: int) -> tuple[torch.Tensor, float]:
        # oldest query first: gamma^w, ..., gamma^1
        weights = self.decay_gamma ** torch.arange(w, 0, -1, dtype=torch.float32)
        return weights, float(weights.sum().item())

    def band_scores(self, s_pre: torch.Tensor, s_y1: torch.Tensor, window_len: int, mode: str) -> torch.Tensor:
        if mode == "prefill_only":
            return s_pre
        if mode == "y1_only":
            return s_y1
        if mode == "balanced":
            return (1.0 - self.y1_weight) * s_pre + self.y1_weight * s_y1
        if mode == "l1_balanced":
            p_pre = s_pre.clamp_min(0.0)
            p_pre = p_pre / p_pre.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            p_y1 = s_y1.clamp_min(0.0)
            p_y1 = p_y1 / p_y1.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return (1.0 - self.y1_weight) * p_pre + self.y1_weight * p_y1
        if mode == "deferkv_decay":
            _, z_pre = self.decay_weights(window_len)
            return (z_pre * s_pre + 1.0 * s_y1) / (z_pre + 1.0)
        raise ValueError(f"unknown weighting_mode {mode!r}")

    def select(self, scores: torch.Tensor, n_select: int) -> torch.Tensor:
        # positions in time order, the protected tail after scores always wins
        if self.n_protect > 0:
            pad_val = float(scores.max().item()) + 1.0
            scores = F.pad(scores, (0, self.n_protect), value=pad_val)
        return scores.topk(n_select, dim=-1).indices.sort(dim=-1).values

    def record(self, layer: int, n_kv_heads: int, positions: torch.Tensor, device: torch.device) -> None:
        if self.record_masks:
            mask = torch.zeros(n_kv_heads, self.n, dtype=torch.bool, device=device)
            mask.scatter_(-1, positions[0], True)
            self.kept_masks[layer] = mask

    def window_scores(self, module: torch.nn.Module, hidden: torch.Tensor, keys: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor], prefix_len: int, decay: bool = False) -> torch.Tensor:
        w = min(self.prefill_window, self.n)
        q_weights = self.decay_weights(w)[0] if decay else None
        return query_scores(module, hidden[:, -w:], keys, pe, prefix_len=prefix_len, causal=True, kernel_size=self.kernel_size, query_weights=q_weights)

    def hook(self, module: torch.nn.Module, args: tuple, kwargs: dict[str, Any], output: tuple) -> tuple:
        layer = module.layer_idx
        cache_layer = kwargs["past_key_values"].layers[layer]
        hs = kwargs["hidden_states"]
        pe = kwargs["position_embeddings"]
        n, n_kept = self.n, self.n_kept
        n_kv_heads = cache_layer.keys.shape[1]
        prefix_len = n - self.n_protect

        if n_kept >= n:  # budget 1.0: nothing to prune
            if self.phase == "prefill" and self.record_masks:
                self.kept_masks[layer] = torch.ones(n_kv_heads, n, dtype=torch.bool, device=cache_layer.keys.device)
            return output

        is_pool_layer = self.pool is not None and layer in self.defer_set and self.n_pool < n

        if self.phase == "prefill":
            if is_pool_layer:
                # keep the candidate pool (top n_pool by the window score, protected tail included)
                s_pre = self.window_scores(module, hs, cache_layer.keys, pe, prefix_len, decay=self.weighting_mode == "deferkv_decay")
                pad = F.pad(s_pre, (0, self.n_protect), value=float(s_pre.max().item()) + 1.0) if self.n_protect > 0 else s_pre
                cand = pad.topk(self.n_pool, dim=-1).indices.sort(dim=-1).values
                self.pool_idx[layer] = cand
                self.prefill_scores[layer] = s_pre.gather(-1, cand[..., : self.n_pool - self.n_protect]).detach()
                gather_kv(cache_layer, cand)
            elif layer in self.defer_set:
                # keep the whole prompt, store only the window score
                s_pre = self.window_scores(module, hs, cache_layer.keys, pe, prefix_len, decay=self.weighting_mode == "deferkv_decay")
                self.prefill_scores[layer] = s_pre.detach()
            else:
                if layer in self.window_set:
                    s_pre = self.window_scores(module, hs, cache_layer.keys, pe, prefix_len)
                else:
                    if self.non_band_mode == "s_last":
                        w = 1
                    elif self.non_band_mode == "snapkv":
                        w = min(self.snapkv_window, n)
                    else:
                        raise ValueError(f"unknown non_band_mode {self.non_band_mode!r}")
                    s_pre = query_scores(module, hs[:, -w:], cache_layer.keys, pe, prefix_len=prefix_len, causal=True, kernel_size=self.kernel_size)
                idx = self.select(s_pre, n_kept)
                self.record(layer, n_kv_heads, idx, idx.device)
                gather_kv(cache_layer, idx)
            return output

        if self.phase == "first_decode" and layer in self.defer_set:
            mode = self.weighting_mode
            if self.y1_set is not None and layer not in self.y1_set:
                mode = "prefill_only"
            s_pre = self.prefill_scores.pop(layer)
            window_len = min(self.prefill_window, n)
            if is_pool_layer:
                cand = self.pool_idx.pop(layer)
                n_old = self.n_pool
                score_len = self.n_pool - self.n_protect
            else:
                n_old = n
                score_len = prefix_len
            if mode == "prefill_only":
                s_band = s_pre
            else:
                s_y1 = query_scores(module, hs, cache_layer.keys, pe, prefix_len=score_len, causal=False, kernel_size=self.kernel_size)
                s_band = self.band_scores(s_pre, s_y1, window_len, mode)
            idx = self.select(s_band, n_kept)
            # inside the pool, idx are positions in the pool: map them back to prompt positions for the mask
            self.record(layer, n_kv_heads, cand.gather(-1, idx) if is_pool_layer else idx, idx.device)
            prune_keep_new(cache_layer, idx, n_old)
        return output

    @contextlib.contextmanager
    def __call__(self, model: PreTrainedModel) -> Iterator[HoldPress]:
        hooks = [layer.self_attn.register_forward_hook(self.hook, with_kwargs=True) for layer in get_decoder_layers(model)]
        try:
            yield self
        finally:
            for h in hooks:
                h.remove()
            self.prefill_scores.clear()
            self.phase = "idle"

def band_name(band: Sequence[int]) -> str:
    band = [int(l) for l in band]
    if not band:
        return "All-Layer s_last"
    if band == list(range(band[0], band[-1] + 1)):
        return f"band[{band[0]}..{band[-1]}]"
    return "band{" + ",".join(map(str, band)) + "}"

def parse_layers(text: str) -> list[int]:
    layers = []
    for part in [p for p in text.split(",") if p.strip()]:
        if "-" in part:
            a, b = part.split("-")
            layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))

if __name__ == "__main__":
    # quick checks of the budget rules, no model needed
    print("n_kept(1380, 0.1) =", n_kept_for_budget(1380, 0.1))
    print("protect(1380, 138, 64) =", protect_window(1380, 138, 64))
    print("band names:", band_name(range(18, 24)), band_name([19, 20, 22]), band_name([]))
    print("parse '18-20,22':", parse_layers("18-20,22"))
