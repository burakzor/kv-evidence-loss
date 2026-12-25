from __future__ import annotations
from contextlib import AbstractContextManager
from typing import Any
import torch
import torch.nn.functional as F
from kvpress import AdaKVPress, BasePress, ExpectedAttentionPress, PyramidKVPress, SnapKVPress, StreamingLLMPress, TOVAPress
from transformers import PreTrainedModel
from hold_press import HoldPress, n_kept_for_budget, prune_keep_new

PROTECT = 64
POOL = 0.20   # focal layers keep the top 20% of the prompt until y1, and at least twice the final budget
POOL_MIN = 2

MAIN_METHODS = ["Full KV", "s_last", "SnapKV", "PyramidKV", "TOVA", "StreamingLLM", "ExpectedAttention", "AdaKV", "DeferKV", "DGE-W", "FocalKV"]
ABLATIONS = ["FocalKV-universal", "FocalKV-band", "FocalKV-k1", "FocalKV-nodefer"]
MATCHED = {"s_last-matched": "s_last", "SnapKV-matched": "SnapKV"}

class DGEPress(HoldPress):
    # Draft-Guided Eviction (arXiv 2609.33334) with SnapKV scores and two drafted tokens
    def __init__(self, budget: float, window: int = 8, kernel: int = 7) -> None:
        super().__init__(budget=budget, protect=0, record_masks=False)
        self.window = window
        self.kernel = kernel
        self.kept_idx = {}

    def reset(self) -> None:
        super().reset()
        self.kept_idx = {}

    def scores(self, module: torch.nn.Module, hidden: torch.Tensor, keys: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        n_kv_heads, n = keys.shape[1], keys.shape[2]
        n_groups = module.config.num_attention_heads // n_kv_heads
        attn = SnapKVPress.compute_window_attention(module, hidden, keys, self.window, pe)
        s = F.max_pool1d(attn.mean(dim=-2), kernel_size=self.kernel, padding=self.kernel // 2, stride=1)
        s = s.view(1, n_kv_heads, n_groups, n - self.window).mean(2)
        return F.pad(s, (0, self.window), value=s.max().item() + 1)

    def hook(self, module: torch.nn.Module, args: tuple, kwargs: dict[str, Any], output: tuple) -> tuple:
        # the tokens are chosen at prefill and evicted after y1 was fed
        if self.n_kept >= self.n or self.n <= self.window:
            return output
        layer = module.layer_idx
        cache_layer = kwargs["past_key_values"].layers[layer]
        if self.phase == "prefill":
            s = self.scores(module, kwargs["hidden_states"], cache_layer.keys, kwargs["position_embeddings"])
            self.kept_idx[layer] = s.topk(self.n_kept, dim=-1).indices.sort(dim=-1).values
        elif self.phase == "first_decode":
            prune_keep_new(cache_layer, self.kept_idx.pop(layer), self.n)
        return output

class KvpressAdapter:
    # a kvpress press with the interface of HoldPress, the last 64 prompt tokens are always kept
    def __init__(self, press: BasePress, budget: float, layer_aware: bool = False) -> None:
        self.press = press
        self.budget = budget
        self.layer_aware = layer_aware
        self.record_masks = False
        self.phase = "idle"
        self.scorer = press.press if isinstance(press, AdaKVPress) else press
        self.kvpress_score = self.scorer.score
        self.scorer.score = self.score

    def n_protect(self, module: torch.nn.Module, n_tokens: int) -> int:
        if not self.layer_aware:
            return PROTECT
        layer_budget = int(self.press.get_layer_budget(module, n_tokens))
        return min(PROTECT, max(self.scorer.window_size, layer_budget // 2), n_tokens - 1)

    def score(self, module: torch.nn.Module, hidden_states: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attentions: torch.Tensor | None, kwargs: dict[str, Any]) -> torch.Tensor:
        scores = self.kvpress_score(module, hidden_states, keys, values, attentions, kwargs).clone()
        n_tokens = scores.shape[-1]
        n_protect = self.n_protect(module, n_tokens)
        if n_tokens > n_protect:
            scores[..., -n_protect:] = torch.finfo(scores.dtype).max
        return scores

    def start_question(self, n_tokens: int) -> None:
        n_kept = n_kept_for_budget(n_tokens, self.budget)
        self.press.compression_ratio = max(0.0, 1.0 - (n_kept + 0.5) / n_tokens)

    def reset(self) -> None:
        pass

    def __call__(self, model: PreTrainedModel) -> AbstractContextManager:
        return self.press(model)

def family_key(family: str, budget_tokens: int) -> str:
    # long QA has one set per budget
    if family == "QA_long":
        return f"QA_long_B{budget_tokens}"
    if family == "Retrieval":
        return "Retrieval"
    return f"{family}_B512"

def method_layers(method: str, family: str, budget_tokens: int, focal: dict[str, Any]) -> list[int] | None:
    if method == "FocalKV-universal":
        return focal["sets"]["Mixed_B512"]
    if method == "FocalKV-k1":
        return focal["best_single"][family_key(family, budget_tokens)]
    if method.startswith("FocalKV"):
        return focal["sets"][family_key(family, budget_tokens)]
    return None

def make_focal_press(method: str, layers: list[int] | None, budget: float, n_layers: int) -> HoldPress | KvpressAdapter | None:
    if method == "Full KV":
        return None
    if method == "s_last":
        return HoldPress(budget=budget)
    if method in ("FocalKV", "FocalKV-universal", "FocalKV-k1"):
        return HoldPress(budget=budget, defer_layers=layers, pool=POOL, pool_min=POOL_MIN)
    if method == "FocalKV-band":     # the whole prompt instead of a pool
        return HoldPress(budget=budget, defer_layers=layers)
    if method == "FocalKV-nodefer":  # same layers, evicted at prefill with the window score
        return HoldPress(budget=budget, window_layers=layers)
    if method == "DeferKV":          # settings of its paper: 31 prompt queries and y1, decay 0.7, last 32 tokens kept
        return HoldPress(budget=budget, defer_layers=range(n_layers), weighting_mode="deferkv_decay", decay_gamma=0.7, protect=32)
    if method == "DGE-W":
        return DGEPress(budget)
    if method == "SnapKV":
        return KvpressAdapter(SnapKVPress(window_size=64, kernel_size=5), budget)
    if method == "PyramidKV":
        return KvpressAdapter(PyramidKVPress(window_size=16, kernel_size=5, beta=4), budget, layer_aware=True)
    if method == "TOVA":
        return KvpressAdapter(TOVAPress(), budget)
    if method == "StreamingLLM":
        return KvpressAdapter(StreamingLLMPress(n_sink=4), budget)
    if method == "ExpectedAttention":
        return KvpressAdapter(ExpectedAttentionPress(), budget)
    if method == "AdaKV":
        return KvpressAdapter(AdaKVPress(press=SnapKVPress(window_size=64, kernel_size=5)), budget)
    raise ValueError(f"unknown method {method!r}")

def pool_size(n_tokens: int, n_kept: int) -> int:
    return max(min(POOL_MIN * n_kept, n_tokens), n_kept_for_budget(n_tokens, POOL))

if __name__ == "__main__":
    # quick checks of the budget rules, no model needed
    for n_tokens in [1400, 5000, 30000]:
        print(f"prompt {n_tokens}: B=512 keeps {n_kept_for_budget(n_tokens, 512 / n_tokens)}, pool {pool_size(n_tokens, 512)}")
    print("methods:", len(MAIN_METHODS), "main,", len(ABLATIONS), "ablations,", len(MATCHED), "with matched memory")
