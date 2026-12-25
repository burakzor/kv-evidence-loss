from __future__ import annotations
import argparse
import itertools
import re
from collections.abc import Iterable
from typing import Any
import numpy as np
import pandas as pd
import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizerBase
from hold_generation import generate_hold, get_stop_ids, load_model
from hold_press import HoldPress, band_name, get_decoder_layers, n_kept_for_budget, protect_window, query_scores
from hold_splits import load_raw, load_split
from prompts import build_prompt, get_prompt
from scoring import ROOT

QGEN = ("Read the passage below and write one short factual question that can be answered with a few words "
        "copied from the passage. Output only the question.\n\nPassage: {p}")

BUDGET = 0.10
PROTECT = 64
KERNEL_SIZE = 5
PREFILL_WINDOW = 31
SEED = 42
N_POOL_PROMPTS = 160
N_SEARCH = 32
N_VALID = 32
MIN_GAP = 0.05       # nats
MAX_TOKENS = 12      # tokens of the model's own answer that are scored
LAYER_POOL = 16
BEAM = 3
K_MAX = 12
SWAP_ROUNDS = 2
RESTARTS = 2
EXHAUSTIVE_TOP = 8
TAU = 0.70

def self_prompts(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int], calib_df: pd.DataFrame) -> list[dict[str, Any]]:
    # questions the model writes itself, with its own full-cache answers
    rng = np.random.default_rng(SEED)
    out = []
    for qid, q in calib_df.iterrows():
        paras = ["".join(s) for s in q["context"]["sentences"]]
        para = paras[int(rng.integers(len(paras)))]
        gq = generate_hold(model, tok, get_prompt(tok, QGEN.format(p=para)), None, stop_ids, max_new_tokens=40, record_masks=False)["answer"].strip().split("\n")[0]
        if len(gq.split()) < 3 or len(gq.split()) > 40:
            continue
        prompt = build_prompt(tok, q["context"], gq)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        r = generate_hold(model, tok, prompt, None, stop_ids, max_new_tokens=MAX_TOKENS, record_masks=False)
        yhat = r["generated_ids"][:MAX_TOKENS]
        if len(yhat) < 2:
            continue
        out.append({"id": qid, "question": gq, "ids": ids, "yhat": yhat})
    return out

@torch.inference_mode()
def capture(model: PreTrainedModel, ids: torch.Tensor, budget: float = BUDGET) -> dict[str, Any]:
    # one prefill: the full and the s_last-pruned cache of every layer, and the window scores
    n = ids.shape[1]
    n_kept = n_kept_for_budget(n, budget)
    prefix = n - protect_window(n, n_kept, PROTECT)
    s_last, s_win = {}, {}

    def hook(module: torch.nn.Module, args: tuple, kwargs: dict[str, Any], output: tuple) -> tuple:
        layer = module.layer_idx
        keys = kwargs["past_key_values"].layers[layer].keys
        hs, pe = kwargs["hidden_states"], kwargs["position_embeddings"]
        s_last[layer] = query_scores(module, hs[:, -1:], keys, pe, prefix_len=prefix, causal=True, kernel_size=KERNEL_SIZE)
        w = min(PREFILL_WINDOW, n)
        s_win[layer] = query_scores(module, hs[:, -w:], keys, pe, prefix_len=prefix, causal=True, kernel_size=KERNEL_SIZE)
        return output

    hooks = [layer.self_attn.register_forward_hook(hook, with_kwargs=True) for layer in get_decoder_layers(model)]
    cache = DynamicCache()
    try:
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    selector = HoldPress(budget=budget, protect=PROTECT)
    selector.start_question(n)
    full, pruned = [], []
    for layer in range(model.config.num_hidden_layers):
        k, v = cache.layers[layer].keys, cache.layers[layer].values
        idx = selector.select(s_last[layer], selector.n_kept)
        g = idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
        full.append((k, v))
        pruned.append((k.gather(2, g).contiguous(), v.gather(2, g).contiguous()))
    del cache
    return {"n": n, "budget": budget, "full": full, "pruned": pruned, "s_win": s_win}

@torch.inference_mode()
def answer_logprob(model: PreTrainedModel, cap: dict[str, Any], yhat: list[int], layer_set: Iterable[int]) -> float:
    # log p(yhat[1:]) with layer_set deferred and the other layers pruned with s_last
    n, layer_set = cap["n"], set(int(l) for l in layer_set)
    cache = DynamicCache()
    for layer in range(model.config.num_hidden_layers):
        k, v = cap["full"][layer] if layer in layer_set else cap["pruned"][layer]
        cache.update(k, v, layer)
    press = HoldPress(budget=cap["budget"], defer_layers=sorted(layer_set), prefill_window=PREFILL_WINDOW, protect=PROTECT, kernel_size=KERNEL_SIZE, record_masks=False)
    press.start_question(n)
    press.prefill_scores = {l: cap["s_win"][l] for l in layer_set}
    press.phase = "first_decode"
    dev = model.device
    with press(model):
        o1 = model(input_ids=torch.tensor([[yhat[0]]], device=dev), past_key_values=cache, position_ids=torch.tensor([[n]], device=dev), use_cache=True, logits_to_keep=1)
    lp = float(torch.log_softmax(o1.logits[0, -1].float(), -1)[yhat[1]])
    if len(yhat) > 2:
        t = len(yhat) - 2
        o2 = model(input_ids=torch.tensor([yhat[1:-1]], device=dev), past_key_values=cache, position_ids=torch.arange(n + 1, n + 1 + t, device=dev)[None], use_cache=True)
        lps = torch.log_softmax(o2.logits[0].float(), -1)
        lp += float(lps[torch.arange(t, device=dev), torch.tensor(yhat[2:], device=dev)].sum())
    del cache
    return lp

def fidelity_matrix(model: PreTrainedModel, prompts: list[dict[str, Any]], layer_sets: list[list[int]]) -> np.ndarray:
    M = np.zeros((len(prompts), len(layer_sets)))
    for i, p in enumerate(prompts):
        cap = capture(model, p["ids"])
        for j, layer_set in enumerate(layer_sets):
            M[i, j] = answer_logprob(model, cap, p["yhat"], layer_set)
        del cap
        torch.cuda.empty_cache()
    return M

def lower_bound(diff: np.ndarray, n_boot: int = 5000, seed: int = 0) -> float:
    # one-sided 95%
    rng = np.random.default_rng(seed)
    m = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(1)
    return float(np.percentile(m, 5))

def run_search(model: PreTrainedModel, prompts: list[dict[str, Any]], n_layers: int) -> dict[str, Any]:
    all_layers = list(range(n_layers))
    M0 = fidelity_matrix(model, prompts, [[], all_layers])
    gap = M0[:, 1] - M0[:, 0]
    order = np.argsort(-gap)
    keep = [int(i) for i in order if gap[i] >= MIN_GAP][: N_SEARCH + N_VALID]
    if len(keep) < 8:
        keep = [int(i) for i in order[: max(8, N_SEARCH + N_VALID)]]
    rng = np.random.default_rng(1)
    rng.shuffle(keep)
    half = len(keep) // 2
    search_p, valid_p = [prompts[i] for i in keep[:half]], [prompts[i] for i in keep[half:]]

    evaluated = {}  # frozenset of layers -> per-prompt log-probs on the search half

    def evaluate(sets: list[list[int]]) -> list[np.ndarray]:
        # only the sets not seen before are computed
        new = [s for s in dict.fromkeys(tuple(sorted(s)) for s in sets) if frozenset(s) not in evaluated]
        if new:
            M = fidelity_matrix(model, search_p, [list(s) for s in new])
            for j, s in enumerate(new):
                evaluated[frozenset(s)] = M[:, j]
        return [evaluated[frozenset(tuple(sorted(s)))] for s in sets]

    none_v, all_v = evaluate([[], all_layers])
    singles = evaluate([[l] for l in all_layers])
    gain1 = np.array([float((v - none_v).mean()) for v in singles])
    pool = [int(l) for l in np.argsort(-gain1)[:LAYER_POOL]]

    # beam search over set sizes
    beams = [()]
    best_by_k = {0: ((), float(none_v.mean()))}
    for k in range(1, min(K_MAX, len(pool)) + 1):
        cands = list(dict.fromkeys(tuple(sorted(b + (l,))) for b in beams for l in pool if l not in b))
        means = [float(v.mean()) for v in evaluate([list(c) for c in cands])]
        top = np.argsort(means)[::-1][:BEAM]
        beams = [cands[i] for i in top]
        best_by_k[k] = (cands[top[0]], means[top[0]])
        print(f"k={k:2d} best {band_name(cands[top[0]])} mean log-prob {means[top[0]]:.3f}")

    # smallest k whose best set is not distinguishable from the overall best
    k_best = max(best_by_k, key=lambda k: best_by_k[k][1])
    v_best = evaluated[frozenset(best_by_k[k_best][0])] if k_best > 0 else none_v
    k_star = k_best
    for k in sorted(best_by_k):
        if k == 0:
            continue
        if lower_bound(v_best - evaluated[frozenset(best_by_k[k][0])]) <= 0:
            k_star = k
            break
    start_set = tuple(best_by_k[k_star][0])

    def swap_search(layer_set: Iterable[int], rounds: int) -> tuple[tuple[int, ...], float]:
        # replaces one layer at a time with a better pool layer
        layer_set = tuple(sorted(layer_set))
        cur = float(evaluate([list(layer_set)])[0].mean())
        for _ in range(rounds):
            ins = [l for l in pool if l not in layer_set]
            cands = [tuple(sorted([x for x in layer_set if x != o] + [i])) for o in layer_set for i in ins]
            if not cands:
                break
            vals = [float(v.mean()) for v in evaluate([list(c) for c in cands])]
            j = int(np.argmax(vals))
            if vals[j] <= cur + 1e-9:
                break
            layer_set, cur = cands[j], vals[j]
        return layer_set, cur

    swap_set, swap_v = swap_search(start_set, SWAP_ROUNDS)
    restarts = []
    rr = np.random.default_rng(7)
    for _ in range(RESTARTS):
        s0 = tuple(sorted(rr.choice(pool, size=len(swap_set), replace=False).tolist()))
        sr, vr = swap_search(s0, SWAP_ROUNDS)
        restarts.append({"start": band_name(s0), "end": band_name(sr), "mean_lp": vr, "jaccard_with_main": len(set(sr) & set(swap_set)) / len(set(sr) | set(swap_set))})

    # exhaustive check among the best single layers
    top8 = sorted(int(l) for l in np.argsort(-gain1)[:EXHAUSTIVE_TOP])
    ex = []
    for k in range(max(1, len(swap_set) - 1), min(len(top8), len(swap_set) + 1) + 1):
        ex += list(itertools.combinations(top8, k))
    ex_vals = [float(v.mean()) for v in evaluate([list(c) for c in ex])]
    final_set = swap_set
    if ex and max(ex_vals) > swap_v + 1e-9:
        final_set = ex[int(np.argmax(ex_vals))]

    # stability: bootstrap the search prompts and pick the best evaluated set of the final size
    same = [(s, v) for s, v in evaluated.items() if len(s) == len(final_set)]
    rb = np.random.default_rng(3)
    freq = np.zeros(n_layers)
    for _ in range(300):
        ii = rb.integers(0, len(search_p), len(search_p))
        s, _v = max(same, key=lambda sv: float(sv[1][ii].mean()))
        for l in s:
            freq[l] += 1
    freq /= 300
    return {"gap": gap, "search": search_p, "valid": valid_p, "gain1": gain1, "best_by_k": best_by_k, "k_star": k_star,
            "final": tuple(final_set), "restarts": pd.DataFrame(restarts), "freq": freq}

def validation_table(model: PreTrainedModel, valid_prompts: list[dict[str, Any]], named_sets: dict[str, list[int]], n_layers: int) -> pd.DataFrame:
    sets = {"none": [], "all layers": list(range(n_layers)), **named_sets}
    MV = fidelity_matrix(model, valid_prompts, list(sets.values()))
    table = pd.DataFrame({"set": [band_name(s) if s else "none" for s in sets.values()],
                          "size": [len(s) for s in sets.values()], "mean_logprob": MV.mean(0)}, index=list(sets))
    none_lp, all_lp = table.loc["none", "mean_logprob"], table.loc["all layers", "mean_logprob"]
    table["gap_closed_%"] = 100 * (table["mean_logprob"] - none_lp) / max(1e-9, all_lp - none_lp)
    return table

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    args = parser.parse_args()

    model, tok, _ = load_model(args.model)
    stop_ids = get_stop_ids(model, tok)
    n_layers = model.config.num_hidden_layers
    calib_df = load_split("calib", load_raw()).iloc[:N_POOL_PROMPTS]
    prompts = self_prompts(model, tok, stop_ids, calib_df)
    print(f"usable self-written prompts: {len(prompts)} of {len(calib_df)}")

    found = run_search(model, prompts, n_layers)
    print(f"informative prompts: search {len(found['search'])}, validation {len(found['valid'])}")
    print(f"mean gap (all layers deferred - none): {found['gap'].mean():.3f} nats")
    print(f"k* = {found['k_star']} | final set after swaps and exhaustive check: {band_name(found['final'])}")

    named = {f"beam k={k}": list(s) for k, (s, _m) in found["best_by_k"].items() if k > 0}
    named["final"] = list(found["final"])
    table = validation_table(model, found["valid"], named, n_layers)
    beam_filt = table.index.str.startswith("beam")
    reach_filt = table["gap_closed_%"] >= 100 * TAU
    reach = table[beam_filt & reach_filt]
    smallest = reach.sort_values("size").iloc[0] if len(reach) else None
    print(table.round(3).to_string())
    print("smallest beam set closing >= 70% of the gap:", "none" if smallest is None else smallest["set"])

    model_tag = re.sub(r"[^a-zA-Z0-9]+", "_", args.model).strip("_").lower()
    out_dir = ROOT / "results" / "hold" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "calibration_validation.csv")
    pd.DataFrame({"gain1": found["gain1"], "freq": found["freq"]}).to_csv(out_dir / "calibration_layer_gains.csv")
    found["restarts"].to_csv(out_dir / "calibration_restarts.csv", index=False)
    print("saved to", out_dir)
