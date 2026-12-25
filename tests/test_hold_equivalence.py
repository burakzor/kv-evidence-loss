from __future__ import annotations
import contextlib
import gc
import json
import math
import re
import string
import sys
import time
import types
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from collections.abc import Callable, Iterable
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, PreTrainedModel, Qwen3Config, Qwen3ForCausalLM
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import hold_calibration
import hold_generation
import hold_press
import hold_splits
import hold_stats
import run_hold

torch.manual_seed(0)
torch.use_deterministic_algorithms(True)

def notebook_cells(path: str) -> dict[str, str]:
    # keyed by the tag in the first line, e.g. 'Cell 5.1' or 'Cell W0'
    cells = {}
    for c in json.load(open(path))["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        m = re.match(r"# Cell ([\w.]+)", src)
        if m:
            cells[m.group(1)] = src
    return cells

def cut(src: str, start: str, end: str | None = None) -> str:
    # from the first start up to, not including, the next end
    i = src.index(start)
    j = src.index(end, i + 1) if end else len(src)
    return src[i:j]

def old_namespace(cells: dict[str, str], model: PreTrainedModel, budget: float = 0.10) -> dict[str, Any]:
    ns = {"torch": torch, "nn": nn, "F": F, "np": np, "pd": pd, "math": math, "re": re, "string": string, "time": time,
          "contextlib": contextlib, "gc": gc, "dataclass": dataclass, "field": field, "Any": Any, "Sequence": Sequence,
          "Counter": Counter, "DynamicCache": DynamicCache, "repeat_kv": repeat_kv, "rotate_half": rotate_half,
          "BasePress": object, "KVPRESS_AVAILABLE": False, "repo_scoring": None, "print": lambda *a, **k: None,
          "BASE_VRAM_MB": 0.0, "model": model, "BUDGET": budget, "N_LAYERS": model.config.num_hidden_layers,
          "clear_cuda_cache": lambda: None, "tqdm": lambda x, **k: x,
          "CONFIG": {"budget": budget, "prefill_window": 31, "protect_window": 64, "kernel_size": 5, "non_band_mode": "s_last",
                     "weighting_mode": "balanced", "y1_weight": 0.50, "decay_gamma": 0.90, "max_new_tokens": 64}}
    from scipy.stats import binomtest
    ns["_scipy_binomtest"] = binomtest
    exec(cells["3.2"], ns)
    exec(cells["5.1"], ns)
    exec(cut(cells["5.2"], "def _sync_cuda", "# ------"), ns)
    exec(cut(cells["2.2"], "_PUNCT", 'print("Scoring'), ns)
    w0 = cells["W0"]
    exec(cut(w0, "def _gather_kv", "@dataclass\nclass DraftDeferPress"), ns)
    ns["_hh_args"] = lambda b: dict(budget=budget if b is None else b, non_band_mode="s_last", prefill_window=31,
                                    protect_window=64, kernel_size=5, weighting_mode="balanced", y1_weight=0.50,
                                    decay_gamma=0.90)
    exec(cut(w0, "@torch.inference_mode()\ndef fid_capture", "def fid_matrix"), ns)
    y0 = cells["Y0"]
    exec(cut(y0, "@dataclass\nclass SparseHoldPress", "def _hh_args"), ns)
    exec(cut(y0, "def f_nodefer", "def nd_name"), ns)
    exec(cut(cells["X3a"], "def band_name", "def sfx"), ns)
    exec(cut(w0, "def f_partial", "def f_draft"), ns)
    z0 = cells["Z0"]
    exec(cut(z0, "def paired_boot", "# self-answer"), ns)
    x3a = cells["X3a"]
    exec(cut(x3a, "def boot_ci", "def acc_table"), ns)
    exec(cut(x3a, "def cochran_q", "R = {}"), ns)
    return ns

class FakeTok:
    # a prompt is a string of space-separated token ids
    eos_token_id = None

    def __call__(self, prompt: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> dict[str, Any]:
        ids = [int(x) for x in prompt.split()]
        return {"input_ids": torch.tensor([ids])}

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)

def tiny_models() -> dict[str, PreTrainedModel]:
    common = dict(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=4096, attn_implementation="sdpa")
    torch.manual_seed(1)
    qwen = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **common)).eval()
    torch.manual_seed(2)
    llama = LlamaForCausalLM(LlamaConfig(**common)).eval()
    return {"qwen3-like": qwen, "llama-like": llama}

def method_pairs(n_layers: int) -> list[tuple]:
    # name, old press factory, new press factory
    def old(ns: dict[str, Any], cls: str = "HopHoldKVv2Press", **kw: Any) -> Callable[[], Any]:
        base = dict(budget=0.10, non_band_mode="s_last", prefill_window=31, protect_window=64, kernel_size=5, weighting_mode="balanced", y1_weight=0.50, decay_gamma=0.90)
        base.update(kw)
        return lambda: ns[cls](**base)

    def new(**kw: Any) -> Callable[[], hold_press.HoldPress]:
        base = dict(budget=0.10, non_band_mode="s_last", prefill_window=31, protect=64, kernel_size=5, weighting_mode="balanced", y1_weight=0.50, decay_gamma=0.90)
        base.update(kw)
        return lambda: hold_press.HoldPress(**base)

    band = [2, 3]
    all_layers = list(range(n_layers))
    return [
        ("full (budget 1.0)", lambda ns: old(ns, budget=1.0, defer_layers=band), new(budget=1.0, defer_layers=band)),
        ("s_last", lambda ns: old(ns, defer_layers=()), new()),
        ("snapkv", lambda ns: old(ns, defer_layers=(), non_band_mode="snapkv", snapkv_window=64),
         new(non_band_mode="snapkv", snapkv_window=64)),
        ("deferkv", lambda ns: old(ns, defer_layers=all_layers, weighting_mode="deferkv_decay"),
         new(defer_layers=all_layers, weighting_mode="deferkv_decay")),
        ("band", lambda ns: old(ns, defer_layers=band), new(defer_layers=band)),
        ("band prefill_only", lambda ns: old(ns, defer_layers=band, weighting_mode="prefill_only"),
         new(defer_layers=band, weighting_mode="prefill_only")),
        ("band y1_only", lambda ns: old(ns, defer_layers=band, weighting_mode="y1_only"), new(defer_layers=band, weighting_mode="y1_only")),
        ("band l1_balanced", lambda ns: old(ns, defer_layers=band, weighting_mode="l1_balanced"),
         new(defer_layers=band, weighting_mode="l1_balanced")),
        ("band budget 0.2", lambda ns: old(ns, budget=0.2, defer_layers=[1, 4]), new(budget=0.2, defer_layers=[1, 4])),
        ("nodefer", lambda ns: old(ns, cls="SparseHoldPress", defer_layers=(), window_layers=band), new(window_layers=band)),
        ("y1 only in part", lambda ns: old(ns, cls="SparseHoldPress", defer_layers=all_layers, y1_layers=band),
         new(defer_layers=all_layers, y1_layers=band)),
        ("partial m=0.20", lambda ns: old(ns, cls="PartialDeferPress", defer_layers=band, cand_budget=0.20),
         new(defer_layers=band, pool=0.20)),
        ("partial m=0.50 decay", lambda ns: old(ns, cls="PartialDeferPress", defer_layers=band, cand_budget=0.50,
                                                weighting_mode="deferkv_decay"),
         new(defer_layers=band, pool=0.50, weighting_mode="deferkv_decay")),
        ("partial m=0.05 (pool < budget)", lambda ns: old(ns, cls="PartialDeferPress", defer_layers=band, cand_budget=0.05),
         new(defer_layers=band, pool=0.05)),
        ("partial m covers all", lambda ns: old(ns, cls="PartialDeferPress", defer_layers=band, cand_budget=1.0),
         new(defer_layers=band, pool=1.0)),
    ]

def same_result(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    # names of the fields that differ
    diff = []
    for k in ["answer", "generated_ids", "prompt_tokens", "new_tokens", "truncated", "prompt_kept_fraction",
              "kv_pre_y1_mb", "kv_post_y1_mb", "pre_y1_lens", "post_y1_lens"]:
        if a[k] != b[k]:
            diff.append(k)
    if (a["kept_mask"] is None) != (b["kept_mask"] is None):
        diff.append("kept_mask")
    elif a["kept_mask"] is not None and not np.array_equal(a["kept_mask"], b["kept_mask"]):
        diff.append("kept_mask")
    return diff

def test_generation(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    tok = FakeTok()
    rng = np.random.default_rng(0)
    prompts = [" ".join(str(x) for x in rng.integers(0, 97, n)) for n in (120, 333, 900)]
    n_checks, failures = 0, []
    for mname, model in models.items():
        ns = old_namespace(cells, model)
        for name, old_f, new_f in method_pairs(model.config.num_hidden_layers):
            for p in prompts:
                for stop in (set(), {int(rng.integers(0, 97))}):
                    for max_new in (1, 2, 12):
                        a = ns["generate_one"](model, tok, p, press=old_f(ns)(), stop_ids=stop, max_new_tokens=max_new, record_masks=True, return_layer_lens=True)
                        b = hold_generation.generate_hold(model, tok, p, new_f(), stop, max_new_tokens=max_new, record_masks=True, return_layer_lens=True)
                        d = same_result(a, b)
                        n_checks += 1
                        if d:
                            failures.append((mname, name, len(p.split()), max_new, d))
        # full cache without a press
        p = prompts[1]
        a = ns["generate_one"](model, tok, p, press=None, stop_ids=set(), max_new_tokens=8, return_layer_lens=True)
        b = hold_generation.generate_hold(model, tok, p, None, set(), max_new_tokens=8, return_layer_lens=True)
        n_checks += 1
        if same_result(a, b):
            failures.append((mname, "no press", 333, 8, same_result(a, b)))
    print(f"generation: {n_checks} comparisons, {len(failures)} differ")
    for f in failures[:10]:
        print("  DIFF", f)
    return not failures

def test_masks_are_meaningful(models: dict[str, PreTrainedModel]) -> bool:
    tok = FakeTok()
    model = models["qwen3-like"]
    p = " ".join(str(x) for x in np.random.default_rng(5).integers(0, 97, 900))
    r = hold_generation.generate_hold(model, tok, p, hold_press.HoldPress(defer_layers=[2, 3]), set(), max_new_tokens=4, return_layer_lens=True)
    ok = r["pre_y1_lens"] == [90, 90, 900, 900, 90, 90] and r["post_y1_lens"] == [91] * 6
    ok &= abs(r["prompt_kept_fraction"] - 0.10) < 1e-9
    r2 = hold_generation.generate_hold(model, tok, p, hold_press.HoldPress(defer_layers=[2, 3], pool=0.2), set(), max_new_tokens=4, return_layer_lens=True)
    ok &= r2["pre_y1_lens"] == [90, 90, 180, 180, 90, 90] and r2["post_y1_lens"] == [91] * 6
    print("pruning lengths as expected:", ok)
    return ok

def test_calibration(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    rng = np.random.default_rng(1)
    worst = 0.0
    n = 0
    for model in models.values():
        ns = old_namespace(cells, model)
        hold_calibration.BUDGET = 0.10
        for length in (200, 700):
            ids = torch.tensor([rng.integers(0, 97, length).tolist()])
            yhat = rng.integers(0, 97, 12).tolist()
            cap_old = ns["fid_capture"](ids)
            cap_new = hold_calibration.capture(model, ids)
            for l in range(model.config.num_hidden_layers):
                assert torch.equal(cap_old["pruned"][l][0], cap_new["pruned"][l][0])
                assert torch.equal(cap_old["s_win"][l], cap_new["s_win"][l])
            for layer_set in ([], [2], [1, 3, 4], list(range(model.config.num_hidden_layers))):
                a = ns["fid_logprob"](cap_old, yhat, layer_set)
                b = hold_calibration.answer_logprob(model, cap_new, yhat, layer_set)
                worst = max(worst, abs(a - b))
                n += 1
    print(f"calibration: {n} log-probs, largest difference {worst:.3g}")
    return worst == 0.0

def test_stats(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    ns = old_namespace(cells, models["qwen3-like"])
    rng = np.random.default_rng(3)
    ok = True
    for _ in range(5):
        idx = [f"q{i}" for i in range(300)]
        a = pd.DataFrame({"contains_alias": rng.random(300) < 0.55, "f1": rng.random(300)}, index=idx)
        b = pd.DataFrame({"contains_alias": rng.random(300) < 0.48, "f1": rng.random(300)}, index=idx)
        for metric in ("contains_alias", "f1"):
            r_old, r_new = ns["paired_significance"](a, b, metric=metric), hold_stats.paired_test(a, b, metric=metric)
            # NaN (no McNemar for F1) is equal to NaN here
            ok &= r_old.keys() == r_new.keys() and all(
                r_old[k] == r_new[k] or (isinstance(r_old[k], float) and math.isnan(r_old[k]) and math.isnan(r_new[k]))
                for k in r_old)
        ok &= ns["boot_ci"](a["contains_alias"]) == hold_stats.boot_ci(a["contains_alias"])
        r_old = ns["paired_boot"](a["contains_alias"], b["contains_alias"])
        r_new = hold_stats.paired_boot(a["contains_alias"], b["contains_alias"])
        ok &= r_old["diff"] == r_new["diff"] and np.array_equal(r_old["ci90"], r_new["ci90"])
        c = pd.DataFrame({"contains_alias": rng.random(300) < 0.4}, index=idx)
        ok &= ns["cochran_q"]({"a": a, "b": b, "c": c}, ["a", "b", "c"]) == hold_stats.cochran_q({"a": a, "b": b, "c": c}, ["a", "b", "c"])
    exec(cut(cells["W0"], "def tost(", "def tost_rows"), ns)
    for _ in range(5):
        x = rng.random(300) < 0.56
        y = rng.random(300) < 0.55
        t_old, t_new = ns["tost"](x, y), hold_stats.tost(x, y)
        lo, hi = t_new["ci90_low"], t_new["ci90_high"]
        ok &= t_old["noninferior"] == t_new["noninferior"] and t_old["equivalent"] == t_new["equivalent"]
        ok &= t_old["ci90"] == f"[{lo:+.1f}, {hi:+.1f}]" and t_old["diff"] == t_new["diff"]
    # A/B retention from a mask, against the notebook (one span per paragraph, as in the held and fresh sets)
    kept = rng.random((6, 2, 500)) < 0.1
    spans = pd.DataFrame({"id": ["q1", "q1"], "sentence_tag": ["A", "B"], "tok_start": [40, 300], "tok_end": [120, 410], "n_tokens": [500, 500]}).set_index("id")
    ok &= ns["compute_ab_retention"]("q1", kept, spans) == hold_stats.ab_retention(kept, spans)
    # matched-peak budget: the rule of notebook cell W16 (measured pre-y1 share rounded up to a whole percent)
    ours = pd.DataFrame({"kv_pre_y1_mb": rng.uniform(20, 30, 50)})
    full = pd.DataFrame({"kv_pre_y1_mb": rng.uniform(190, 200, 50)})
    pre = 100.0 * float(ours["kv_pre_y1_mb"].mean()) / float(full["kv_pre_y1_mb"].mean())
    ok &= hold_stats.matched_budget(ours, full) == float(np.ceil(pre - 1e-6)) / 100.0
    for pred, gold, al in [("The Sacramento Kings", "Sacramento Kings", ()), ("kings", "Sacramento Kings", ("Kings",)),
                           ("yes", "no", ()), ("1990 and 1991", "1990", ("1991",))]:
        ok &= ns["score_prediction"](pred, gold, al) == hold_stats.score_hold(pred, gold, al)
    print("statistics and scoring identical:", ok)
    return ok

def test_make_press(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    tok = FakeTok()
    p = " ".join(str(x) for x in np.random.default_rng(7).integers(0, 97, 700))
    failures = 0
    for model in models.values():
        ns = old_namespace(cells, model)
        L = model.config.num_hidden_layers
        cases = [
            (ns["f_hh"]([]), ("s_last", [], 0.10, None, None)),
            (ns["f_snap"](), ("snapkv", [], 0.10, None, None)),
            (ns["f_defer"](), ("deferkv", [], 0.10, None, None)),
            (ns["f_hh"]([2, 3]), ("band", [2, 3], 0.10, None, None)),
            (ns["f_hh"]([1, 4], budget=0.2), ("band", [1, 4], 0.2, None, None)),
            (ns["f_nodefer"]([2, 3]), ("nodefer", [2, 3], 0.10, None, None)),
            (ns["f_partial"]([2, 3], 0.2), ("band", [2, 3], 0.10, 0.2, None)),
            (ns["f_y1only"](list(range(L)), [2, 3]), ("band", list(range(L)), 0.10, None, [2, 3])),
            (ns["f_hh"]([], budget=0.12), ("s_last", [], 0.12, None, None)),
        ]
        for old_f, (method, layers, budget, pool, y1) in cases:
            a = ns["generate_one"](model, tok, p, press=old_f(), stop_ids=set(), max_new_tokens=6, return_layer_lens=True)
            b = hold_generation.generate_hold(model, tok, p, run_hold.make_press(method, layers, budget, pool, y1, L), set(), max_new_tokens=6, return_layer_lens=True)
            if same_result(a, b):
                failures += 1
                print("  DIFF", method, layers, budget, pool, y1, same_result(a, b))
    names_ok = (run_hold.method_name("band", [18, 19, 20, 21, 22, 23], 0.1, None, None) == ns["band_name"](range(18, 24))
                and run_hold.method_name("s_last", [], 0.12, None, None) == "All-Layer s_last @rho=0.12"
                and run_hold.method_name("band", [19, 20, 22], 0.1, 0.2, None) == "band{19,20,22} partial m=0.20")
    print(f"make_press: {2 * 9} methods compared, {failures} differ | method names as in the notebooks: {names_ok}")
    return failures == 0 and names_ok

def fake_fidelity(prompts: list[dict[str, Any]], sets: list[list[int]]) -> np.ndarray:
    M = np.zeros((len(prompts), len(sets)))
    for i, p in enumerate(prompts):
        r = np.random.default_rng(int(p["id"][1:]))
        base, gains = -40 + r.normal(), np.abs(r.normal(0.0, 0.03, 12))
        gains[[3, 5, 7]] += r.uniform(0.3, 0.6, 3)  # a few layers carry most of the gain, so k* is small
        for j, layer_set in enumerate(sets):
            key = sum((l + 1) * 31 ** k for k, l in enumerate(sorted(layer_set)))
            noise = np.random.default_rng(key * 1000 + i).normal(0, 0.02)
            M[i, j] = base + sum(gains[l] for l in layer_set) * (1 - 0.06 * len(layer_set)) + noise
    return M

def test_calibration_search(cells: dict[str, str]) -> bool:
    n_layers = 12
    prompts = [{"id": f"p{i}"} for i in range(70)]
    ns = {"np": np, "pd": pd, "time": time, "itertools": __import__("itertools"), "print": lambda *a, **k: None,
          "display": lambda *a, **k: None, "N_LAYERS": n_layers, "fid_prompts": lambda: prompts,
          "fid_matrix": lambda P, sets, desc="": fake_fidelity(P, sets), "WR": {}, "PEAK": [3, 4, 5], "BAND": [2, 3, 4],
          "Z": {"equiv_margin": 3.0}, "EXT_DIR": Path("/tmp/hold_w7_test"), "load_run": lambda *a, **k: None,
          "fresh": lambda *a, **k: pd.DataFrame(), "FRESH": pd.DataFrame(), "f_hh": lambda *a, **k: None, "FULLK": "f", "SLASTK": "s",
          "DEFERK": "d", "PEAKK": "p", "acc_table": lambda res: pd.DataFrame(columns=["n", "acc", "acc_lo", "acc_hi", "EM", "F1", "pre_y1_mb", "pre_y1_pct"]),
          "pairs_table": lambda *a: pd.DataFrame(), "tost_rows": lambda *a, **k: pd.DataFrame(), "w_block": lambda *a: None,
          "WCFG": {"fid_min_gap": 0.05, "fid_n_search": 32, "fid_n_valid": 32, "fid_pool": 16, "fid_beam": 3, "fid_kmax": 12,
                   "fid_swap_rounds": 2, "fid_restarts": 2, "fid_exhaustive_top": 8}}
    ns["EXT_DIR"].mkdir(exist_ok=True)
    exec(cut(cells["X3a"], "def band_name", "def f_hh"), ns)
    exec(cut(cells["W0"], "def _boot_le", "# rough time"), ns)
    exec(cells["W7"], ns)
    ns["w7_fidelity_calibration"]()
    old = ns["WR"]["W7"]

    real_matrix, real_lower = hold_calibration.fidelity_matrix, hold_calibration.lower_bound
    hold_calibration.fidelity_matrix = lambda model, P, sets: fake_fidelity(P, sets)
    try:
        found = hold_calibration.run_search(None, prompts, n_layers)
        named = {f"beam k={k}": list(s) for k, (s, _m) in found["best_by_k"].items() if k > 0}
        named["final"] = list(found["final"])
        table = hold_calibration.validation_table(None, found["valid"], named, n_layers)

        # k* rule at its boundary: a lower bound of exactly 0 must count as "not worse" (<= 0) in both versions
        boundary = lambda diff, n_boot=5000, seed=0: 0.0 if diff.mean() < 0.4 else 1.0
        ns["_boot_le"] = boundary
        hold_calibration.lower_bound = boundary
        ns["WR"] = {}
        ns["w7_fidelity_calibration"]()
        old_b = ns["WR"]["W7"]
        found_b = hold_calibration.run_search(None, prompts, n_layers)
    finally:
        hold_calibration.fidelity_matrix, hold_calibration.lower_bound = real_matrix, real_lower

    ok = np.array_equal(old["gain1"], found["gain1"]) and np.array_equal(old["freq"], found["freq"])
    ok &= old["beam"] == {k: hold_press.band_name(s) for k, (s, _m) in found["best_by_k"].items()}
    ok &= old["final"] == hold_press.band_name(found["final"]) and old["k_star"] == len(found["final"])
    ok &= old["restarts"].equals(found["restarts"])
    rows = ["none", "all layers", "final"] + [k for k in named if k.startswith("beam")]
    ok &= np.array_equal(old["valid"].loc[rows, "gap_closed_%"].to_numpy(), table.loc[rows, "gap_closed_%"].to_numpy())
    ok_b = old_b["final"] == hold_press.band_name(found_b["final"]) and found_b["k_star"] < found["k_star"]
    ok_b &= np.array_equal(old_b["freq"], found_b["freq"])
    print(f"calibration search: k*={found['k_star']}, final {hold_press.band_name(found['final'])} | identical to W7: {ok}")
    print(f"k* boundary case: k*={found_b['k_star']}, final {hold_press.band_name(found_b['final'])} | identical to W7: {ok_b}")
    ok &= ok_b
    return ok

def test_self_prompts_and_stop_ids(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    model = models["qwen3-like"]

    class ChatTok(FakeTok):
        # characters become token ids
        chat_template = "plain"

        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True, enable_thinking: bool = False) -> str:
            return "<user>" + messages[0]["content"] + "<assistant>"

        def __call__(self, prompt: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> dict[str, Any]:
            ids = [ord(c) % 97 for c in prompt][-400:]
            return {"input_ids": torch.tensor([ids])}

        def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids[: (ids[0] % 30) + 1]) if ids else ""

    tok = ChatTok()
    rows = []
    for i in range(40):
        titles = [f"T{i}{j}" for j in range(10)]
        rows.append({"id": f"c{i}", "question": "", "context": {"title": titles, "sentences": [[f"Text {j} on {t}."] for j, t in enumerate(titles)]}})
    calib_df = pd.DataFrame(rows).set_index("id")
    stop_ids = set(range(0, 97, 6))  # frequent stops: answers of every length, so the length filters matter

    ns = old_namespace(cells, model)
    ns.update({"REPO_AVAILABLE": False, "tok": tok, "STOP_IDS": stop_ids, "FRESH": pd.DataFrame(index=[]), "HELD": pd.DataFrame(index=[]),
               "WCFG": {"fid_n_pool": 40, "fid_max_tokens": 12}, "load_hotpotqa_splits": lambda **k: (calib_df, None, None)})
    ns["CONFIG"]["seed"] = 42
    exec(cut(cells["2.1"], "INSTRUCTION = ", "def load_hotpotqa_splits"), ns)
    exec(cut(cells["W0"], "QGEN = (", "@torch.inference_mode()\ndef fid_capture"), ns)
    exec(cut(cells["W0"], "def fid_prompts", "def _boot_le"), ns)
    old_p = ns["fid_prompts"]()
    new_p = hold_calibration.self_prompts(model, tok, stop_ids, calib_df)
    ok = len(old_p) == len(new_p) and all(
        a["id"] == b["id"] and a["question"] == b["question"] and a["yhat"] == b["yhat"] and torch.equal(a["ids"], b["ids"])
        for a, b in zip(old_p, new_p))
    lens = sorted(len(p["yhat"]) for p in new_p)
    print(f"self-written prompts: {len(new_p)} of {len(calib_df)} kept, answer lengths {lens[0]}..{lens[-1]} | identical to fid_prompts: {ok}")

    exec(cut(cells["3.1"], "def get_stop_ids", "def load_model_and_tokenizer"), ns)
    ok_stop = True
    for eos in (7, [7, 9], (3,), None):
        for tok_eos in (7, 11, None):
            m = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=eos))
            t = types.SimpleNamespace(eos_token_id=tok_eos)
            ok_stop &= ns["get_stop_ids"](m, t) == hold_generation.get_stop_ids(m, t)
    print("stop ids identical to get_stop_ids:", ok_stop)
    return ok and ok_stop

def test_splits(cells: dict[str, str]) -> bool:
    rng = np.random.default_rng(4)
    rows = []
    for i in range(4000):
        qtype = "bridge" if rng.random() < 0.8 else "comparison"
        ans = "yes" if rng.random() < 0.05 else f"answer {i}"
        titles = [f"T{i}_{j}" for j in range(10)]
        sents = [[f"Sentence about {t}."] for t in titles]
        mode = rng.random()
        if mode < 0.85:   # answer in exactly one supporting paragraph
            sents[1] = [f"Here is {ans} inside."]
        elif mode < 0.95:  # in both
            sents[0] = [f"{ans} one."]
            sents[1] = [f"{ans} two."]
        rows.append({"id": f"id{i:05d}", "type": qtype, "answer": ans, "question": f"Q{i}?",
                     "context": {"title": titles, "sentences": sents},
                     "supporting_facts": {"title": [titles[0], titles[1]], "sent_id": [0, 0]}})
    raw_df = pd.DataFrame(rows).set_index("id")

    class OffsetTok:
        # character tokenizer with offsets, enough for the A/B spans
        chat_template = None

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict[str, Any]:
            return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True, enable_thinking: bool = False) -> str:
            return messages[0]["content"]

    tok = OffsetTok()
    # new
    splits_df, _ = hold_splits.build_splits(raw_df, tok)
    held_filt = splits_df["split"] == "held"
    fresh_filt = splits_df["split"] == "fresh"
    calib_filt = splits_df["split"] == "calib"
    new_held = splits_df.loc[held_filt, "id"].tolist()
    new_fresh = splits_df.loc[fresh_filt, "id"].tolist()
    new_calib = splits_df.loc[calib_filt, "id"].tolist()

    # old: load_hotpotqa_splits, X2 and the FRESH block of Y0 on the same data, in the mode the Colab runs used
    # (the repository was not available: "[Standalone Mode]" in the executed notebooks)
    ns = {"np": np, "pd": pd, "Any": Any, "REPO_AVAILABLE": False, "REPO_ROOT": None, "print": lambda *a, **k: None}
    ns["load_dataset"] = lambda *a, **k: raw_df.reset_index().to_dict("records")
    src = cells["2.1"]
    exec(cut(src, "def load_hotpotqa_splits", "calib_df, eval_df, SPANS_DF"), ns)
    calib_df, eval_df, _ = ns["load_hotpotqa_splits"](eval_split="clean_169", n_calib=32, n_eval=100, seed=42)
    ns.update({"calib_df": calib_df, "eval_df": eval_df, "CONFIG": {"n_calib": 32, "seed": 42},
               "contains_score": hold_splits.contains_score, "tqdm": lambda x, **k: x, "tok": tok,
               "build_qa_prompt": lambda t, c, q: hold_splits.build_prompt(t, c, q),
               "EXT": {"n_heldout": 300, "n_place": 200, "seed": 1234}, "Y": {"n_fresh": 400}})
    x2 = cells["X2"].replace('from datasets import load_dataset\n', '')
    x2 = x2.replace('_raw = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")\nRAW_DF = pd.DataFrame(_raw).set_index("id")', 'RAW_DF = raw_df')
    ns["raw_df"] = raw_df
    exec(x2.split('print("Example spans:"')[0], ns)
    y0 = cells["Y0"]
    fresh_src = cut(y0, "_clean_all = HELDOUT_ALL.loc[_keep]", 'assert set(FRESH.index).isdisjoint(HELD.index)')
    exec(fresh_src, ns)
    old_calib, _, _ = ns["load_hotpotqa_splits"](eval_split="heldout_800", n_calib=400, n_eval=1, seed=42)
    ok = (list(ns["HELD"].index) == new_held and list(ns["FRESH"].index) == new_fresh
          and list(old_calib.index) == new_calib[:400] and list(ns["PLACE"].index) == new_held[:200])
    # load_split must return the saved order even if the file rows are shuffled
    real_path = hold_splits.SPLITS_PATH
    hold_splits.SPLITS_PATH = Path("/tmp/hold_split_test_splits.csv")
    try:
        splits_df.sample(frac=1.0, random_state=0).to_csv(hold_splits.SPLITS_PATH, index=False)
        ok &= list(hold_splits.load_split("held", raw_df).index) == new_held
        ok &= list(hold_splits.load_split("place", raw_df).index) == new_held[:200]
        ok &= list(hold_splits.load_split("fresh", raw_df).index) == new_fresh
        ok &= list(hold_splits.load_split("calib", raw_df).index) == new_calib
    finally:
        hold_splits.SPLITS_PATH = real_path
    print(f"question sets identical: {ok} (held {len(new_held)}, fresh {len(new_fresh)}, calib {len(new_calib)})")
    return ok

if __name__ == "__main__":
    cells = notebook_cells(sys.argv[1])
    models = tiny_models()
    results = {
        "generation": test_generation(cells, models),
        "pruning": test_masks_are_meaningful(models),
        "calibration": test_calibration(cells, models),
        "statistics": test_stats(cells, models),
        "make_press": test_make_press(cells, models),
        "calibration search": test_calibration_search(cells),
        "self prompts and stop ids": test_self_prompts_and_stop_ids(cells, models),
        "question sets": test_splits(cells),
    }
    print("\nALL PASSED" if all(results.values()) else f"\nFAILED: {[k for k, v in results.items() if not v]}")
