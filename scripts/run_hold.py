from __future__ import annotations
import argparse
import re
import pandas as pd
import torch
from tqdm import tqdm
from hold_generation import generate_hold, get_stop_ids, load_model
from hold_press import HoldPress, band_name, parse_layers
from hold_splits import ab_token_spans, load_raw, load_split
from hold_stats import ab_retention, score_hold
from prompts import build_prompt
from scoring import ROOT

MAX_NEW_TOKENS = 64
CHUNK = 20  # save every 20 questions

# settings shared by every method (the values of all reported runs)
PRESS_SETTINGS = {"prefill_window": 31, "protect": 64, "kernel_size": 5, "y1_weight": 0.50, "decay_gamma": 0.90}

def method_name(method: str, layers: list[int], budget: float, pool: float | None, y1_layers: list[int] | None) -> str:
    # the same names as in the experiment notebooks
    if method == "full":
        name = "Full KV"
    elif method == "s_last":
        name = "All-Layer s_last"
    elif method == "snapkv":
        name = "SnapKV (W=64)"
    elif method == "deferkv":
        name = "DeferKV (decay)"
    elif method == "nodefer":
        name = "nodefer " + band_name(layers)
    else:
        name = band_name(layers)
        if pool is not None:
            name += f" partial m={pool:.2f}"
        if y1_layers is not None:
            name += " y1 in " + band_name(y1_layers)
    if method != "full" and abs(budget - 0.10) > 1e-9:
        name += f" @rho={budget:.2f}"
    return name

def make_press(method: str, layers: list[int], budget: float, pool: float | None, y1_layers: list[int] | None, n_layers: int) -> HoldPress | None:
    if method == "full":
        return None
    if method == "s_last":
        return HoldPress(budget=budget, **PRESS_SETTINGS)
    if method == "snapkv":
        return HoldPress(budget=budget, non_band_mode="snapkv", snapkv_window=64, protect=64, kernel_size=5)
    if method == "deferkv":
        return HoldPress(budget=budget, defer_layers=range(n_layers), weighting_mode="deferkv_decay", **PRESS_SETTINGS)
    if method == "nodefer":
        return HoldPress(budget=budget, window_layers=layers, **PRESS_SETTINGS)
    return HoldPress(budget=budget, defer_layers=layers, pool=pool, y1_layers=y1_layers, **PRESS_SETTINGS)

def safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s).strip("_").lower()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["full", "s_last", "snapkv", "deferkv", "band", "nodefer"])
    parser.add_argument("--layers", default="", help="band layers, e.g. 18-23 or 19,20,22")
    parser.add_argument("--y1-layers", default=None, help="deferred layers that also use the y1 query (default: all)")
    parser.add_argument("--pool", type=float, default=None, help="partial deferral: share of the prompt held until y1")
    parser.add_argument("--budget", type=float, default=0.10)
    parser.add_argument("--split", default="fresh", choices=["held", "place", "fresh"])
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (test run)")
    args = parser.parse_args()

    layers = parse_layers(args.layers)
    y1_layers = parse_layers(args.y1_layers) if args.y1_layers is not None else None
    if args.method in ("band", "nodefer"):
        assert layers, "--layers is required for band and nodefer"
    name = method_name(args.method, layers, args.budget, args.pool, y1_layers)

    model, tok, base_vram_mb = load_model(args.model)
    stop_ids = get_stop_ids(model, tok)
    press = make_press(args.method, layers, args.budget, args.pool, y1_layers, model.config.num_hidden_layers)

    raw_df = load_raw()
    questions = load_split(args.split, raw_df)
    if args.limit is not None:
        questions = questions.iloc[: args.limit]
    model_tag = re.sub(r"[^a-zA-Z0-9]+", "_", args.model).strip("_").lower()
    out_dir = ROOT / "results" / ("hold" if args.limit is None else f"hold_limit{args.limit}") / model_tag / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{safe_name(name)}.parquet"

    done = pd.read_parquet(path) if path.exists() else None
    if done is None:
        todo = questions
    else:
        done_filt = questions.index.isin(done.index)
        todo = questions[~done_filt]
    rows = []
    for i, (qid, q) in enumerate(tqdm(todo.iterrows(), total=len(todo), desc=name)):
        prompt = build_prompt(tok, q["context"], q["question"])
        res = generate_hold(model, tok, prompt, press, stop_ids, max_new_tokens=MAX_NEW_TOKENS, base_vram_mb=base_vram_mb)
        kept = res.pop("kept_mask")
        res.pop("generated_ids")
        # every held and fresh question has one A and one B paragraph span (hold_splits.py)
        spans_df = pd.DataFrame(ab_token_spans(tok, qid, raw_df.loc[qid]))
        a_kept, b_kept = ab_retention(kept, spans_df)
        # no answer aliases: the notebooks ran without the repository, so answer_aliases.csv was not read
        score = score_hold(res["answer"], q["answer"])
        rows.append({"id": qid, "method": name, "gold": str(q["answer"]), "answer": res["answer"], **score,
                     "a_kept": a_kept, "b_kept": b_kept, **{k: v for k, v in res.items() if k != "answer"}})
        if len(rows) >= CHUNK or i == len(todo) - 1:
            new = pd.DataFrame(rows).set_index("id")
            done = new if done is None else pd.concat([done, new])
            done.to_parquet(path)
            rows = []
            torch.cuda.empty_cache()

    result = done.loc[questions.index.intersection(done.index)]
    print(f"{name} | {args.split} | n={len(result)} | acc {result['contains_alias'].mean():.4f} | "
          f"EM {result['em'].mean():.4f} | F1 {result['f1'].mean():.4f} | KV before y1 {result['kv_pre_y1_mb'].mean():.1f} MB")
    print("saved:", path)
