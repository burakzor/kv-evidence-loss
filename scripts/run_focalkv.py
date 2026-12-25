from __future__ import annotations
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any
import pandas as pd
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from focal_presses import ABLATIONS, MAIN_METHODS, MATCHED, make_focal_press, method_layers, pool_size
from focal_tasks import LB_TASKS, RULER_LENGTHS, load_longbench, load_ruler, longbench_zip, read_ruler
from hold_generation import generate_hold, get_stop_ids, load_model
from hold_press import n_kept_for_budget
from run_hold import safe_name
from scoring import ROOT

CHUNK = 20  # save every 20 prompts

def model_tag(model_name: str) -> str:
    for tag in ["qwen3", "llama", "mistral"]:
        if tag in model_name.lower():
            return tag
    raise ValueError(model_name)

def prompt_length(tok: PreTrainedTokenizerBase, q: pd.Series) -> int:
    return len(tok(q["prompt"], add_special_tokens=bool(q["add_special"]))["input_ids"])

def matched_tokens(tok: PreTrainedTokenizerBase, prompts_df: pd.DataFrame, layers: list[int], budget_tokens: int, n_layers: int) -> int:
    # budget that gives s_last the mean pre-y1 KV memory of FocalKV on these prompts
    ratios = []
    for _, q in prompts_df.iterrows():
        n = prompt_length(tok, q)
        n_kept = n_kept_for_budget(n, min(1.0, budget_tokens / n))
        held = (n_layers - len(layers)) * n_kept + len(layers) * pool_size(n, n_kept)
        ratios.append(Fraction(held, n_layers * n_kept))
    return math.ceil(budget_tokens * sum(ratios) / len(ratios))

def answer_prompt(model: PreTrainedModel, tok: PreTrainedTokenizerBase, q: pd.Series, method: str, layers: list[int] | None, budget_tokens: int, stop_ids: set[int], base_vram_mb: float) -> dict[str, Any]:
    n = prompt_length(tok, q)
    budget = min(1.0, budget_tokens / n)
    press = make_focal_press(method, layers, budget, model.config.num_hidden_layers)
    not_first = ()
    if q["stop_at_newline"]:
        # SAMSum in LongBench's pred.py: the answer ends at a newline, and cannot start with a stop token
        stop_ids = {tok.eos_token_id, tok.encode("\n", add_special_tokens=False)[-1]}
        not_first = stop_ids
    res = generate_hold(model, tok, q["prompt"], press, stop_ids, max_new_tokens=int(q["max_new_tokens"]),
                        record_masks=False, base_vram_mb=base_vram_mb, add_special_tokens=bool(q["add_special"]),
                        not_first=not_first)
    prediction = tok.decode(res.pop("generated_ids"), skip_special_tokens=True)
    for key in ["kept_mask", "prompt_kept_fraction", "answer"]:  # no masks here; the raw prediction is scored
        res.pop(key)
    return {"task": q["task"], "family": q["family"], "layers": json.dumps(layers), "budget_tokens": budget_tokens,
            "prediction": prediction, "answers": json.dumps(q["answers"]), "all_classes": json.dumps(q["all_classes"]), **res}

def run_method(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompts_df: pd.DataFrame, name: str, method: str, layers: list[int] | None, budget_tokens: int, path: Path, stop_ids: set[int], base_vram_mb: float) -> pd.DataFrame:
    # only the prompts that are not in the file yet are answered
    done = pd.read_parquet(path) if path.exists() else None
    todo = prompts_df if done is None else prompts_df[~prompts_df.index.isin(done.index)]
    rows = []
    for i, (qid, q) in enumerate(tqdm(todo.iterrows(), total=len(todo), desc=path.stem)):
        row = answer_prompt(model, tok, q, method, layers, budget_tokens, stop_ids, base_vram_mb)
        rows.append({"id": qid, "method": name, **row})
        if len(rows) >= CHUNK or i == len(todo) - 1:
            new = pd.DataFrame(rows).set_index("id")
            done = new if done is None else pd.concat([done, new])
            done.to_parquet(path)
            rows = []
            torch.cuda.empty_cache()
    return done

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--bench", required=True, choices=["longbench", "ruler"])
    parser.add_argument("--budget", type=int, default=512, help="tokens per layer and KV head")
    parser.add_argument("--methods", nargs="+", default=MAIN_METHODS, choices=MAIN_METHODS + ABLATIONS)
    parser.add_argument("--matched", action="store_true", help="also run s_last and SnapKV with FocalKV's memory")
    parser.add_argument("--tasks", nargs="+", default=LB_TASKS, choices=LB_TASKS, help="LongBench tasks")
    parser.add_argument("--per-task", type=int, default=None, help="LongBench: fixed random subset per task")
    parser.add_argument("--limit", type=int, default=None, help="only the first N prompts of each file (test run)")
    args = parser.parse_args()

    tag = model_tag(args.model)
    focal = json.loads((ROOT / "results" / "focalkv" / f"focal_layers_{tag}.json").read_text())
    model, tok, base_vram_mb = load_model(args.model)
    stop_ids = get_stop_ids(model, tok)
    n_layers = model.config.num_hidden_layers

    # one prompt table per LongBench task or RULER length
    if args.bench == "longbench":
        zip_path = longbench_zip()
        tables = {f"longbench_{task}": load_longbench(tok, task, zip_path, args.per_task) for task in args.tasks}
    else:
        tables = {f"ruler_{length}": load_ruler(tok, length, read_ruler(length)) for length in RULER_LENGTHS}

    out_dir = ROOT / "results" / "raw" / ("focalkv" if args.limit is None else f"focalkv_limit{args.limit}") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = args.methods + (list(MATCHED) if args.matched else [])
    n_rows = 0
    for table_name, table in tables.items():
        if args.limit is not None:
            table = table.iloc[: args.limit]
        for name in methods:
            path = out_dir / f"{table_name}_B{args.budget}__{safe_name(name)}.parquet"
            done = []
            # RULER mixes families, and each family has its own focal layers
            for family, prompts_df in table.groupby("family", sort=False):
                focal_layers = method_layers("FocalKV", family, args.budget, focal)
                method, budget_tokens = name, args.budget
                if name in MATCHED:
                    method = MATCHED[name]
                    budget_tokens = matched_tokens(tok, prompts_df, focal_layers, args.budget, n_layers)
                if not focal_layers and (name == "FocalKV" or name in MATCHED):
                    print(f"{table_name} {name}: no focal layers for {family}, equal to {MATCHED.get(name, 's_last')}")
                    continue
                layers = method_layers(method, family, args.budget, focal)
                rows = run_method(model, tok, prompts_df, name, method, layers, budget_tokens, path, stop_ids, base_vram_mb)
                done.append(rows[rows["family"] == family])
            if done:
                result = pd.concat(done)
                n_rows += len(result)
                print(f"{table_name} | {name} | n={len(result)} | KV before y1 {result['kv_pre_y1_mb'].mean():.1f} MB | "
                      f"{result['new_tokens'].mean():.1f} new tokens")
    print("rows:", n_rows, "| saved to", out_dir)
