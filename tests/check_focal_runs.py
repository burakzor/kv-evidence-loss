from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from typing import Any
import pandas as pd
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from focal_presses import MATCHED, method_layers, pool_size
from focal_tasks import LB_TASKS, load_longbench, load_ruler, longbench_zip, read_ruler
from hold_press import n_kept_for_budget
from run_focalkv import matched_tokens, model_tag, prompt_length
from scoring import ROOT

FULL_CACHE = ["Full KV", "DeferKV", "DGE-W", "AdaKV"]  # hold every prompt token until y1 (AdaKV only masks)

def held_tokens(method: str, layers: list[int] | None, n: int, budget_tokens: int, n_layers: int) -> int:
    # tokens per KV head before y1, summed over the layers
    n_kept = n_kept_for_budget(n, min(1.0, budget_tokens / n))
    if method in FULL_CACHE:
        return n * n_layers
    if method == "FocalKV-band":
        return (n_layers - len(layers)) * n_kept + len(layers) * n
    if method in ("FocalKV", "FocalKV-universal", "FocalKV-k1"):
        return (n_layers - len(layers)) * n_kept + len(layers) * pool_size(n, n_kept)
    return n_kept * n_layers

def check_table(tok: PreTrainedTokenizerBase, config: PretrainedConfig, focal: dict[str, Any], table_name: str, prompts_df: pd.DataFrame, runs: list[Path]) -> pd.DataFrame:
    n_layers = config.num_hidden_layers
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    mb_per_token = 2 * config.num_key_value_heads * head_dim * 2 / 1024 ** 2  # keys and values, bf16
    lengths = prompts_df.apply(lambda q: prompt_length(tok, q), axis="columns")
    out = []
    for path in runs:
        run = pd.read_parquet(path)
        budget = int(re.search(r"_B(\d+)__", path.name).group(1))
        q = prompts_df.loc[run.index]
        n = lengths.loc[run.index]
        name = run["method"].iloc[0]
        method = MATCHED.get(name, name)
        diff = {"rows": len(run), "prompt_tokens": int((run["prompt_tokens"] != n).sum()),
                "answers": sum(json.loads(a) != b for a, b in zip(run["answers"], q["answers"])),
                "too_long": int((run["new_tokens"] > q["max_new_tokens"]).sum()), "layers": 0, "budget_tokens": 0, "kv_pre_y1": 0}
        for family, rows in run.groupby("family"):
            layers = method_layers(method, family, budget, focal)
            diff["layers"] += int((rows["layers"] != json.dumps(layers)).sum())
            expected = budget
            if name in MATCHED:
                focal_layers = method_layers("FocalKV", family, budget, focal)
                expected = matched_tokens(tok, prompts_df[prompts_df["family"] == family], focal_layers, budget, n_layers)
            diff["budget_tokens"] += int((rows["budget_tokens"] != expected).sum())
            if name != "PyramidKV":  # its layers have different budgets inside kvpress
                kv = n.loc[rows.index].apply(lambda x: held_tokens(method, layers, x, expected, n_layers) * mb_per_token)
                diff["kv_pre_y1"] += int(((rows["kv_pre_y1_mb"] - kv).abs() > 1e-3).sum())
        out.append({"table": table_name, "B": budget, "method": name, **diff})
    return pd.DataFrame(out)

if __name__ == "__main__":
    model_name = sys.argv[1]
    tag = model_tag(model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)
    focal = json.loads((ROOT / "results" / "focalkv" / f"focal_layers_{tag}.json").read_text())
    runs_dir = ROOT / "results" / "raw" / "focalkv" / tag

    checks = []
    zip_path = longbench_zip()
    for task in LB_TASKS:
        full = load_longbench(tok, task, zip_path)
        subset = load_longbench(tok, task, zip_path, 100)
        checks.append(check_table(tok, config, focal, task, full, sorted(runs_dir.glob(f"longbench_{task}_B512__*.parquet"))))
        for budget in (128, 1024):
            checks.append(check_table(tok, config, focal, task, subset, sorted(runs_dir.glob(f"longbench_{task}_B{budget}__*.parquet"))))
        print("checked", task)
    for length in (4096, 8192, 16384):
        prompts_df = load_ruler(tok, length, read_ruler(length))
        checks.append(check_table(tok, config, focal, f"ruler_{length}", prompts_df, sorted(runs_dir.glob(f"ruler_{length}_B*.parquet"))))
        print("checked RULER", length)

    table = pd.concat(checks)
    columns = ["prompt_tokens", "answers", "too_long", "layers", "budget_tokens", "kv_pre_y1"]
    bad_filt = table[columns].sum(axis="columns") > 0
    print(table[bad_filt].to_string() if bad_filt.any() else "no saved value differs")
    print("run files:", len(table), "| rows:", table["rows"].sum(), "| rows that differ:", table[columns].sum().to_dict())
