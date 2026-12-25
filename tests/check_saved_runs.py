from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from hold_press import HoldPress
from hold_splits import load_raw
from hold_stats import score_hold
from prompts import build_prompt

MODEL = "Qwen/Qwen3-8B"
BAND = [19, 20, 22]
# saved file -> press of the run (None = full cache)
RUNS = {
    "fresh__full_kv": None,
    "fresh__band_19_20_22": HoldPress(defer_layers=BAND),
    "fresh__band_19_20_22_partial_m_0.20": HoldPress(defer_layers=BAND, pool=0.20),
    "fresh__band_19_20_22_partial_m_0.30": HoldPress(defer_layers=BAND, pool=0.30),
    "fresh__band_19_20_22_partial_m_0.50": HoldPress(defer_layers=BAND, pool=0.50),
}

def cache_lengths(press: HoldPress | None, n: int, n_layers: int) -> tuple[list[int], list[int]]:
    # after prefill and after the first decoding step
    if press is None:
        return [n] * n_layers, [n + 1] * n_layers
    press.start_question(n)
    band_len = press.n_pool if press.pool is not None and press.n_pool < n else n
    pre = [band_len if layer in press.defer_set else press.n_kept for layer in range(n_layers)]
    return pre, [press.n_kept + 1] * n_layers

if __name__ == "__main__":
    runs_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(MODEL)
    config = AutoConfig.from_pretrained(MODEL)
    n_layers = config.num_hidden_layers
    # keys and values, bf16 (2 bytes), per token and layer
    mb_per_token_layer = 2 * config.num_key_value_heads * config.head_dim * 2 / 1024 ** 2
    raw_df = load_raw()

    n_tokens = {}
    for name, press in RUNS.items():
        run_df = pd.read_parquet(runs_dir / f"{name}.parquet")
        wrong = {"prompt_tokens": 0, "kv_pre_y1_mb": 0, "kv_post_y1_mb": 0, "prompt_kept_fraction": 0, "scores": 0}
        for qid, r in run_df.iterrows():
            q = raw_df.loc[qid]
            if qid not in n_tokens:
                n_tokens[qid] = len(tok(build_prompt(tok, q["context"], q["question"]), add_special_tokens=False)["input_ids"])
            n = n_tokens[qid]
            pre, post = cache_lengths(press, n, n_layers)
            # the first decoding step is skipped only when y1 itself is a stop token (no answer token, not truncated)
            if r["new_tokens"] == 0 and not r["truncated"]:
                post = pre
            kept_fraction = 1.0 if press is None else press.n_kept / n
            score = score_hold(r["answer"], r["gold"])
            wrong["prompt_tokens"] += n != r["prompt_tokens"]
            wrong["kv_pre_y1_mb"] += not np.isclose(sum(pre) * mb_per_token_layer, r["kv_pre_y1_mb"], rtol=0, atol=1e-9)
            wrong["kv_post_y1_mb"] += not np.isclose(sum(post) * mb_per_token_layer, r["kv_post_y1_mb"], rtol=0, atol=1e-9)
            wrong["prompt_kept_fraction"] += not np.isclose(kept_fraction, r["prompt_kept_fraction"], rtol=0, atol=1e-12)
            wrong["scores"] += (score["em"] != r["em"] or not np.isclose(score["f1"], r["f1"])
                                or score["contains"] != r["contains"] or score["contains_alias"] != r["contains_alias"])
        print(f"{name}: {len(run_df)} questions | questions with a different value: {wrong}")
