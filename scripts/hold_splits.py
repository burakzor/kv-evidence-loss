from __future__ import annotations
import argparse
from typing import Any
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from prompts import build_prompt
from scoring import ROOT, contains_score

DATA_DIR = ROOT / "data" / "hotpotqa"
CLEAN_PATH = DATA_DIR / "hotpot_bridge_ab_clean.parquet"  # the Stage 1 questions, only for reporting the overlap
SPLITS_PATH = DATA_DIR / "hold_splits.csv"

SPLIT_SEED = 42
TOPUP_SEED = 1234
N_HELDOUT_BLOCK = 800
N_HELD = 300
N_PLACE = 200
N_FRESH = 400
N_SET_ASIDE = 169       # first ids of the pool, set aside before shuffling
N_EVAL_EXCLUDED = 100   # the top-up skips the first 100 of them (the notebooks' "eval" questions) ...
N_CALIB_EXCLUDED = 500  # ... and the start of the calibration pool

def load_raw() -> pd.DataFrame:
    return pd.DataFrame(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")).set_index("id")

def bridge_questions(raw_df: pd.DataFrame) -> pd.DataFrame:
    bridge_filt = raw_df["type"] == "bridge"
    yes_no_filt = raw_df["answer"].str.strip().str.lower().isin({"yes", "no"})
    return raw_df[bridge_filt & ~yes_no_filt]

def split_ids(pool_ids: list[str], aside_ids: list[str], seed: int = SPLIT_SEED, n_block: int = N_HELDOUT_BLOCK) -> tuple[list[str], list[str]]:
    aside_set = set(aside_ids)
    remaining = [qid for qid in pool_ids if qid not in aside_set]
    perm = np.random.default_rng(seed).permutation(len(remaining))
    shuffled = [remaining[i] for i in perm]
    return shuffled[:n_block], shuffled[n_block:]

def find_ab(row: pd.Series) -> tuple[str, str] | None:
    # B is the supporting paragraph that contains the answer, None if ambiguous
    titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
    if len(titles) != 2:
        return None
    ctx = row["context"]
    paras = {t: "".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
    has = [t for t in titles if t in paras and contains_score(paras[t], row["answer"])]
    if len(has) != 1:
        return None
    b = has[0]
    a = [t for t in titles if t != b][0]
    return a, b

def ab_token_spans(tok: PreTrainedTokenizerBase, qid: str, row: pd.Series) -> list[dict[str, Any]] | None:
    # tok_end is inclusive
    ab = find_ab(row)
    if ab is None:
        return None
    prompt = build_prompt(tok, row["context"], row["question"])
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    n_tok = len(enc["input_ids"])
    ctx = row["context"]
    paras = {t: "".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
    rows = []
    for tag, title in zip(("A", "B"), ab):
        text = paras[title]
        c0 = prompt.find(text)
        if c0 < 0 or len(text) == 0:
            return None
        c1 = c0 + len(text)
        idx = [i for i, (s, e) in enumerate(offsets) if s < c1 and e > c0]
        if not idx:
            return None
        rows.append({"id": qid, "sentence_tag": tag, "tok_start": idx[0], "tok_end": idx[-1], "n_tokens": n_tok})
    return rows

def build_splits(raw_df: pd.DataFrame, tok: PreTrainedTokenizerBase) -> tuple[pd.DataFrame, pd.DataFrame]:
    pool_ids = sorted(bridge_questions(raw_df).index.unique())
    aside_ids = pool_ids[:N_SET_ASIDE]
    block_ids, calib_ids = split_ids(pool_ids, aside_ids)

    span_rows, clean_block = [], []
    for qid in block_ids:
        r = ab_token_spans(tok, qid, raw_df.loc[qid])
        if r is not None:
            span_rows += r
            clean_block.append(qid)
    held = clean_block[:N_HELD]
    fresh = clean_block[N_HELD : N_HELD + N_FRESH]

    n_topup = 0
    if len(fresh) < N_FRESH:
        used = set(block_ids) | set(aside_ids[:N_EVAL_EXCLUDED]) | set(calib_ids[:N_CALIB_EXCLUDED])
        cand = sorted(set(bridge_questions(raw_df).index) - used)
        np.random.default_rng(TOPUP_SEED).shuffle(cand)
        for qid in cand:
            if len(fresh) >= N_FRESH:
                break
            r = ab_token_spans(tok, qid, raw_df.loc[qid])
            if r is not None:
                span_rows += r
                fresh.append(qid)
                n_topup += 1

    rows = [{"id": q, "split": "held", "place": i < N_PLACE, "rank": i} for i, q in enumerate(held)]
    rows += [{"id": q, "split": "fresh", "place": False, "rank": i} for i, q in enumerate(fresh)]
    # the rest of the calibration pool is not saved: the top-up of fresh may take questions from it
    rows += [{"id": q, "split": "calib", "place": False, "rank": i} for i, q in enumerate(calib_ids[:N_CALIB_EXCLUDED])]
    splits_df = pd.DataFrame(rows)
    spans_df = pd.DataFrame(span_rows).set_index("id")
    used_filt = spans_df.index.isin(held + fresh)
    spans_df = spans_df[used_filt]
    print(f"held-out block: {len(block_ids)} | with a clean A/B split: {len(clean_block)} | fresh topped up with {n_topup}")
    return splits_df, spans_df

def load_split(name: str, raw_df: pd.DataFrame) -> pd.DataFrame:
    splits_df = pd.read_csv(SPLITS_PATH)
    if name == "place":
        split_filt = (splits_df["split"] == "held") & splits_df["place"]
    else:
        split_filt = splits_df["split"] == name
    ids_df = splits_df[split_filt]
    ids = ids_df.sort_values("rank")["id"].tolist()
    cols = ["question", "context"] if name == "calib" else ["question", "answer", "context"]
    return raw_df.loc[ids, cols]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="tokenizer used for the A/B paragraph spans")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    raw_df = load_raw()
    splits_df, spans_df = build_splits(raw_df, tok)

    # no overlaps between the sets
    held_filt = splits_df["split"] == "held"
    fresh_filt = splits_df["split"] == "fresh"
    calib_filt = splits_df["split"] == "calib"
    held_ids = set(splits_df.loc[held_filt, "id"])
    fresh_ids = set(splits_df.loc[fresh_filt, "id"])
    calib_ids = set(splits_df.loc[calib_filt, "id"])
    assert held_ids.isdisjoint(fresh_ids) and held_ids.isdisjoint(calib_ids) and fresh_ids.isdisjoint(calib_ids)
    stage1_ids = set(pd.read_parquet(CLEAN_PATH).index)
    print("Stage 1 questions in held:", len(stage1_ids & held_ids), "| in fresh:", len(stage1_ids & fresh_ids), "| in calib:", len(stage1_ids & calib_ids))

    splits_df.to_csv(SPLITS_PATH, index=False)
    print(splits_df.groupby("split").size().to_string())
    print("place:", int(splits_df["place"].sum()), "| A/B span rows:", len(spans_df))
