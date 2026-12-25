from __future__ import annotations
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from fuzzywuzzy import fuzz
from focal_tasks import longbench_score, ruler_score
from scoring import ROOT

RUNS = ROOT / "results" / "raw" / "focalkv"
OUT = ROOT / "results" / "focalkv"
N_BOOT = 10_000
KEYS = ["model", "bench", "length", "B"]

BASELINES = ["Full KV", "s_last", "SnapKV", "PyramidKV", "TOVA", "StreamingLLM", "ExpectedAttention", "AdaKV", "DeferKV", "DGE-W", "s_last-matched", "SnapKV-matched"]
VARIANTS = ["FocalKV-universal", "FocalKV-band", "FocalKV-k1", "FocalKV-nodefer"]
PAIRS = [("FocalKV", b) for b in BASELINES + VARIANTS]
PAIRS += [("FocalKV-nodefer", "s_last"), ("DeferKV", "s_last"), ("DeferKV", "s_last-matched"), ("DeferKV", "SnapKV"),
          ("DeferKV", "PyramidKV"), ("DeferKV", "DGE-W"), ("DGE-W", "s_last"), ("s_last", "SnapKV"),
          ("s_last-matched", "s_last"), ("SnapKV-matched", "SnapKV"), ("Full KV", "DeferKV"), ("Full KV", "s_last")]

def score_file(path: Path) -> pd.DataFrame:
    # longbench_{task}_B{budget}__{method} or ruler_{length}_B{budget}__{method}
    table, budget = re.match(r"(.+)_B(\d+)__", path.name).groups()
    bench = table.split("_")[0]
    run = pd.read_parquet(path)
    scores = []
    for _, r in run.iterrows():
        answers = json.loads(r["answers"])
        if bench == "longbench":
            scores.append(longbench_score(r["task"], r["prediction"], answers, json.loads(r["all_classes"])))
        else:
            scores.append(ruler_score(r["task"], r["prediction"], answers))
    out = run[["method", "task", "budget_tokens", "kv_pre_y1_mb", "peak_mem_mb", "total_s"]].copy()
    out.insert(0, "score", scores)
    out.insert(0, "B", int(budget))
    out.insert(0, "length", int(table.split("_")[1]) if bench == "ruler" else 0)
    out.insert(0, "bench", bench)
    out.insert(0, "model", path.parent.name)
    return out.reset_index()

def task_diffs(df: pd.DataFrame, a: str, b: str) -> dict[str, np.ndarray]:
    # only the prompts both methods answered
    pair_filt = df["method"].isin([a, b])
    wide = df[pair_filt].pivot(index=["task", "id"], columns="method", values="score").dropna()
    return {task: (g[a] - g[b]).to_numpy() for task, g in wide.groupby(level="task")}

def boot_means(x: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(axis=1)

def summary(point: float, boot: np.ndarray) -> dict[str, Any]:
    # in points
    lo, hi = 100 * np.percentile(boot, [2.5, 97.5])
    if lo > 0:
        sig = "+"
    elif hi < 0:
        sig = "-"
    else:
        sig = "0"
    return {"diff": 100 * point, "lo": lo, "hi": hi, "sig": sig}

def paired_tables(per_q: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # averaged over tasks, and per task
    macro, per_task = [], []
    for keys, df in per_q.groupby(KEYS):
        setting = dict(zip(KEYS, keys))
        methods = set(df["method"])
        for a, b in PAIRS:
            if a not in methods or b not in methods:
                continue
            diffs = task_diffs(df, a, b)
            boots = {task: boot_means(x, seed) for seed, (task, x) in enumerate(diffs.items())}
            row = {**setting, "A": a, "B_method": b}
            macro.append({**row, "ntasks": len(diffs), "nq": sum(len(x) for x in diffs.values()),
                          **summary(np.mean([x.mean() for x in diffs.values()]), np.mean(list(boots.values()), axis=0))})
            for task, x in diffs.items():
                per_task.append({**row, "task": task, "n": len(x), **summary(x.mean(), boots[task])})
    return pd.DataFrame(macro), pd.DataFrame(per_task)

def scores_by_task(per_q: pd.DataFrame) -> pd.DataFrame:
    table = per_q.groupby(KEYS + ["method", "task"]).agg(
        n=("score", "size"), score=("score", "mean"), budget_tokens=("budget_tokens", "first"),
        kv_pre_y1_mb=("kv_pre_y1_mb", "mean"), peak_mem_mb=("peak_mem_mb", "mean"), total_s=("total_s", "sum")).reset_index()
    table["score"] = (100 * table["score"]).round(2)  # two decimals, as LongBench's eval.py reports it
    return table

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-scores", action="store_true", help="use the saved per-question scores")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.from_scores:
        per_q = pd.read_parquet(OUT / "per_question.parquet")
    else:
        # LongBench's code metric changes with python-Levenshtein; every reported score uses difflib
        assert fuzz.SequenceMatcher.__module__ == "difflib", "uninstall python-Levenshtein"
        files = sorted(RUNS.glob("*/*.parquet"))
        with Pool() as pool:
            per_q = pd.concat(pool.map(score_file, files, chunksize=1), ignore_index=True)
        per_q.to_parquet(OUT / "per_question.parquet", index=False)
        print("run files:", len(files))

    tasks = scores_by_task(per_q)
    macro, per_task = paired_tables(per_q)
    tasks.to_csv(OUT / "scores_by_task.csv", index=False)
    macro.to_csv(OUT / "paired_macro.csv", index=False)
    per_task.to_csv(OUT / "paired_per_task.csv", index=False)

    main_filt = (macro["bench"] == "longbench") & (macro["B"] == 512) & (macro["A"] == "FocalKV")
    print(macro[main_filt][["model", "B_method", "ntasks", "nq", "diff", "lo", "hi", "sig"]].round(2).to_string(index=False))
    print("scored prompts:", len(per_q), "| task rows:", len(tasks), "| paired comparisons:", len(macro))
