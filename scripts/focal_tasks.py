from __future__ import annotations
import json
import sys
import zipfile
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerBase
from prompts import get_prompt

# the official LongBench files, unchanged (THUDM/LongBench at commit 2e00731)
LONGBENCH_DIR = Path(__file__).parent / "longbench"
sys.path.insert(0, str(LONGBENCH_DIR))
from eval import dataset2metric

LB_PROMPTS = json.loads((LONGBENCH_DIR / "dataset2prompt.json").read_text())
LB_MAX_NEW_TOKENS = json.loads((LONGBENCH_DIR / "dataset2maxlen.json").read_text())
LB_NO_CHAT = ["trec", "triviaqa", "samsum", "lcc", "repobench-p"]  # no chat template (pred.py)
LB_FIRST_LINE = ["trec", "triviaqa", "samsum"]                     # only the first line is scored (eval.py)
LB_MAX_PROMPT = 30_000

# LongBench task -> calibration family
LB_FAMILY = {
    "narrativeqa": "QA_long", "qasper": "QA_long", "multifieldqa_en": "QA_long", "hotpotqa": "QA_long",
    "2wikimqa": "QA_long", "musique": "QA_long", "gov_report": "Summarization", "qmsum": "Summarization",
    "multi_news": "Summarization", "trec": "Mixed", "triviaqa": "QA_long", "samsum": "Summarization",
    "passage_count": "Retrieval", "passage_retrieval_en": "Retrieval", "lcc": "Code", "repobench-p": "Code",
}
LB_TASKS = list(LB_FAMILY)

RULER_LENGTHS = [4096, 8192, 16384]
RULER_PER_TASK = 50
SUBSET_SEED = 42

def longbench_zip() -> str:
    return hf_hub_download(repo_id="THUDM/LongBench", filename="data.zip", repo_type="dataset")

def read_longbench(zip_path: str, task: str) -> list[dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if Path(n).name == f"{task}.jsonl"][0]
        return [json.loads(line) for line in z.read(name).decode().splitlines()]

def longbench_prompt(tok: PreTrainedTokenizerBase, task: str, row: dict[str, Any]) -> str:
    text = LB_PROMPTS[task].format(**row)
    ids = tok(text)["input_ids"]
    if len(ids) > LB_MAX_PROMPT:
        half = LB_MAX_PROMPT // 2
        text = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
    if task in LB_NO_CHAT:
        return text
    return get_prompt(tok, text)

def load_longbench(tok: PreTrainedTokenizerBase, task: str, zip_path: str, n_per_task: int | None = None) -> pd.DataFrame:
    # n_per_task: a fixed random subset, used for B=128 and B=1024
    raw = read_longbench(zip_path, task)
    if n_per_task is not None:
        rng = np.random.default_rng(SUBSET_SEED)
        picked = sorted(rng.choice(len(raw), size=min(n_per_task, len(raw)), replace=False))
        raw = [raw[i] for i in picked]
    rows = []
    for r in raw:
        rows.append({"id": f"{task}_{r['_id']}", "task": task, "family": LB_FAMILY[task],
                     "prompt": longbench_prompt(tok, task, r), "add_special": task in LB_NO_CHAT,
                     "max_new_tokens": LB_MAX_NEW_TOKENS[task], "stop_at_newline": task == "samsum",
                     "answers": list(r["answers"]), "all_classes": r["all_classes"]})
    return pd.DataFrame(rows).set_index("id")

def longbench_score(task: str, prediction: str, answers: list[str], all_classes: list[str] | None) -> float:
    # the best score over the gold answers
    if task in LB_FIRST_LINE:
        prediction = prediction.lstrip("\n").split("\n")[0]
    score = 0.0
    for answer in answers:
        score = max(score, dataset2metric[task](prediction, answer, all_classes=all_classes))
    return score

def ruler_family(task: str) -> str:
    if task.startswith("niah") or task == "vt":
        return "Retrieval"
    if task.startswith("qa"):
        return "QA_long"
    return "Mixed"  # word extraction (cwe, fwe)

def read_ruler(length: int) -> pd.DataFrame:
    return load_dataset("simonjegou/ruler", name=str(length), split="test").to_pandas()

def load_ruler(tok: PreTrainedTokenizerBase, length: int, raw_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SUBSET_SEED)
    rows = []
    for task in sorted(raw_df["task"].unique()):
        task_filt = raw_df["task"] == task
        sub = raw_df[task_filt].reset_index(drop=True)
        for i in sorted(rng.choice(len(sub), size=RULER_PER_TASK, replace=False)):
            r = sub.iloc[i]
            text = f"{r['context']}\n{r['question']}".strip()
            rows.append({"id": f"ruler_{length}_{task}_{i}", "task": task, "family": ruler_family(task),
                         "prompt": get_prompt(tok, text) + r["answer_prefix"], "add_special": False,
                         "max_new_tokens": int(r["max_new_tokens"]), "stop_at_newline": False,
                         "answers": [str(a) for a in r["answer"]], "all_classes": None})
    return pd.DataFrame(rows).set_index("id")

def ruler_score(task: str, prediction: str, answers: list[str]) -> float:
    # share of answers found, for QA tasks 1 if any is found
    found = [answer.lower() in prediction.lower() for answer in answers]
    return float(any(found)) if task.startswith("qa") else sum(found) / len(found)

if __name__ == "__main__":
    # quick checks of the scores, no model or download needed
    print("LongBench tasks:", len(LB_TASKS), "| code matcher:", dataset2metric["lcc"]("x = 1", "x = 2", all_classes=None))
    print("QA F1:", longbench_score("hotpotqa", "The Kings", ["Kings", "Lakers"], None))
    print("RULER:", ruler_score("vt", "AAA and BBB", ["AAA", "CCC"]), ruler_score("qa_1", "AAA", ["AAA", "CCC"]))
