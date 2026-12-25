from __future__ import annotations
import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from focal_tasks import LB_PROMPTS
from hold_calibration import BEAM, K_MAX, LAYER_POOL, MAX_TOKENS, MIN_GAP, QGEN, TAU, answer_logprob, capture, self_prompts
from hold_generation import generate_hold, get_stop_ids, load_model
from hold_press import band_name
from hold_splits import load_raw, load_split
from prompts import get_prompt
from run_focalkv import model_tag
from scoring import ROOT

N_HALF = 96          # prompts in the search half and in the validation half
MIN_INFORMATIVE = 8  # prompts that must gain at least MIN_GAP nats
N_QA, N_OTHER, N_MIXED_EACH = 480, 288, 48
QA_LONG_TOKENS, CODE_TOKENS, RETRIEVAL_TOKENS, SUMMARY_TOKENS = 10_900, 2_200, 8_000, 7_700
# family -> kinds of prompts it needs
FAMILY_KINDS = {
    "QA_short": ["QA_short"], "Retrieval": ["Retrieval"], "QA_long_B512": ["QA_long"], "QA_long_B128": ["QA_long"], "QA_long_B1024": ["QA_long"],
    "Code_B512": ["Code"], "Summarization_B512": ["Summarization"], "Mixed_B512": ["QA_long", "Code", "Retrieval"],
}
FAMILIES = list(FAMILY_KINDS)
CURVE_COLUMNS = ["k", "layers", "gap_closed", "ci95_low", "ci95_high"]
LCC_PROMPT = "Please complete the code given below.\n{context}Next line of code:\n"

def n_tokens(tok: PreTrainedTokenizerBase, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])

def with_answer(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int], prompt_id: str, prompt: str) -> dict[str, Any] | None:
    # None if the answer is one token
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    res = generate_hold(model, tok, prompt, None, stop_ids, max_new_tokens=MAX_TOKENS, record_masks=False)
    yhat = res["generated_ids"]
    if len(yhat) < 2:
        return None
    return {"id": prompt_id, "ids": ids, "yhat": yhat}

def passages_text(paragraphs: list[tuple[str, str]]) -> str:
    return "".join(f"Passage {i + 1}:\n{title}\n{text}\n" for i, (title, text) in enumerate(paragraphs))

def qa_long_prompts(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int], train: Dataset) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261212)
    order = rng.permutation(len(train))
    base_ids, filler_ids = order[: 4 * N_QA], iter(order[4 * N_QA :])
    out = []
    for i in tqdm(base_ids, desc="QA_long prompts"):
        if len(out) == N_QA:
            break
        row = train[int(i)]
        paragraphs = [(t, "".join(s)) for t, s in zip(row["context"]["title"], row["context"]["sentences"])]
        source = paragraphs[int(rng.integers(len(paragraphs)))][1]
        question = generate_hold(model, tok, get_prompt(tok, QGEN.format(p=source)), None, stop_ids, max_new_tokens=40,
                                 record_masks=False)["answer"].strip().split("\n")[0]
        if len(question.split()) < 3 or len(question.split()) > 40:
            continue
        # add whole contexts of other questions while the passages stay within the target length
        for j in filler_ids:
            other = train[int(j)]["context"]
            longer = paragraphs + [(t, "".join(s)) for t, s in zip(other["title"], other["sentences"])]
            if n_tokens(tok, passages_text(longer)) > QA_LONG_TOKENS:
                break
            paragraphs = longer
        paragraphs = [paragraphs[k] for k in rng.permutation(len(paragraphs))]
        text = LB_PROMPTS["hotpotqa"].format(context=passages_text(paragraphs), input=question)
        out.append(with_answer(model, tok, stop_ids, f"qal_{row['id']}", get_prompt(tok, text)))
        out = [p for p in out if p is not None]
    return out

def code_prompts(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20261215)
    per_language = N_OTHER // 3
    out = []
    for language in ["python", "java", "csharp"]:
        files = load_dataset(f"microsoft/LCC_{language}", split="train", streaming=True)
        n_language = 0
        for j, r in enumerate(files):
            if n_language == per_language or j > 50 * per_language:
                break
            lines = r["context"].split("\n")
            if len(lines) < 40:
                continue
            cut = int(rng.integers(int(0.5 * len(lines)), int(0.9 * len(lines))))
            ids = tok("\n".join(lines[:cut]) + "\n", add_special_tokens=False)["input_ids"]
            if len(ids) < CODE_TOKENS:
                continue
            p = with_answer(model, tok, stop_ids, f"code_{language}_{j}", LCC_PROMPT.format(context=tok.decode(ids[-CODE_TOKENS:])))
            if p is not None:
                out.append(p)
                n_language += 1
    return out

def summarization_prompts(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int]) -> list[dict[str, Any]]:
    out = []
    for i, r in enumerate(load_dataset("ccdv/govreport-summarization", split="train", streaming=True)):
        if len(out) == N_OTHER or i > 8 * N_OTHER:
            break
        ids = tok(r["report"], add_special_tokens=False)["input_ids"]
        if len(ids) < SUMMARY_TOKENS // 2:
            continue
        report = r["report"]
        if len(ids) > SUMMARY_TOKENS:
            half = SUMMARY_TOKENS // 2
            report = tok.decode(ids[:half]) + tok.decode(ids[-half:])
        p = with_answer(model, tok, stop_ids, f"summ_{i}", get_prompt(tok, LB_PROMPTS["gov_report"].format(context=report)))
        if p is not None:
            out.append(p)
    return out

def retrieval_texts(tok: PreTrainedTokenizerBase) -> list[tuple[str, str]]:
    # routing records with confusable keys
    rng = np.random.default_rng(20261214)
    cities = ["Oslo", "Lisbon", "Kyoto", "Zurich", "Porto", "Ghent", "Basel", "Turin", "Malmo", "Kobe", "Graz", "Brno",
              "Cork", "Split", "Riga", "Tallinn", "Aarhus", "Bergen", "Cadiz", "Dijon", "Essen", "Faro"]
    sectors = ["N1", "N4", "S2", "S6", "E3", "E9", "W2", "W7"]
    all_tags = [f"DEPOT-{letter}{number}" for letter in "KRXMTV" for number in range(10, 100)]
    out = []
    for i in range(N_OTHER):
        records = []
        for t in rng.permutation(len(all_tags)):
            hub = f"{cities[int(rng.integers(len(cities)))]}-{sectors[int(rng.integers(len(sectors)))]}"
            records.append((all_tags[t], f"Routing record: facility tag {all_tags[t]} is assigned to hub {hub}."))
            if len(records) % 25 == 0 and n_tokens(tok, "\n".join(r for _, r in records)) >= RETRIEVAL_TOKENS - 300:
                break
        body = "\n".join(r for _, r in records)
        # every second prompt asks for two keys
        n_keys = 2 if i % 2 == 1 else 1
        keys = [records[int(j)][0] for j in rng.choice(len(records), size=n_keys, replace=False)]
        if n_keys == 2:
            question = (f"Based on the routing records above, which hubs are assigned to facility tags {keys[0]} and {keys[1]}? "
                        "Answer with the two hub codes only.")
            prefix = f"The hubs assigned to {keys[0]} and {keys[1]} are "
        else:
            question = (f"Based on the routing records above, which hub is assigned to facility tag {keys[0]}? "
                        "Answer with the hub code only.")
            prefix = f"The hub assigned to {keys[0]} is "
        out.append((f"ret2_{i}", get_prompt(tok, f"{body}\n\n{question}") + prefix))
    return out

def retrieval_prompts(model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int]) -> list[dict[str, Any]]:
    out = [with_answer(model, tok, stop_ids, prompt_id, prompt) for prompt_id, prompt in tqdm(retrieval_texts(tok))]
    return [p for p in out if p is not None]

def with_budget(prompts: list[dict[str, Any]], budget_tokens: int) -> list[dict[str, Any]]:
    # the budget as a share of each prompt, at most one half
    return [{**p, "budget": min(0.50, budget_tokens / p["ids"].shape[1])} for p in prompts]

def round_robin(prompts: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    # taken in turn from the three languages
    groups = {}
    for p in prompts:
        groups.setdefault(p["id"].split("_")[1], []).append(p)
    turns = [p for turn in zip(*groups.values()) for p in turn]
    return turns[:n]

def build_prompts(kind: str, model: PreTrainedModel, tok: PreTrainedTokenizerBase, stop_ids: set[int]) -> list[dict[str, Any]]:
    if kind == "QA_short":
        return self_prompts(model, tok, stop_ids, load_split("calib", load_raw()).iloc[:N_QA])
    if kind == "QA_long":
        train = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
        return qa_long_prompts(model, tok, stop_ids, train)
    if kind == "Code":
        return code_prompts(model, tok, stop_ids)
    if kind == "Retrieval":
        return retrieval_prompts(model, tok, stop_ids)
    return summarization_prompts(model, tok, stop_ids)

def family_prompts(name: str, built: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    if name == "QA_short":
        return [{**p, "budget": 0.10} for p in built["QA_short"]]
    if name == "Retrieval":
        return with_budget(built["Retrieval"], 512)
    if name == "Mixed_B512":
        mixed = built["QA_long"][:N_MIXED_EACH] + round_robin(built["Code"], N_MIXED_EACH) + built["Retrieval"][:N_MIXED_EACH]
        return with_budget(mixed, 512)
    kind, budget_tokens = name.rsplit("_B", 1)
    return with_budget(built[kind], int(budget_tokens))

def fidelity(model: PreTrainedModel, prompts: list[dict[str, Any]], layer_sets: list[list[int]], with_full: bool = False) -> np.ndarray:
    # with_full adds the full cache as last column
    all_layers = list(range(model.config.num_hidden_layers))
    M = np.zeros((len(prompts), len(layer_sets) + with_full))
    for i, p in enumerate(tqdm(prompts, leave=False)):
        cap = capture(model, p["ids"], p["budget"])
        for j, layer_set in enumerate(layer_sets):
            M[i, j] = answer_logprob(model, cap, p["yhat"], layer_set)
        if with_full:
            M[i, -1] = answer_logprob(model, {**cap, "budget": 1.0}, p["yhat"], all_layers)
        del cap
        torch.cuda.empty_cache()
    return M

def mean_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def check_gate(gap: np.ndarray, damage: np.ndarray) -> dict[str, Any]:
    # gap = all layers deferred - s_last, damage = full cache - s_last, in nats per prompt
    gap_mean, gap_lo, gap_hi = mean_ci(gap)
    damage_mean, damage_lo, damage_hi = mean_ci(damage)
    n_informative = int((gap >= MIN_GAP).sum())
    return {"n": len(gap), "gap": gap_mean, "gap_lo": gap_lo, "gap_hi": gap_hi, "damage": damage_mean,
            "damage_lo": damage_lo, "damage_hi": damage_hi, "n_informative": n_informative,
            "gate_open": bool(gap_lo > 0 and damage_lo > 0 and n_informative >= MIN_INFORMATIVE)}

def split_informative(gap: np.ndarray) -> tuple[list[int], list[int]]:
    keep = [int(i) for i in np.argsort(-gap) if gap[i] >= MIN_GAP][: 2 * N_HALF]
    rng = np.random.default_rng(1)
    rng.shuffle(keep)
    half = len(keep) // 2
    return keep[:half], keep[half:]

def beam_search(evaluate: Callable[[list[tuple[int, ...]]], np.ndarray], gains: np.ndarray) -> dict[int, list[int]]:
    pool = [int(l) for l in np.argsort(-gains)[:LAYER_POOL]]
    beams = [()]
    best_by_k = {}
    for k in range(1, min(K_MAX, len(pool)) + 1):
        candidates = list(dict.fromkeys(tuple(sorted(b + (l,))) for b in beams for l in pool if l not in b))
        means = evaluate(candidates)
        top = np.argsort(means)[::-1][:BEAM]
        beams = [candidates[i] for i in top]
        best_by_k[k] = list(beams[0])
    return best_by_k

def validation_curve(best_by_k: dict[int, list[int]], M: np.ndarray) -> pd.DataFrame:
    # columns of M: no layer, all layers, then the sets
    none, every = M[:, 0], M[:, 1]
    gap = max(1e-6, float((every - none).mean()))
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(M), size=(10_000, len(M)))
    gap_boot = np.maximum(1e-6, (every - none)[idx].mean(axis=1))
    rows = []
    for j, k in enumerate(best_by_k):
        gain = M[:, 2 + j] - none
        boot = 100 * gain[idx].mean(axis=1) / gap_boot
        rows.append({"k": k, "layers": band_name(best_by_k[k]), "gap_closed": 100 * float(gain.mean()) / gap,
                     "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)

def choose_set(best_by_k: dict[int, list[int]], curve: pd.DataFrame) -> list[int]:
    # the best set if none closes 70% of the gap
    reach_filt = curve["gap_closed"] >= 100 * TAU
    row = curve[reach_filt].iloc[0] if reach_filt.any() else curve.loc[curve["gap_closed"].idxmax()]
    return best_by_k[row["k"]]

def calibrate(model: PreTrainedModel, prompts: list[dict[str, Any]], fidelity_fn: Callable[..., np.ndarray] = fidelity) -> dict[str, Any]:
    n_layers = model.config.num_hidden_layers
    all_layers = list(range(n_layers))
    M0 = fidelity_fn(model, prompts, [[], all_layers], with_full=True)
    gate = check_gate(M0[:, 1] - M0[:, 0], M0[:, 2] - M0[:, 0])
    if not gate["gate_open"]:
        return {"gate": gate, "layers": [], "best_single": [], "gains": np.zeros(n_layers), "curve": pd.DataFrame(columns=CURVE_COLUMNS)}

    search_ids, valid_ids = split_informative(M0[:, 1] - M0[:, 0])
    search_prompts = [prompts[i] for i in search_ids]
    valid_prompts = [prompts[i] for i in valid_ids]

    singles = fidelity_fn(model, search_prompts, [[]] + [[l] for l in all_layers])
    gains = (singles[:, 1:] - singles[:, :1]).mean(axis=0)
    best_by_k = beam_search(lambda sets: fidelity_fn(model, search_prompts, [list(s) for s in sets]).mean(axis=0), gains)
    M_valid = fidelity_fn(model, valid_prompts, [[], all_layers] + list(best_by_k.values()))
    curve = validation_curve(best_by_k, M_valid)
    return {"gate": gate, "layers": choose_set(best_by_k, curve), "best_single": best_by_k[1], "gains": gains, "curve": curve}

def replace_family(path: Path, rows: pd.DataFrame, name: str) -> None:
    if path.exists():
        old = pd.read_csv(path)
        rows = pd.concat([old[old["family"] != name], rows]) if len(rows) else old[old["family"] != name]
    rows.to_csv(path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES, help="the other families keep their saved results")
    args = parser.parse_args()

    tag = model_tag(args.model)
    out_dir = ROOT / "results" / "focalkv"
    out_dir.mkdir(parents=True, exist_ok=True)
    layers_path, gains_path = out_dir / f"focal_layers_{tag}.json", out_dir / f"layer_gains_{tag}.csv"
    model, tok, _ = load_model(args.model)
    stop_ids = get_stop_ids(model, tok)

    focal = json.loads(layers_path.read_text()) if layers_path.exists() else {"model": args.model, "sets": {}, "best_single": {}}
    gains = pd.read_csv(gains_path, index_col="layer") if gains_path.exists() else pd.DataFrame()
    built = {}
    for name in args.families:
        for kind in FAMILY_KINDS[name]:
            if kind not in built:
                built[kind] = build_prompts(kind, model, tok, stop_ids)
        found = calibrate(model, family_prompts(name, built))
        print(f"{name}: gate open {found['gate']['gate_open']}, focal layers {found['layers']}")
        # saved after every family, so a stopped run keeps the finished ones
        focal["sets"][name] = found["layers"]
        focal["best_single"][name] = found["best_single"]
        layers_path.write_text(json.dumps(focal, indent=1))
        gains[name] = found["gains"]
        gains.rename_axis("layer").to_csv(gains_path)
        replace_family(out_dir / f"calibration_gates_{tag}.csv", pd.DataFrame([{"family": name, **found["gate"]}]), name)
        replace_family(out_dir / f"calibration_curves_{tag}.csv", found["curve"].assign(family=name), name)
    print("families:", len(focal["sets"]), "| with focal layers:", sum(len(s) > 0 for s in focal["sets"].values()), "| saved to", out_dir)
