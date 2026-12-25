from __future__ import annotations
import hashlib
import json
import re
import subprocess
import sys
import types
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any
import numpy as np
import pandas as pd
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from test_hold_equivalence import FakeTok, cut, notebook_cells, old_namespace, tiny_models  # adds scripts/ to the path
import focal_calibration
import focal_presses
import focal_tasks
import hold_generation
import run_focalkv

QUIET = {"print": lambda *a, **k: None, "display": lambda *a, **k: None}

def eval_namespace(cells: dict[str, str], model: PreTrainedModel) -> dict[str, Any]:
    ns = old_namespace(cells, model)
    ns.update(QUIET)
    ns.update({"KVPRESS_AVAILABLE": True, "json": json, "SnapKVPress": focal_presses.SnapKVPress, "EXT": {"chunk": 20}})
    ns["CONFIG"]["model_name"] = "meta-llama/Llama-3.1-8B-Instruct"  # the cell checks which model its layer sets belong to
    exec(cut(cells["Y0"], "class KVPressAdapter", "def pairs_table"), ns)
    exec(cut(cells["Z0"], "class ProtectedKVPressAdapter", "PROT_BASELINES = {}"), ns)
    exec(cut(cells["X3a"], "def f_hh", "def f_snap"), ns)
    exec(cut(cells["W0"], "class LayerAwareProtectedAdapter", "def f_tova_nb"), ns)
    run_real = subprocess.run
    subprocess.run = lambda *a, **k: None  # the cell installs packages with pip
    try:
        exec(cells["E0"].split("# ---- resume from")[0], ns)
    finally:
        subprocess.run = run_real
    return ns

def focal_sets(ns: dict[str, Any]) -> dict[str, Any]:
    return {"sets": ns["FKV_SETS"], "best_single": ns["FKV_SINGLE"]}

def test_presses(eval_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    tok = FakeTok()
    rng = np.random.default_rng(0)
    prompts = [" ".join(str(x) for x in rng.integers(0, 97, n)) for n in (100, 700, 1500)]
    methods = focal_presses.MAIN_METHODS + focal_presses.ABLATIONS
    n_checks, failures, per_method = 0, [], {}
    for model_name, model in models.items():
        n_layers = model.config.num_hidden_layers
        ns = eval_namespace(eval_cells, model)
        # small layer sets, because the small models have 6 layers
        ns["FKV_SETS"] = {"QA_long_B512": [2, 3], "QA_long_B128": [1, 4], "Mixed_B512": [0, 5], "Retrieval": [], "Code_B512": [3]}
        ns["FKV_SINGLE"] = {"QA_long_B512": [3], "QA_long_B128": [4], "Mixed_B512": [5], "Retrieval": [], "Code_B512": [3]}
        focal = focal_sets(ns)
        for method in methods:
            for prompt in prompts:
                n = len(prompt.split())
                for budget_tokens in (40, 128, 512):
                    for family in ("QA_long", "Code"):
                        if family == "QA_long" and budget_tokens == 40:
                            continue
                        budget = min(1.0, budget_tokens / n)
                        old_press = ns["make_factory"](method, family, budget_tokens, budget)()
                        layers = focal_presses.method_layers(method, family, budget_tokens, focal)
                        new_press = focal_presses.make_focal_press(method, layers, budget, n_layers)
                        a = ns["generate_one"](model, tok, prompt, press=old_press, stop_ids=set(), max_new_tokens=10, record_masks=False, return_layer_lens=True)
                        b = hold_generation.generate_hold(model, tok, prompt, new_press, set(), max_new_tokens=10, record_masks=False, return_layer_lens=True)
                        diff = [k for k in ["generated_ids", "kv_pre_y1_mb", "kv_post_y1_mb", "pre_y1_lens", "post_y1_lens"] if a[k] != b[k]]
                        n_checks += 1
                        per_method.setdefault(method, set()).add(tuple(b["generated_ids"]))
                        if diff:
                            failures.append((model_name, method, n, budget_tokens, family, diff))
    # the comparison means something only if the methods really give different answers
    answers = {method: frozenset(x) for method, x in per_method.items()}
    n_distinct = len(set(answers.values()))
    print(f"presses: {n_checks} comparisons, {len(failures)} differ | distinct methods {n_distinct} of {len(methods)}")
    for f in failures[:10]:
        print("  DIFF", f)
    return not failures and n_distinct == len(methods)

def test_logits(eval_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    rng = np.random.default_rng(3)
    ids = torch.tensor([rng.integers(0, 97, 900).tolist()])
    n_checks, n_diff = 0, 0
    for model in models.values():
        ns = eval_namespace(eval_cells, model)
        ns["FKV_SETS"] = {"QA_long_B128": [1, 4], "Mixed_B512": [0, 5]}
        ns["FKV_SINGLE"] = {"QA_long_B128": [4]}
        for method in focal_presses.MAIN_METHODS[1:] + focal_presses.ABLATIONS:
            budget = 128 / 900
            layers = focal_presses.method_layers(method, "QA_long", 128, focal_sets(ns))
            presses = [ns["make_factory"](method, "QA_long", 128, budget)(), focal_presses.make_focal_press(method, layers, budget, model.config.num_hidden_layers)]
            caches, logits = [], []
            for press in presses:
                cache = ns["DynamicCache"]()
                press.start_question(900)
                with torch.inference_mode(), press(model):
                    model(input_ids=ids, past_key_values=cache, use_cache=True)
                    if hasattr(press, "set_phase"):
                        press.set_phase("first_decode")
                    else:
                        press.phase = "first_decode"
                    out = model(input_ids=ids[:, :1], past_key_values=cache, position_ids=torch.tensor([[900]]), use_cache=True)
                caches.append(cache)
                logits.append(out.logits)
            same = torch.equal(*logits)
            for x, y in zip(caches[0].layers, caches[1].layers):
                same &= torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
            n_checks += 1
            n_diff += not same
    print(f"kept keys and values: {n_checks} comparisons, {n_diff} differ")
    return n_diff == 0

def test_generation_options(eval_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    class SpecialTok(FakeTok):
        def __call__(self, prompt: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> dict[str, Any]:
            return super().__call__(("1 " if add_special_tokens else "") + prompt)

    tok = SpecialTok()
    prompt = " ".join(str(x) for x in np.random.default_rng(4).integers(0, 97, 300))
    ok = True
    for model in models.values():
        ns = eval_namespace(eval_cells, model)
        plain = hold_generation.generate_hold(model, tok, prompt, None, set(), max_new_tokens=6, record_masks=False)
        stops = {plain["generated_ids"][0], plain["generated_ids"][3]}
        for special in (False, True):
            a = ns["generate_one"](model, tok, prompt, press=None, stop_ids=stops, max_new_tokens=6, record_masks=False, suppress_first=stops, add_special_tokens=special)
            b = hold_generation.generate_hold(model, tok, prompt, None, stops, max_new_tokens=6, record_masks=False, not_first=stops, add_special_tokens=special)
            ok &= a["generated_ids"] == b["generated_ids"] and a["prompt_tokens"] == b["prompt_tokens"]
            ok &= b["generated_ids"][0] not in stops and b["prompt_tokens"] == 300 + special
    print("generation options identical:", ok)
    return ok

def test_layer_sets(eval_cells: dict[str, str], ruler_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    model = models["llama-like"]
    ns = eval_namespace(eval_cells, model)
    exec(cut(ruler_cells["E0"], "def ruler_family", "def fkv_set_key"), ns)
    focal = focal_sets(ns)
    ok = {t: ns["LB_FAMILY"][t] for t in ns["LB_TASKS"]} == focal_tasks.LB_FAMILY and ns["LB_TASKS"] == focal_tasks.LB_TASKS
    for budget_tokens in (128, 512, 1024):
        for family in set(focal_tasks.LB_FAMILY.values()):
            for method in focal_presses.MAIN_METHODS + focal_presses.ABLATIONS:
                ok &= ns["method_set"](method, family, budget_tokens) == focal_presses.method_layers(method, family, budget_tokens, focal)
    ruler_tasks = ["cwe", "fwe", "niah_multikey_1", "niah_single_2", "qa_1", "qa_2", "vt"]
    ok &= all(ns["ruler_family"](t) == focal_tasks.ruler_family(t) for t in ruler_tasks)
    print("layer sets and task families identical:", ok)
    return ok

def test_scores(eval_cells: dict[str, str], ruler_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    ns = eval_namespace(eval_cells, models["llama-like"])
    exec(cut(ruler_cells["E3"], "def _ruler_parse_answers", "def ruler_load"), ns)
    exec(cut(eval_cells["E1"], "def lb_score_rows", "MATCHED ="), ns)
    texts = ["The Kings of 1994", "Location\nNumber", "\nParagraph 7\nmore", "x = foo(1)\n# comment", "Location\nother", "12 paragraphs", "",
             "`code`\nreturn value;", "a longer summary of the report about water and money"]
    golds = [["Kings", "The Lakers"], ["Paragraph 7"], ["x = foo(2)"], ["Location"], ["12"], ["return value"], ["report about money"]]
    classes = ["Location", "Other location", "Number"]
    n_checks, n_diff = 0, 0
    for task in focal_tasks.LB_TASKS:
        for gold in golds:
            if task == "passage_retrieval_en" and "Paragraph" not in gold[0]:
                continue
            ids = [f"q{i}" for i in range(len(texts))]
            df = pd.DataFrame({"answers": [gold] * len(ids), "all_classes": [classes] * len(ids)}, index=ids)
            old_scores, _ = ns["lb_score_rows"](task, df, pd.DataFrame({"pred_raw": texts}, index=ids))
            new_scores = [focal_tasks.longbench_score(task, t, gold, classes) for t in texts]
            n_checks += len(ids)
            n_diff += sum(a != b for a, b in zip(old_scores, new_scores))
    for task in ["qa_1", "vt"]:
        for gold in golds:
            for t in texts:
                n_checks += 1
                n_diff += ns["ruler_score"](t, json.dumps(gold), task) != focal_tasks.ruler_score(task, t, gold)
    print(f"scores: {n_checks} comparisons, {n_diff} differ")
    return n_diff == 0

def calibration_namespace(cells: dict[str, str], model: PreTrainedModel) -> dict[str, Any]:
    ns = old_namespace(cells, model)
    ns.update(QUIET)
    ns.update({"json": json, "WCFG": {"fid_min_gap": 0.05}, "SMOKE": False, "EXT_DIR": Path("/tmp/none"), "w_block": lambda *a: None})
    exec(cut(cells["X3a"], "def band_name", "def f_hh"), ns)
    exec(cut(cells["W0"], "QGEN = ", "@torch.inference_mode()\ndef fid_capture"), ns)
    exec(cells["C1"], ns)
    return ns

def test_calibration_logprobs(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    rng = np.random.default_rng(1)
    n_checks, worst = 0, 0.0
    for model in models.values():
        ns = calibration_namespace(cells, model)
        all_layers = list(range(model.config.num_hidden_layers))
        prompts = [{"ids": torch.tensor([rng.integers(0, 97, n).tolist()]), "yhat": rng.integers(0, 97, k).tolist(), "budget": b}
                   for n, k, b in [(200, 12, 0.10), (700, 5, 0.05), (900, 2, 0.5)]]
        sets = [[], all_layers, [2], [1, 3, 4]]
        old = np.hstack([ns["_fid_matrix_b"](prompts, sets), ns["_fid_anchor_matrix"](prompts, "x")[:, 2:]])
        new = focal_calibration.fidelity(model, prompts, sets, with_full=True)
        n_checks += old.size
        worst = max(worst, float(np.abs(old - new).max()))
    print(f"calibration: {n_checks} log-probs, largest difference {worst:.3g}")
    return worst == 0.0

def made_up_fidelity(prompts: list[dict[str, Any]], layer_sets: list[list[int]], noise: float, strength: float) -> np.ndarray:
    M = np.zeros((len(prompts), len(layer_sets)))
    for i, p in enumerate(prompts):
        for j, layer_set in enumerate(layer_sets):
            weights = [strength * p["w"] / (1 + abs(l - 7)) for l in layer_set]
            digest = hashlib.md5(f"{p['id']}{sorted(layer_set)}".encode()).digest()
            M[i, j] = -10 + sum(w * 0.8 ** r for r, w in enumerate(sorted(weights, reverse=True))) + noise * digest[0] / 255
    return M

def test_calibration_procedure(cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    n_layers = 12
    ok, n_open = True, 0
    settings = [(0.05, 1.0, 1.0), (1.0, 0.3, 1.0), (0.2, 1.0, 0.0), (0.05, 0.0, 1.0), (0.0, 0.01, 1.0), (3.0, 1.0, 1.0)]
    for case, (noise, strength, damage) in enumerate(settings):
        rng = np.random.default_rng(case)
        prompts = [{"id": f"c{case}_{i}", "w": float(w), "budget": 0.1, "ids": torch.zeros(1, 50 + i)} for i, w in enumerate(rng.random(230))]
        ns = calibration_namespace(cells, models["llama-like"])
        full = lambda P, noise=noise, strength=strength, damage=damage: (made_up_fidelity(P, [[]], noise, strength) + damage * np.array([[p["w"]] for p in P]))
        ns["N_LAYERS"] = n_layers
        ns["_fid_matrix_b"] = lambda P, sets, desc="": made_up_fidelity(P, sets, noise, strength)
        ns["_fid_anchor_matrix"] = lambda P, desc: np.hstack([made_up_fidelity(P, [[], list(range(n_layers))], noise, strength), full(P)])

        def new_fidelity(model: PreTrainedModel, P: list[dict[str, Any]], sets: list[list[int]], with_full: bool = False) -> np.ndarray:
            M = made_up_fidelity(P, sets, noise, strength)
            return np.hstack([M, full(P)]) if with_full else M

        old = ns["_fkv_calibrate"](prompts, "test")
        fake_model = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=n_layers))
        new = focal_calibration.calibrate(fake_model, prompts, new_fidelity)
        same = old["chosen"] == new["layers"] and old["diag"]["gate_defer"] == new["gate"]["gate_open"]
        same &= bool(np.allclose(old["gains_1"], new["gains"], atol=1e-12, rtol=0))
        same &= old["diag"]["ci95_lo"] == new["gate"]["gap_lo"] and old["diag"]["damage_ci95_lo"] == new["gate"]["damage_lo"]
        if new["gate"]["gate_open"]:
            n_open += 1
            same &= list(old["curve"]["layers"]) == list(new["curve"]["layers"])
            a = old["curve"][["gap_closed_pct", "ci95_lo", "ci95_hi"]].to_numpy()
            b = new["curve"][["gap_closed", "ci95_low", "ci95_high"]].to_numpy()
            same &= bool(np.allclose(a, b, atol=1e-9, rtol=0))
        ok &= same
    print(f"calibration procedure: {len(settings)} cases ({n_open} with an open gate), identical: {ok}")
    return ok and 0 < n_open < len(settings)

class WordTok:
    # splits a text into words and spaces
    chat_template = "yes"

    def __init__(self) -> None:
        self.ids, self.words = {}, []

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False, truncation: bool = False) -> dict[str, Any]:
        out = []
        for word in re.findall(r"\s|\S+", text):
            if word not in self.ids:
                self.ids[word] = len(self.words)
                self.words.append(word)
            out.append(self.ids[word])
        return {"input_ids": torch.tensor([out]) if return_tensors else out}

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.words[int(i)] for i in ids)

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool, enable_thinking: bool) -> str:
        return f"<user> {messages[0]['content']} <assistant> "

def fake_datasets() -> Callable[..., Any]:
    # made-up HotpotQA, LCC, GovReport and RULER data
    rng = np.random.default_rng(9)
    words = [f"w{i}" for i in range(400)]
    text = lambda n: " ".join(rng.choice(words, n))
    train = [{"id": f"h{i}", "context": {"title": [f"T{i}_{j}" for j in range(4)],
                                         "sentences": [[text(8) + ".", " " + text(9) + "."] for _ in range(4)]}} for i in range(3000)]
    code = {}
    for language in ["python", "java", "csharp"]:
        code[language] = [{"context": "\n".join(text(12) for _ in range(int(rng.integers(20, 120))))} for _ in range(400)]
    reports = [{"report": text(int(rng.integers(100, 1500)))} for _ in range(400)]
    ruler = []
    for task in ["vt", "qa_1", "cwe", "niah"]:
        for i in range(80):
            ruler.append({"task": task, "context": text(30), "question": text(5) if task != "cwe" else "", "answer_prefix": " " + text(3),
                          "answer": [text(1), text(1)], "max_new_tokens": 30 + i})

    class Table(list):
        def to_pandas(self) -> pd.DataFrame:
            return pd.DataFrame(list(self))

    def load(path: str, name: str | None = None, split: str | None = None, streaming: bool = False) -> Any:
        if "hotpot" in path:
            return train
        if "LCC" in path:
            return code[path.split("_")[-1]]
        if "govreport" in path:
            return reports
        return Table(ruler)
    return load

def test_prompts(calib_cells: dict[str, str], ruler_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    def fake_answer(prompt: str, max_new_tokens: int) -> Any:
        # depends on the prompt, sometimes too short to be used
        digest = hashlib.md5(prompt.encode()).digest()
        n = 1 if digest[0] < 20 else min(max_new_tokens, 12)
        return [int(b) for b in digest[:n]], " ".join(["why"] * (1 if digest[1] < 30 else 6))

    def old_generate(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompt: str, press: Any = None, stop_ids: set[int] | None = None, max_new_tokens: int = 64, record_masks: bool = True) -> Any:
        ids, answer = fake_answer(prompt, max_new_tokens)
        return {"generated_ids": ids, "answer": answer}

    def new_generate(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompt: str, press: Any, stop_ids: set[int], max_new_tokens: int = 64, record_masks: bool = True) -> Any:
        return old_generate(model, tok, prompt, max_new_tokens=max_new_tokens)

    tok = WordTok()
    load = fake_datasets()
    model = models["llama-like"]
    ns = calibration_namespace(calib_cells, model)
    ns.update({"tok": tok, "generate_one": old_generate, "STOP_IDS": set()})
    exec(cut(calib_cells["2.1"], "def format_chat_prompt", "def build_qa_prompt"), ns)
    # smaller targets, because the made-up texts are short
    ns["FKV_CFG"].update({"n_qa_long": 60, "n_code": 90, "n_ret": 20, "n_summ": 80, "qa_long_tokens": 900, "code_tokens": 500,
                          "ret_tokens": 1200, "summ_tokens": 900, "n_mix_each": 10})
    new = focal_calibration
    saved = {k: getattr(new, k) for k in ["N_QA", "N_OTHER", "QA_LONG_TOKENS", "CODE_TOKENS", "RETRIEVAL_TOKENS", "SUMMARY_TOKENS",
                                          "N_MIXED_EACH", "generate_hold", "load_dataset"]}
    datasets_real = sys.modules["datasets"].load_dataset
    sys.modules["datasets"].load_dataset = load
    old_prompts, new_prompts = {}, {}
    try:
        new.generate_hold, new.load_dataset = new_generate, load
        new.QA_LONG_TOKENS, new.CODE_TOKENS, new.RETRIEVAL_TOKENS, new.SUMMARY_TOKENS = 900, 500, 1200, 900
        new.N_MIXED_EACH = 10
        for kind, builder, n in [("QA_long", "build_qa_long", 60), ("Code", "build_code", 90), ("Retrieval", "build_ret_v2", 20),
                                 ("Summarization", "build_summ", 80)]:
            new.N_QA = new.N_OTHER = n
            old_prompts[kind] = ns[builder]()
            new_prompts[kind] = new.build_prompts(kind, model, tok, set())
        # budgets and the mixed family
        code_mix = ns["_interleave"](old_prompts["Code"], 10, key=lambda p: p["id"].split("_")[1])
        old_prompts["Mixed_B512"] = (ns["with_budget_tokens"](old_prompts["QA_long"][:10], 512) + ns["with_budget_tokens"](code_mix, 512) + old_prompts["Retrieval"][:10])
        old_prompts["QA_long_B128"] = ns["with_budget_tokens"](old_prompts["QA_long"], 128)
        old_prompts["Retrieval_budget"] = old_prompts["Retrieval"]
        new_prompts = {**new_prompts, "Mixed_B512": new.family_prompts("Mixed_B512", new_prompts), "QA_long_B128": new.family_prompts("QA_long_B128", new_prompts),
                       "Retrieval_budget": new.family_prompts("Retrieval", new_prompts)}
        # RULER
        ns["FKV_EVAL_LOG"] = {}
        exec(cut(ruler_cells["E3"], "RULER_LENGTHS", "def e3_ruler"), ns)
        old_ruler = ns["ruler_load"](4096)
        new_ruler = focal_tasks.load_ruler(tok, 4096, load("ruler").to_pandas())
    finally:
        sys.modules["datasets"].load_dataset = datasets_real
        for k, v in saved.items():
            setattr(new, k, v)

    ok = True
    for kind, old in old_prompts.items():
        found = new_prompts[kind]
        same = [p["id"] for p in old] == [p["id"] for p in found] and len(old) > 0
        same = same and all(torch.equal(p["ids"], q["ids"]) and p["yhat"] == q["yhat"] for p, q in zip(old, found))
        if kind in ("Mixed_B512", "QA_long_B128", "Retrieval_budget"):
            same = same and [p["budget"] for p in old] == [q["budget"] for q in found]
        ok &= same
        print(f"  {kind}: {len(old)} prompts, identical: {same}")
    same = list(old_ruler.index) == list(new_ruler.index) and list(old_ruler["prompt"]) == list(new_ruler["prompt"])
    same &= list(old_ruler["max_new_tokens"]) == list(new_ruler["max_new_tokens"])
    same &= [json.loads(x) for x in old_ruler["refs_json"]] == list(new_ruler["answers"])
    print(f"  RULER: {len(old_ruler)} prompts, identical: {same}")
    return ok and same

def test_matched_budget(eval_cells: dict[str, str], models: dict[str, PreTrainedModel]) -> bool:
    ns = eval_namespace(eval_cells, models["llama-like"])
    exec(cut(eval_cells["E1"], "def lb_matched_B", "def e1_longbench"), ns)
    tok = WordTok()
    ns["tok"] = tok
    rng = np.random.default_rng(2)
    ok, budgets = True, []
    for layers, budget_tokens in [([2, 3], 128), ([1], 1024), ([0, 1, 2, 3], 512)]:
        prompts_df = pd.DataFrame({"prompt": [" ".join(["1"] * int(n)) for n in rng.integers(100, 9000, 15)], "add_special": False})
        old = ns["lb_matched_B"](prompts_df, layers, budget_tokens)
        new = run_focalkv.matched_tokens(tok, prompts_df, layers, budget_tokens, 6)
        ok &= old == new
        budgets.append(new)
    print("matched budgets identical:", ok, budgets)
    # the focal layers hold extra tokens, so every matched budget must be larger than the plain one
    return ok and budgets[0] > 128 and budgets[1] > 1024 and budgets[2] > 512

if __name__ == "__main__":
    eval_cells, ruler_cells, calib_cells = [notebook_cells(p) for p in sys.argv[1:4]]
    models = tiny_models()
    results = {
        "presses": test_presses(eval_cells, models),
        "kept keys and values": test_logits(eval_cells, models),
        "generation options": test_generation_options(eval_cells, models),
        "layer sets": test_layer_sets(eval_cells, ruler_cells, models),
        "scores": test_scores(eval_cells, ruler_cells, models),
        "calibration log-probs": test_calibration_logprobs(calib_cells, models),
        "calibration procedure": test_calibration_procedure(calib_cells, models),
        "prompts": test_prompts(calib_cells, ruler_cells, models),
        "matched budget": test_matched_budget(eval_cells, models),
    }
    print("\nALL PASSED" if all(results.values()) else f"\nFAILED: {[k for k, v in results.items() if not v]}")
