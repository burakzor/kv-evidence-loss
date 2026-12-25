from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hold_stats import paired_test
from scoring import normalize_answer

TABLES = ROOT / "report" / "tables"
SUMMARIZATION = ["gov_report", "qmsum", "multi_news", "samsum"]

# the hop band, the focal layers and the late band of each model, and the s_last budgets with matched memory
MODELS = {
    "qwen": {"band": "band_18..23", "focal": "band_19_20_22", "late": "band_30..35",
             "match_band": "all-layer_s_last_rho_0.25", "match_pool": "all-layer_s_last_rho_0.11"},
    "llama": {"band": "band_9..14", "focal": "band_5_10_13_14", "late": "band_26..31",
              "match_band": "all-layer_s_last_rho_0.25", "match_pool": "all-layer_s_last_rho_0.12"},
    "mistral": {"band": "band_15..20", "focal": "band_7_12_15_18", "late": "band_26..31",
                "match_band": "all-layer_s_last_rho_0.25", "match_pool": "all-layer_s_last_rho_0.12"},
}
SHORT_ROWS = [
    ("Full KV", lambda c: "full_kv"),
    ("DeferKV (all layers)", lambda c: "deferkv_decay"),
    ("Hop band, deferred", lambda c: c["band"]),
    ("Hop band, not deferred", lambda c: "nodefer_" + c["band"]),
    ("Early band (layers 0 to 5)", lambda c: "band_0..5"),
    ("Late band", lambda c: c["late"]),
    ("Focal layers, deferred", lambda c: c["focal"]),
    ("Focal layers, pool (FocalKV)", lambda c: c["focal"] + "_partial_m_0.20"),
    ("$\\slast$", lambda c: "all-layer_s_last"),
    ("$\\slast$, memory of hop band", lambda c: c["match_band"]),
    ("$\\slast$, memory of pool", lambda c: c["match_pool"]),
    ("SnapKV", lambda c: "snapkv_w_64"),
]

def load_run(model: str, split: str, method: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "results" / "hold" / model / f"{split}__{method}.parquet")

def short_table() -> list[str]:
    # a star marks p < 0.05 against the hop band
    lines = []
    for label, name in SHORT_ROWS:
        cells = [label]
        for model, c in MODELS.items():
            run = load_run(model, "fresh", name(c))
            mark = ""
            if name(c) != c["band"]:
                p = paired_test(run, load_run(model, "fresh", c["band"]), "em")["mcnemar_p"]
                mark = "$^{*}$" if p < 0.05 else ""
            cells += [f"{100 * run['em'].mean():.1f}{mark}", f"{100 * run['f1'].mean():.1f}", f"{run['kv_pre_y1_mb'].mean():.0f}"]
        lines.append(" & ".join(cells) + " \\\\")
        if label in ("DeferKV (all layers)", "Late band", "Focal layers, pool (FocalKV)"):
            lines.append("\\midrule")
    return lines

def short_tests() -> pd.DataFrame:
    pairs = [("band", "nodefer"), ("band", "deferkv_decay"), ("band", "band_0..5"), ("band", "late"),
             ("band", "match_band"), ("focal", "band"), ("pool", "match_pool"), ("pool", "deferkv_decay")]
    rows = []
    for model, c in MODELS.items():
        names = {"band": c["band"], "nodefer": "nodefer_" + c["band"], "late": c["late"], "focal": c["focal"],
                 "pool": c["focal"] + "_partial_m_0.20", "match_band": c["match_band"], "match_pool": c["match_pool"]}
        for a, b in pairs:
            run_a = load_run(model, "fresh", names.get(a, a))
            run_b = load_run(model, "fresh", names.get(b, b))
            for metric in ["em", "f1", "contains"]:
                t = paired_test(run_a, run_b, metric)
                rows.append({"model": model, "a": a, "b": b, "metric": metric, "diff": 100 * t["diff_a_minus_b"],
                             "lo": 100 * t["ci95_low"], "hi": 100 * t["ci95_high"], "mcnemar_p": t["mcnemar_p"]})
        for b in ["nodefer", "all-layer_s_last"]:
            t = paired_test(load_run(model, "squad_singlehop", c["band"]), load_run(model, "squad_singlehop", names.get(b, b)), "em")
            rows.append({"model": model, "a": "band (SQuAD)", "b": b, "metric": "em", "diff": 100 * t["diff_a_minus_b"],
                         "lo": 100 * t["ci95_low"], "hi": 100 * t["ci95_high"], "mcnemar_p": t["mcnemar_p"]})
    return pd.DataFrame(rows)

def stage1_answers() -> dict[str, float]:
    answers = ROOT / "results" / "answers"
    em = {}
    for name in ["full_1.0", "snapkv_0.1"]:
        a = pd.read_parquet(answers / f"{name}.parquet")
        em[name] = 100 * (a["answer"].map(normalize_answer) == a["gold"].map(normalize_answer)).mean()
    ret = pd.read_parquet(ROOT / "results" / "retention.parquet")
    keep = pd.read_parquet(ROOT / "data" / "hotpotqa" / "filter_qwen3_8b.parquet")["keep"]
    b_filt = ret[(ret["sentence_tag"] == "B") & (ret["method"] == "snapkv") & (ret["budget"] == 0.1)]
    b_kept = b_filt.groupby("id")["kept_fraction"].mean()
    a = pd.read_parquet(answers / "snapkv_0.1.parquet")
    exact = a["answer"].map(normalize_answer) == a["gold"].map(normalize_answer)
    d = pd.DataFrame({"b": b_kept, "exact": exact}).dropna()
    d = d[d.index.isin(keep.index[keep])]
    p = mannwhitneyu(d[d["exact"]]["b"], d[~d["exact"]]["b"]).pvalue
    return {"em_full": em["full_1.0"], "em_snapkv": em["snapkv_0.1"], "n_rq2": len(d),
            "b_kept_exact": 100 * d[d["exact"]]["b"].mean(), "b_kept_inexact": 100 * d[~d["exact"]]["b"].mean(),
            "p": p}

def longbench_tables() -> tuple[list[str], list[str]]:
    lb = pd.read_csv(ROOT / "results" / "focalkv" / "scores_by_task.csv")
    lb = lb[(lb["bench"] == "longbench") & (lb["B"] == 512)]
    tabs = {}
    for model in ["llama", "qwen3"]:
        x = lb[lb["model"] == model]
        score = x.pivot_table(index="task", columns="method", values="score")
        kv = x.pivot_table(index="task", columns="method", values="kv_pre_y1_mb")
        peak = x.pivot_table(index="task", columns="method", values="peak_mem_mb")
        if model == "qwen3":
            # the summarization calibration failed its gate, so FocalKV is s_last there by definition
            for task in SUMMARIZATION:
                for tab in (score, kv, peak):
                    tab.loc[task, "FocalKV"] = tab.loc[task, "s_last"]
        tabs[model] = (score, kv, peak)

    order = ["Full KV", "DeferKV", "DGE-W", "AdaKV", "SnapKV", "PyramidKV", "TOVA", "ExpectedAttention", "StreamingLLM", "s_last", "FocalKV", "FocalKV-universal"]
    names = {"ExpectedAttention": "Expected Attention", "s_last": "$\\slast$", "FocalKV-universal": "FocalKV, one layer set for all tasks"}
    main_lines = []
    for method in order:
        cells = [names.get(method, method)]
        for model in ["llama", "qwen3"]:
            score, kv, peak = tabs[model]
            cells += [f"{score[method].mean():.2f}", f"{kv[method].mean():.0f}", f"{peak[method].mean() / 1024:.2f}"]
        main_lines.append(" & ".join(cells) + " \\\\")
        if method in ("AdaKV", "s_last"):
            main_lines.append("\\midrule")

    task_names = {"narrativeqa": "NarrativeQA", "qasper": "Qasper", "multifieldqa_en": "MultiFieldQA",
                  "hotpotqa": "HotpotQA", "2wikimqa": "2WikiMQA", "musique": "MuSiQue", "gov_report": "GovReport",
                  "qmsum": "QMSum", "multi_news": "MultiNews", "trec": "TREC", "triviaqa": "TriviaQA",
                  "samsum": "SAMSum", "passage_count": "PassageCount", "passage_retrieval_en": "PassageRetr.",
                  "lcc": "LCC", "repobench-p": "RepoBench-P"}
    task_lines = []
    for task, label in task_names.items():
        cells = [label]
        for model in ["llama", "qwen3"]:
            for method in ["Full KV", "DeferKV", "s_last", "FocalKV"]:
                value = f"{tabs[model][0].loc[task, method]:.1f}"
                if model == "qwen3" and method == "FocalKV" and task in SUMMARIZATION:
                    value += "$^{\\dagger}$"
                cells.append(value)
        task_lines.append(" & ".join(cells) + " \\\\")
    return main_lines, task_lines

def signed(diff: float, lo: float, hi: float, digits: int = 2) -> str:
    # a star when the 95% interval excludes zero
    star = "^{*}" if lo > 0 or hi < 0 else ""
    return f"${diff:+.{digits}f}{star}$"

def paired_tables() -> tuple[list[str], list[str]]:
    macro = pd.read_csv(ROOT / "results" / "focalkv" / "paired_macro.csv")

    def cell(bench: str, model: str, budget: int, a: str, b: str, length: int | None = None, digits: int = 2) -> str:
        # empty if the pair was not run
        m = macro[(macro["bench"] == bench) & (macro["model"] == model) & (macro["B"] == budget) & (macro["A"] == a) & (macro["B_method"] == b)]
        if length is not None:
            m = m[m["length"] == length]
        if not len(m):
            return ""
        r = m.iloc[0]
        return signed(r["diff"], r["lo"], r["hi"], digits)

    lines = []
    upper = [("FocalKV $-$ $\\slast$", "FocalKV", "s_last"), ("FocalKV $-$ matched $\\slast$", "FocalKV", "s_last-matched"),
             ("DeferKV $-$ matched $\\slast$", "DeferKV", "s_last-matched"), ("FocalKV $-$ DeferKV", "FocalKV", "DeferKV")]
    for label, a, b in upper:
        for i, budget in enumerate([128, 1024]):
            lines.append(f"    {label if i == 0 else ''} & {budget} & {cell('longbench', 'llama', budget, a, b)} & "
                         f"{cell('longbench', 'qwen3', budget, a, b)} \\\\")
    lines += ["    \\midrule", "    \\multicolumn{4}{l}{\\textit{FocalKV minus each baseline, $B=512$}} \\\\"]
    names = {"ExpectedAttention": "Expected Attention", "s_last": "$\\slast$"}
    for b in ["DeferKV", "DGE-W", "SnapKV", "PyramidKV", "TOVA", "AdaKV", "ExpectedAttention", "StreamingLLM", "s_last"]:
        lines.append(f"    {names.get(b, b)} & 512 & {cell('longbench', 'llama', 512, 'FocalKV', b)} & "
                     f"{cell('longbench', 'qwen3', 512, 'FocalKV', b)} \\\\")
    lines.append("    \\midrule")
    ablations = [("FocalKV $-$ nodefer", "FocalKV", "FocalKV-nodefer"), ("nodefer $-$ $\\slast$", "FocalKV-nodefer", "s_last"),
                 ("FocalKV $-$ full deferral", "FocalKV", "FocalKV-band"), ("FocalKV $-$ one layer", "FocalKV", "FocalKV-k1"),
                 ("FocalKV $-$ one set", "FocalKV", "FocalKV-universal")]
    for label, a, b in ablations:
        lines.append(f"    {label} & 512 & {cell('longbench', 'llama', 512, a, b)} & "
                     f"{cell('longbench', 'qwen3', 512, a, b)} \\\\")

    ruler = []
    comparisons = [("FocalKV $-$ $\\slast$", "FocalKV", "s_last"), ("FocalKV $-$ DeferKV", "FocalKV", "DeferKV"),
                   ("DeferKV $-$ $\\slast$", "DeferKV", "s_last"), ("Full KV $-$ DeferKV", "Full KV", "DeferKV")]
    for label, a, b in comparisons:
        for i, (model, name) in enumerate([("llama", "Llama"), ("qwen3", "Qwen3")]):
            cells = [cell("ruler", model, 512, a, b, length, digits=1) for length in (4096, 8192, 16384)]
            ruler.append(f"    {label if i == 0 else ''} & {name} & " + " & ".join(cells) + " \\\\")
    return lines, ruler

if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    short = short_table()
    longbench, per_task = longbench_tables()
    paired, ruler = paired_tables()
    for name, lines in [("short", short), ("longbench", longbench), ("pertask", per_task), ("paired", paired),
                        ("ruler", ruler)]:
        (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")

    tests = short_tests()
    pd.set_option("display.width", 200)
    print(tests.round(3).to_string(index=False))
    print({k: round(v, 4) for k, v in stage1_answers().items()})
    print("tables written:", len(list(TABLES.glob("*.tex"))), "| short rows:", len(short), "| per-task rows:", len(per_task))
