from __future__ import annotations
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "report" / "figs"
COLORS = ["#257de0", "#f47230", "#00b894"]
GRAY = "#666666"
MODELS = [("qwen", "Qwen3-8B", 36), ("llama", "Llama-3.1-8B", 32), ("mistral", "Mistral-7B", 32)]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.linewidth": 0.6, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.labelcolor": "#191919", "pdf.fonttype": 42, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})

def stage1_retention() -> pd.DataFrame:
    ret = pd.read_parquet(ROOT / "results" / "retention.parquet")
    per_q = ret.groupby(["method", "budget", "id", "sentence_tag"])["kept_fraction"].mean().unstack("sentence_tag")
    rows = []
    for (method, budget), q in per_q.groupby(level=["method", "budget"]):
        rows.append({"method": method, "budget": budget, "A": 100 * q["A"].mean(), "B": 100 * q["B"].mean(),
                     "n": len(q), "A_gt_B": int((q["A"] > q["B"]).sum()), "p": wilcoxon(q["A"], q["B"]).pvalue})
    return pd.DataFrame(rows)

def draw_stage1(table: pd.DataFrame) -> None:
    order = ["snapkv", "h2o", "streamingllm", "random", "icr", "qrhead"]
    labels = ["SnapKV", "H2O-\nstyle", "Streaming\nLLM", "Random", "ICR", "QRHead"]
    t10 = table[table["budget"] == 0.10].set_index("method")
    fig, ax = plt.subplots(figsize=(3.1, 1.9))
    x = np.arange(len(order))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, [t10.loc[m, "A"] for m in order], w, color=COLORS[0], label="Paragraph A (bridge entity)")
    ax.bar(x + w / 2 + 0.01, [t10.loc[m, "B"] for m in order], w, color=COLORS[1], label="Paragraph B (answer)")
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("Tokens kept (%)")
    ax.axvline(3.5, color=GRAY, lw=0.6, ls=":")
    ax.text(1.5, 92, "token-level", ha="center", fontsize=6.5, color=GRAY)
    ax.text(4.5, 92, "paragraph-level", ha="center", fontsize=6.5, color=GRAY)
    ax.set_ylim(0, 98)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "stage1_retention.pdf")

def load_run(model: str, split: str, method: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "results" / "hold" / model / f"{split}__{method}.parquet")

def band_scan() -> pd.DataFrame:
    splits = pd.read_csv(ROOT / "data" / "hotpotqa" / "hold_splits.csv")
    place = splits[(splits["split"] == "held") & splits["place"]].sort_values("rank")["id"].tolist()
    rows = []
    for model, _, n_layers in MODELS:
        for start in range(0, n_layers - 5, 3):
            run = load_run(model, "held", f"band_{start}..{start + 5}").loc[place]
            rows.append({"model": model, "start": start, "em": 100 * run["em"].mean()})
        for method in ["all-layer_s_last", "deferkv_decay"]:
            run = load_run(model, "held", method).loc[place]
            rows.append({"model": model, "start": method, "em": 100 * run["em"].mean()})
    return pd.DataFrame(rows)

def draw_band_scan(scan: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.75))
    for ax, (model, name, _) in zip(axes, MODELS):
        s = scan[scan["model"] == model]
        bands = s[s["start"].apply(lambda x: isinstance(x, int))]
        s_last = s[s["start"] == "all-layer_s_last"]["em"].iloc[0]
        deferkv = s[s["start"] == "deferkv_decay"]["em"].iloc[0]
        ax.axhline(deferkv, color=COLORS[1], lw=1, ls="--")
        ax.axhline(s_last, color=GRAY, lw=1, ls=":")
        ax.plot(bands["start"], bands["em"], color=COLORS[0], lw=2, marker="o", ms=3.5)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("First layer of the 6-layer band")
        if ax is axes[0]:
            ax.set_ylabel("EM (%)")
        ax.text(0, deferkv - 0.3, "DeferKV", ha="left", va="top", fontsize=6, color=COLORS[1])
        ax.text(bands["start"].iloc[-1], s_last - 0.3, "s_last", ha="right", va="top", fontsize=6, color=GRAY)
        ax.set_ylim(min(bands["em"].min(), s_last) - 1.5, deferkv + 0.8)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGS / "band_scan.pdf")

def peak_vs_score() -> pd.DataFrame:
    # only the tasks all four methods ran
    lb = pd.read_csv(ROOT / "results" / "focalkv" / "scores_by_task.csv")
    lb = lb[lb["bench"] == "longbench"]
    methods = ["s_last", "s_last-matched", "FocalKV", "DeferKV"]
    rows = []
    for model in ["qwen3", "llama"]:
        g = lb[(lb["model"] == model) & lb["B"].isin([128, 1024])]
        common = None
        for method in methods:
            for budget in (128, 1024):
                tasks = set(g[(g["method"] == method) & (g["B"] == budget)]["task"])
                common = tasks if common is None else common & tasks
        for method in methods:
            for budget in (128, 1024):
                gg = g[(g["method"] == method) & (g["B"] == budget) & g["task"].isin(common)]
                rows.append({"model": model, "method": method, "B": budget, "n_tasks": len(gg), "kv_mb": gg["kv_pre_y1_mb"].mean(), "score": gg["score"].mean()})
    return pd.DataFrame(rows)

def draw_peak(peak: pd.DataFrame) -> None:
    style = {"s_last": ("s_last", GRAY, "o"), "s_last-matched": ("s_last, matched peak", COLORS[2], "s"),
             "FocalKV": ("FocalKV", COLORS[0], "D"), "DeferKV": ("DeferKV", COLORS[1], "^")}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0))
    for ax, (model, name) in zip(axes, [("qwen3", "Qwen3-8B"), ("llama", "Llama-3.1-8B")]):
        p = peak[peak["model"] == model]
        for method, (label, color, marker) in style.items():
            pm = p[p["method"] == method].sort_values("B")
            ax.plot(pm["kv_mb"], pm["score"], color=color, lw=1.2, marker=marker, ms=5, label=label)
            if method == "s_last":
                for row in pm.itertuples():
                    offset = (8, -3) if row.B == 128 else (2, -10)
                    ax.annotate(f"B={row.B}", (row.kv_mb, row.score), textcoords="offset points", xytext=offset, fontsize=6, color=GRAY, ha="left")
        ax.set_xscale("log")
        ax.set_title(f"{name} ({p['n_tasks'].iloc[0]} tasks)", fontsize=8)
        ax.set_xlabel("Mean KV cache before y1 (MB, log scale)")
        if ax is axes[0]:
            ax.set_ylabel("LongBench score")
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(FIGS / "peak_vs_score.pdf")

if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    retention = stage1_retention()
    draw_stage1(retention)
    scan = band_scan()
    draw_band_scan(scan)
    peak = peak_vs_score()
    draw_peak(peak)

    print(retention[retention["budget"] == 0.10].round(3).to_string(index=False))
    print(scan.round(2).to_string(index=False))
    print(peak.round(2).to_string(index=False))
    print("figures written:", len(list(FIGS.glob("*.pdf"))))
