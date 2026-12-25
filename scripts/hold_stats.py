from __future__ import annotations
from collections.abc import Sequence
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from scoring import contains_score, f1_score, normalize_answer

def score_hold(prediction: str, gold: str, aliases: Sequence[str] = ()) -> dict[str, Any]:
    # em and f1 take the best gold or alias
    contains = contains_score(prediction, gold)
    em = normalize_answer(prediction) == normalize_answer(gold) or any(normalize_answer(prediction) == normalize_answer(a) for a in aliases)
    f1 = max([f1_score(prediction, gold)] + [f1_score(prediction, a) for a in aliases]) if aliases else f1_score(prediction, gold)
    return {"em": bool(em), "f1": float(f1), "contains": bool(contains), "contains_alias": bool(contains or any(contains_score(prediction, a) for a in aliases))}

def ab_retention(kept: np.ndarray, spans_df: pd.DataFrame) -> tuple[float, float]:
    # the mask must cover the same prompt as the spans
    assert int(spans_df["n_tokens"].iat[0]) == kept.shape[2]
    out = {}
    for tag in ("A", "B"):
        tag_filt = spans_df["sentence_tag"] == tag
        r = spans_df[tag_filt].iloc[0]
        out[tag] = float(kept[:, :, int(r["tok_start"]) : int(r["tok_end"]) + 1].mean())  # tok_end is inclusive
    return out["A"], out["B"]

def boot_ci(x: pd.Series | np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def mcnemar_p(n10: int, n01: int) -> float:
    # exact, two-sided
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)

def paired_test(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: str = "contains_alias", n_boot: int = 10_000, seed: int = 0) -> dict[str, Any]:
    common = df_a.index.intersection(df_b.index)
    va = df_a.loc[common, metric].astype(float).to_numpy()
    vb = df_b.loc[common, metric].astype(float).to_numpy()
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    binary = set(np.unique(va)).issubset({0.0, 1.0}) and set(np.unique(vb)).issubset({0.0, 1.0})
    if binary:
        n10 = int(((va == 1) & (vb == 0)).sum())
        n01 = int(((va == 0) & (vb == 1)).sum())
        p = mcnemar_p(n10, n01)
    else:
        n10, n01, p = 0, 0, float("nan")
    return {"n": int(len(common)), "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
            "diff_a_minus_b": float(diff.mean()), "ci95_low": float(ci_lo), "ci95_high": float(ci_hi),
            "one_sided_95_lb": float(np.percentile(boot_means, 5.0)), "a_only_wins": n10, "b_only_wins": n01,
            "mcnemar_p": p}

def paired_boot(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray, n_boot: int = 20_000, seed: int = 0) -> dict[str, Any]:
    # a and b aligned per question, difference in points
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1) * 100
    return {"diff": 100 * d.mean(), "ci90": np.percentile(m, [5, 95]), "ci95": np.percentile(m, [2.5, 97.5])}

def tost(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray, margin: float = 3.0, n_boot: int = 20_000, seed: int = 0) -> dict[str, Any]:
    # non-inferior: 90% CI above -margin, equivalent: inside +-margin
    r = paired_boot(a, b, n_boot=n_boot, seed=seed)
    lo, hi = r["ci90"]
    return {"diff": r["diff"], "ci90_low": float(lo), "ci90_high": float(hi), "noninferior": bool(lo > -margin), "equivalent": bool(lo > -margin and hi < margin)}

def cochran_q(results: dict[str, pd.DataFrame], keys: list[str], metric: str = "contains_alias") -> tuple[float, float, int]:
    common = None
    for k in keys:
        common = results[k].index if common is None else common.intersection(results[k].index)
    X = np.stack([results[k].loc[common, metric].astype(float).to_numpy() for k in keys], 1)
    k = X.shape[1]
    C, R, N = X.sum(0), X.sum(1), X.sum()
    den = k * N - (R ** 2).sum()
    if den == 0:
        return 0.0, 1.0, len(common)
    Q = (k - 1) * (k * (C ** 2).sum() - N ** 2) / den
    return float(Q), float(chi2.sf(Q, k - 1)), len(common)

def matched_budget(ours_df: pd.DataFrame, full_df: pd.DataFrame) -> float:
    # rounded up to a whole percent
    pre_pct = 100.0 * float(ours_df["kv_pre_y1_mb"].mean()) / float(full_df["kv_pre_y1_mb"].mean())
    return float(np.ceil(pre_pct - 1e-6)) / 100.0

def summary_table(results: dict[str, pd.DataFrame], full_key: str = "Full KV") -> pd.DataFrame:
    rows = []
    for k, d in results.items():
        lo, hi = boot_ci(d["contains_alias"])
        rows.append({"method": k, "n": len(d), "acc": d["contains_alias"].mean(), "acc_lo": lo, "acc_hi": hi,
                     "EM": d["em"].mean(), "F1": d["f1"].mean(), "A_kept": d["a_kept"].mean(), "B_kept": d["b_kept"].mean(),
                     "pre_y1_mb": d["kv_pre_y1_mb"].mean(), "delta_vram_mb": d["delta_peak_vram_mb"].max(),
                     "ms_tok": 1000 * d["decode_s_per_token"].mean()})
    table = pd.DataFrame(rows).set_index("method")
    if full_key in results:
        table["pre_y1_pct"] = 100 * table["pre_y1_mb"] / results[full_key]["kv_pre_y1_mb"].mean()
    return table

if __name__ == "__main__":
    # small self-check on made-up answers
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"contains_alias": rng.random(400) < 0.57}, index=[f"q{i}" for i in range(400)])
    b = pd.DataFrame({"contains_alias": rng.random(400) < 0.47}, index=a.index)
    r = paired_test(a, b)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print("tost:", tost(a["contains_alias"], b["contains_alias"]))
    print("score:", score_hold("The Sacramento Kings", "Sacramento Kings"))
