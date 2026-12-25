# Deferred eviction (second stage): notes and decisions

Choices in the `hold_*.py` and `focal_*.py` scripts that the report must state. The first stage measured which evidence query-aware compression loses. The second stage tests whether a few layers that wait for the first answer token `y1` before they evict keep that evidence.

The experiments were run in Colab notebooks. The scripts are the core code of those notebooks, rewritten for this repository, and the checks below compare the two. The rewritten scripts were not run on a GPU with the full models.

## Scripts

- `hold_press.py`: `HoldPress`, the press behind Full KV, s_last, SnapKV, DeferKV, the band methods and FocalKV
- `hold_generation.py`: prefill, the first decoding step with the hooks on, then plain greedy decoding. Memory and time.
- `hold_splits.py`: the HotpotQA question sets of the second stage
- `hold_calibration.py`: choice of the deferred layers without gold answers
- `hold_stats.py`: answer scores, A/B retention and the paired tests
- `run_hold.py`: answers one HotpotQA question set with one method
- `focal_tasks.py`: LongBench and RULER prompts, the calibration family of each task and the official scores
- `focal_presses.py`: every method of the long-context evaluation, for a budget in tokens
- `focal_calibration.py`: the focal layers of every task family
- `run_focalkv.py`: answers LongBench or RULER, one row per prompt
- `focal_analysis.py`: scores per task and the paired comparisons between methods
- `longbench/`: the official LongBench files (THUDM/LongBench, commit 2e00731), unchanged

## Run HotpotQA (Colab, A100 or L4)

```bash
pip install -q -r requirements.txt
python scripts/hold_splits.py --model Qwen/Qwen3-8B        # writes data/hotpotqa/hold_splits.csv
python scripts/hold_calibration.py --model Qwen/Qwen3-8B   # writes results/hold/{model}/calibration_*.csv
python scripts/run_hold.py --method full --split fresh
python scripts/run_hold.py --method s_last --split fresh
python scripts/run_hold.py --method snapkv --split fresh
python scripts/run_hold.py --method deferkv --split fresh
python scripts/run_hold.py --method band --layers 18-23 --split fresh
python scripts/run_hold.py --method band --layers 19,20,22 --pool 0.2 --split fresh      # keeps 20% of the prompt until y1
python scripts/run_hold.py --method nodefer --layers 18-23 --split fresh                 # same layers, no deferral
python scripts/run_hold.py --method band --layers 0-35 --y1-layers 18-23 --split place   # y1 query only in 18-23
python scripts/run_hold.py --method s_last --budget 0.12 --split fresh                   # matched-peak baseline
```

`--limit N` answers the first N questions and writes to `results/hold_limitN/`. Questions already in the file are skipped, so a stopped run can be started again. `run_focalkv.py` works the same way and writes its test runs to `results/raw/focalkv_limitN/`.

## Run FocalKV (Colab, A100 80GB)

```bash
python scripts/focal_calibration.py --model Qwen/Qwen3-8B
python scripts/run_focalkv.py --model Qwen/Qwen3-8B --bench longbench --budget 512
python scripts/run_focalkv.py --model Qwen/Qwen3-8B --bench longbench --budget 512 --methods FocalKV-universal
python scripts/run_focalkv.py --model Qwen/Qwen3-8B --bench longbench --budget 128 --per-task 100 --matched
python scripts/run_focalkv.py --model Qwen/Qwen3-8B --bench longbench --budget 1024 --per-task 100 --matched
python scripts/run_focalkv.py --model Qwen/Qwen3-8B --bench ruler --budget 512
python scripts/focal_analysis.py                 # scores results/raw/focalkv/ and writes the tables
python scripts/focal_analysis.py --from-scores   # only the tables, from per_question.parquet
```

The same commands were used for Llama-3.1-8B, with all four ablations at a budget of 512. Mistral-7B was only calibrated. `focal_calibration.py --families Code_B512 Mixed_B512` calibrates only those families and leaves the saved results of the others as they are.

## Decisions: HotpotQA

1. **Whole prompt prefilled.** `y1` comes from the prefill logits, so it is the same for every method. `run_kvpress.py` holds the last prompt token back, `run_hold.py` does not.
2. **Two eviction times.** The layers outside the band are pruned at prefill. The band layers are pruned when `y1` is fed. From the second answer token on, every layer has the same budget and the hooks are removed.
3. **Band score.** `0.5 * window score + 0.5 * attention of y1`. The window score is the mean attention of the last 31 prompt tokens. DeferKV defers every layer and weights the window queries by `0.9^d`, with `d` the distance from `y1`. Its score is `(Z * window score + attention of y1) / (Z + 1)`, where `Z` is the sum of the weights.
4. **Last 64 prompt tokens.** They are always kept and count toward the budget, as in the SnapKV runs of the first stage. At most `n_kept - 1` of them are protected, so at least one token is chosen by its score.
5. **Smoothing.** Scores go through average pooling of size 5 and are averaged over the query heads of a KV head, the SnapKV defaults of kvpress.
6. **Memory.** `kv_pre_y1_mb` is the size of all keys and values after prefill, `kv_post_y1_mb` the size after the first decoding step. A matched-peak baseline gets the budget that gives it the `kv_pre_y1_mb` of the deferred method, rounded up to a whole percent (`hold_stats.matched_budget`).
7. **Question sets.** `held` has 300 bridge questions and `place` is its first 200, on which the band position was chosen. `fresh` has 400 other questions for the pre-registered confirmation, and no choice was made on them. `calib` has the first 500 questions of the calibration pool, and its gold answers are never used.
8. **How the sets were drawn.** The bridge questions without yes/no answers are sorted by `id`, the first 169 are set aside and the rest is shuffled with seed 42. The first 800 give `held` and `fresh`, the rest is the calibration pool. Only questions whose answer is in exactly one supporting paragraph are used. If fewer than 400 are left for `fresh`, it is filled up with bridge questions that no earlier step used (seed 1234). The script prints how many.
9. **Overlap with the first stage.** The 169 ids set aside are not the 169 questions of the clean set, because the notebooks ran without this repository. 14 clean questions are in `fresh` and 7 in `held`. For the same reason `answer_aliases.csv` was not read, and `run_hold.py` does not read it either.
10. **Calibration.** The model answers a prompt with the full cache, and a layer set is scored by the log-probability of that same answer (first 12 tokens) when only those layers are deferred. The questions are written by the model itself about one HotpotQA paragraph. Prompts that gain less than 0.05 nats from deferring all layers are left out, and the rest is split into a search half and a validation half. The search is a beam of width 3 over the 16 best single layers, for 1 to 12 layers, followed by swaps, two random restarts and an exhaustive check over the 8 best layers. The reported set is the smallest one that closes at least 70% of the gap on the validation half (layers 19, 20 and 22 for Qwen3-8B).

## Decisions: FocalKV

1. **Pool.** A focal layer holds `max(0.2 * n, 2 * B)` prompt tokens until `y1` (`pool_min=2`). The HotpotQA runs used `max(0.2 * n, B)` (`pool_min=1`). At their 10% budget both rules give the same pool.
2. **Focal layers per family.** The layers are chosen once per task family with the objective above, on prompts of about the length and budget at which they are used. None of these prompts is in LongBench or RULER. Long QA has one set per budget. The other families were calibrated at 512 tokens and use that set at every budget.
3. **When no layer is chosen.** A family gets focal layers only if deferring all layers raises the log-probability (95% lower bound above 0), the full cache is better than s_last by the same test, and at least 8 prompts gain 0.05 nats. For Qwen3-8B the summarization family did not pass, so FocalKV equals s_last there, is not run, and those tasks are not in its rows.
4. **Search.** At most 192 prompts, the ones with the largest gains, are split into two halves. The beam search is the one above without the swaps, restarts and exhaustive check. If no set closes 70% of the gap on the validation half, the best one is taken.
5. **Baselines.** All prefill-time baselines keep the last 64 prompt tokens. PyramidKV protects at most half of a layer's budget, because its deep layers keep few tokens. DeferKV uses decay 0.7 and keeps the last 32 tokens. AdaKV only masks tokens in kvpress, so it saves no memory.
6. **Matched memory.** `s_last-matched` and `SnapKV-matched` get, per task, the budget that gives them the mean KV memory FocalKV holds before `y1`.
7. **LongBench prompts.** As in the official `pred.py`, prompts are cut in the middle to 30,000 tokens, and the few-shot and code tasks are not wrapped in the chat template. RULER uses 50 prompts per task from `simonjegou/ruler`, chosen with seed 42.
8. **Code score.** LongBench's code metric depends on the string matcher that `fuzzywuzzy` finds. All runs were scored with Python's `difflib`, so `python-Levenshtein` must not be installed. `focal_analysis.py` stops if it is.
9. **Paired differences.** A difference is the mean over tasks of the per-task mean difference, in points. The 95% interval comes from 10,000 bootstrap resamples of the prompts within each task. `sig` is `+` or `-` when the interval excludes zero.

The calibration prompts of each family:

| family | prompts |
|---|---|
| `QA_short` | 480 HotpotQA contexts with a self-written question, budget 10% |
| `QA_long` | 480 HotpotQA train contexts padded to about 10.9K tokens, self-written question, calibrated at 512, 128 and 1024 tokens |
| `Code` | 288 files of the LCC train splits cut at a random line, 2.2K tokens |
| `Retrieval` | 288 synthetic lists of routing records, 8K tokens, asking for one or two keys |
| `Summarization` | 288 GovReport train reports cut to 7.7K tokens |
| `Mixed` | 48 prompts each of `QA_long`, `Code` and `Retrieval` |

## Checks

1. `python tests/test_hold_equivalence.py path/to/sparseholdkv_qwen3_final.ipynb` runs the notebook cells and the `hold_*.py` scripts side by side on small random models on the CPU. Kept tokens, cache lengths, generated tokens, the calibration, the statistics and the question sets (on made-up data) are identical. `summary_table` is not compared, and `matched_budget` is only checked against the rule in cell W16.
2. `tests/test_focal_equivalence.py`, with the two LongBench/RULER notebooks and the calibration notebook as arguments, does the same for the `focal_*.py` scripts: every method, the calibration, the prompts, the scores and the matched budgets are identical.
3. `python tests/check_hold_splits.py held.parquet fresh.parquet` rebuilds the question sets from HotpotQA and compares the ids with two saved runs. It needs internet.
4. `python tests/check_saved_runs.py results/hold/qwen` recomputes the prompt length, cache size, kept share and scores of five saved Qwen3-8B runs. All 2,000 rows agree. Which tokens were kept needs the model and is not checked.
5. `python tests/check_focal_runs.py Qwen/Qwen3-8B` rebuilds the prompts of all saved Qwen3-8B long-context runs and compares prompt length, answers, focal layers, budgets and KV memory. All 103,260 rows agree. The Llama runs were not checked this way.
6. `focal_analysis.py` gives the scores the notebooks reported for all 1,168 task and method pairs.

## Files

`results/hold/{qwen,llama,mistral}/{split}__{method}.parquet` are the saved notebook runs that the report uses, one row per question. The splits are `held`, `fresh` and `squad_singlehop`. `run_hold.py` writes the same columns to `results/hold/{model}/{split}/{method}.parquet`:

- `method`, `gold`, `answer`, `em`, `f1`, `contains`, `contains_alias`, `prompt_tokens`, `new_tokens`, `truncated`: as in `results/README.md`, plus the exact match `em`
- `a_kept`, `b_kept`: kept share of paragraph A and of paragraph B
- `prompt_kept_fraction`: share of the prompt that is kept in the end
- `kv_pre_y1_mb`, `kv_post_y1_mb`: cache size before and after the first decoding step
- `peak_mem_mb`, `peak_mem_gb`, `delta_peak_vram_mb`: peak GPU memory
- `prefill_s`, `first_decode_s`, `decode_s_per_token`, `total_s`: time in seconds

`results/focalkv/` holds the long-context results:

- `focal_layers_{model}.json`: the focal layers of every family, read by `run_focalkv.py`
- `calibration_gates_{model}.csv`, `calibration_curves_{model}.csv`, `layer_gains_{model}.csv`: the numbers behind that choice
- `per_question.parquet`: official score (0 to 1), KV memory and peak memory of every prompt and method
- `scores_by_task.csv`: mean score and memory per model, benchmark, budget, method and task
- `paired_macro.csv`, `paired_per_task.csv`: paired differences between two methods, over all tasks and per task

The raw answers are in `results/raw/focalkv/{model}/{bench}_{task}_B{budget}__{method}.parquet` (about 110 MB, not in git). They are the Colab runs with the columns of `run_focalkv.py`.

`report/make_figures.py` and `report/make_tables.py` build the figures, the table bodies in `report/tables/` and the statistics quoted in the text from `results/` and `data/`.

## Only in the notebooks

- earlier calibration attempts (KL-divergence band, self-answer) and the first task-adaptive version
- TOVA-style scoring outside the band, and deferral over several answer tokens
- LongBench at a 2% budget, the padded 16K HotpotQA prompts, the latency table, and the loaders for 2WikiMultihopQA, MuSiQue and SQuAD
- the split-half stability and attention-shift diagnostics of the FocalKV calibration
- pilot runs with Qwen2.5-7B and Qwen3-14B
