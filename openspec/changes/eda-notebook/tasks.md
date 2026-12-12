# Tasks

## 1. Scaffold

- [x] 1.1 Create `eda.ipynb` at repo root using the jupyter-notebook skill (template / `new_notebook.py`) with section headings matching design.md structure; verify the file exists and opens with `jupyter nbconvert --to script` or `nbformat.read` without error.

## 2. Reusable harness

- [x] 2.1 Add the data-loading cell: read all three CSVs with `chat_id` as string, parse `payload` via `json.loads`, print per-split row counts (19876 / 3621 / 3349) and per-vertical counts; verify counts match `wc -l`-style checks on the CSVs.
- [x] 2.2 Implement `score(df, pred_fn)` in the marked harness cell per the Stepik metric (per-vertical P/T/C, NONE-NONE neutral, macro-F1); add a test cell feeding the five-row worked example from `task.txt` and verify the assertion Goods F1 = 1/3 passes.
- [x] 2.3 Implement helpers `sample_trap_dialog(vertical, seed)` and `show_dialog(chat_id, split)`; verify each prints a real dialog from the data with side labels and digit markers in buyer messages.

## 3. Analysis sections

- [x] 3.1 Class-balance section: price-rate-per-vertical bar chart (matplotlib) plus per-vertical rate table; verify rendered values match profiling (≈ 0.49 / 0.39 / 0.29 / 0.13).
- [x] 3.2 Dialog-anatomy section: histograms of messages-per-dialog and buyer-turns per vertical, text-length distribution with median/p95/max; verify medians match profiling (≈ 4 messages, ≈ 26 chars).
- [x] 3.3 Target-taxonomy section: classifier for bare / num+unit / word-only / range, count table, verbatim example table including typos; verify counts on train priced targets match ≈ 4736 / 1960 / 77 / 5.
- [x] 3.4 Trap-dialog section: report share of NONE dialogs with buyer digits and render sampled trap dialogs; verify reported share ≈ 0.42 and that samples come from `sample_trap_dialog`.
- [x] 3.5 Max-vs-last section: distinct-number-count distribution for priced dialogs plus annotated example dialogs where the target is not the last buyer number; verify ≈ 66% single-number and ≈ 17% digits-after-target figures reproduce.
- [x] 3.6 Noise-inventory section: placeholder-token frequency table over train messages; verify `<PERSON_NAME-#0>` appears with count ≈ 2021.

## 4. Baselines and close-out

- [x] 4.1 Score all-NONE and regex-max baselines on `val.csv` with `score`; verify the table prints per-vertical P/T/C/F1 and macro-F1 ≈ 0.38 for the regex rule, with no reads of `test.csv` targets.
- [x] 4.2 Restart-and-run-all check: execute the whole notebook in a clean kernel (`jupyter nbconvert --execute` or Restart & Run All); verify zero errors and that the final saved notebook contains all outputs.