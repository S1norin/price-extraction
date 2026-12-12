# Design

## Context

See proposal.md - Why. Data is already extracted to `data/` (train/val/test CSVs from `Данные_для_кандидатов.zip`). Environment has pandas 3.0.3 and matplotlib 3.11.1 installed, jupyter available; seaborn is NOT installed and per project rules nothing new may be installed. Profiling facts cited throughout the specs (trap rate ≈ 0.42, style counts, baseline macro-F1 ≈ 0.38) were verified against the actual data during exploration.

## Goals / Non-Goals

**Goals:**
- One notebook that runs top-to-bottom in a clean kernel and answers the modeling-shaping questions.
- A scorer faithful enough to be the ground truth for later experiments.
- Helper functions that remain useful after the EDA (sampler, inspector, scorer).

**Non-Goals:**
- No modeling, no `answer.csv`, no pipeline code, no package structure, no new dependencies.

## Decisions

1. **Single notebook at repo root (`eda.ipynb`), no modules.** It is a working EDA, not a deliverable. Alternative rejected: a `src/` package with scripts. Mitigation for extractability: the scorer, baselines, and helpers live in one clearly marked "Reusable harness" cell near the top so extraction to a script is a copy-paste.
2. **Plain matplotlib for charts, no seaborn.** seaborn is not installed and installing is forbidden by project rules. Charts are limited to the few places a number is the point (class balance, style taxonomy, distinct-number distribution, baseline scoreboard); everything else is rendered text and dialog cards. Alternative rejected: plotly (not installed either).
3. **Scorer implemented directly from the task text, verified against the worked example.** `score(df, pred_fn)` computes per-vertical P/T/C, treats NONE-NONE as neutral, and returns macro-F1. A test cell feeds it the five-row example table from `task.txt` and asserts Goods F1 = 1/3. This guards against metric misreading, the cheapest catastrophic error.
4. **Regex baseline is the one already prototyped** (candidate numbers with optional units in buyer messages, unit multipliers, max by normalized value, raw substring returned). Its role is an error-budget straw man, not a fallback; the notebook notes the open question of whether it becomes a pipeline fallback rather than resolving it.
5. **Interactive helpers as plain functions** (`sample_trap_dialog(vertical=None, seed=None)`, `show_dialog(chat_id, split)`) printing dialogs as side-marked text lines, with digit-bearing tokens in buyer messages wrapped in markers. Alternative rejected: rich HTML highlighting, adds fragility for a personal notebook.
6. **Notebook generation via the jupyter-notebook skill** (template plus `new_notebook.py`) rather than hand-writing JSON.

## Risks / Trade-offs

- [pandas 3.x API differences from older tutorials] → use only stable APIs (`read_csv(dtype={'chat_id': str})`, `json.loads`), verified during implementation.
- [Long dialogs (max 156 messages) make printed cards unreadable] → inspectors truncate with a message-count note; full text available on request.
- [Scorer subtle mismatch with Stepik's actual checker] → the worked-example test covers the documented cases; residual risk is accepted since Stepik's implementation is not observable.
- [Notebook drifts into non-runnable scratch state] → final cell-count check: full re-run in a clean kernel before done.