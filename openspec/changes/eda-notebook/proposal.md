# Proposal

## Why

The Avito take-home assignment requires extracting each buyer's maximum acceptable price, as a verbatim string, from ~23k Russian negotiation dialogs, scored by per-vertical macro-F1 on exact character match. Prior profiling showed the decisive difficulty is price-vs-NONE discrimination (41.7% of NONE dialogs contain buyer digits; a naive regex hits F1 0.08 on Services) and max-vs-last selection (~33% of priced dialogs contain multiple numbers). Before choosing a modeling approach, a working EDA notebook must establish these facts and provide a reusable scoring harness on `val.csv`.

## What Changes

- Add a single working EDA Jupyter notebook (`eda.ipynb` at repo root) covering: data loading and shape; class balance per vertical; dialog anatomy (message/turn counts, text lengths); target writing-style taxonomy (bare / num+unit / word / range); trap dialogs (NONE dialogs containing digits) with an interactive sampler; max-vs-last analysis; placeholder-noise inventory; and a baseline scoreboard (all-NONE and regex-max) on `val.csv`.
- Embed a reusable `score(df, pred_fn)` function implementing the exact Stepik metric (per-vertical F1 on character-exact match, NONE-NONE neutral, macro average), kept in one clearly marked cell so it can later be extracted into a script.
- Include interactive helper cells: `sample_trap_dialog(vertical, seed)` and a dialog inspector by `chat_id`.
- No pipeline, model, or `answer.csv` generation in this change; that is future work informed by the EDA.

## Capabilities

### New Capabilities

- `eda-notebook`: A working EDA notebook and its embedded metric scorer that characterize the Avito price-extraction dataset and benchmark baseline predictions against the official scoring metric.

### Modified Capabilities

(None; the project has no existing specs.)

## Impact

- New file `eda.ipynb` at repo root; no changes to existing code, data, or the `openspec/` project configuration.
- Depends only on already-extracted data in `data/` (from `Данные_для_кандидатов.zip`) and standard Python libraries already present (pandas, matplotlib); no new dependencies or installs.