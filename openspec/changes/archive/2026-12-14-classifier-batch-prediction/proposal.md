# Proposal

## Why

The pipeline can train, tune the single global threshold, and evaluate the validation split, but it cannot score `test.csv` or any new unlabeled dialogs. The required Stepik deliverable `answer.csv` has no code path, and the fitted state that produces the shipped predictions (final GBM, both TF-IDF/logistic helpers, priors, style table, frozen threshold) is discarded at the end of every `classifier.py` run. The fine-tuned encoder already has a checkpoint and a live scoring path in `bert_span_scorer.py`, so the missing piece is a self-contained artifact bundle and a batch prediction entry point that uses the encoder live rather than requiring a precomputed score table.

## What Changes

- Add `--save-artifacts <dir>` to the `classifier.py` train-only flow. When set, the run selects the frozen threshold on out-of-fold train predictions as before, fits the final 34-column GBM and the two full-fit TF-IDF/logistic helpers on train without reading validation, and writes a self-contained bundle at `artifacts/<name>/` containing `manifest.json`, `classifier.joblib`, and `encoder.pt`.
- Add a root-level `predict.py` that loads one artifact bundle, validates the manifest against the bundle and the rebuilt candidate vocabulary, builds candidates and the 31 hand-crafted features without requiring a `target` column, adds the saved stage-2 TF-IDF scores and the live fine-tuned encoder score, applies the frozen threshold and existing surface reconciliation, and writes `answer.csv` with header `chat_id,target_price`, one row per input `chat_id`, quoted fields where needed, and `NONE` for dialogs with no candidates.
- Factor reusable in-memory encoder scoring in `bert_span_scorer.py` so `predict.py` can score a DataFrame with the saved `SpanScorer` on CUDA when available and CPU otherwise, without writing an intermediate score table. `classifier.py` keeps its sklearn-only, CPU, torch-free training path.
- Use the self-contained bundle as the prediction boundary: `predict.py` takes only `--input`, `--output`, and `--artifacts` (plus an optional device override). The encoder is required for the 34-column bundle; a missing checkpoint fails loudly rather than silently falling back to the classic 33-column stack. A classic fallback artifact and a live request service are out of scope.
- Keep the candidate grammar, feature list, single global threshold protocol, official metric, verbatim span output, and once-per-config validation protocol unchanged. The prediction path reads no validation or test labels and does not re-evaluate the official metric.

## Capabilities

### New Capabilities
- `price-prediction`: self-contained prediction artifact bundle, label-free batch prediction with a live fine-tuned encoder, and the `answer.csv` output contract for `test.csv` and other unlabeled splits.

### Modified Capabilities
<!-- none: existing candidate-classification requirements are unchanged; the new prediction behavior is captured under price-prediction -->

## Impact

- **Code**: `classifier.py` gains artifact saving and full-fit export; `bert_span_scorer.py` gains a reusable in-memory scoring helper; new root-level `predict.py`; `.gitignore` may cover `artifacts/`; no change to `candidate_recall.py`.
- **Dependencies**: reuses installed scikit-learn/joblib, pandas/numpy, and torch/transformers for live encoder scoring. `classifier.py` must remain importable and runnable without torch. `predict.py` may import `bert_span_scorer.py` and torch lazily.
- **Artifacts**: `artifacts/<name>/` holds `manifest.json` (feature order, encoder name, threshold, vocabulary, schema and library versions), `classifier.joblib` (GBM, TF-IDF vectorizers and logistic heads, priors, style table), and `encoder.pt` (112 MB `rubert-tiny2` checkpoint). Regeneration command is documented; fresh checkouts do not contain the bundle.
- **Data**: `data/` remains read-only. `test.csv` has 3,349 dialogs and no `target`; predicted output is `answer.csv` in the task's CSV format.
- **Verification**: batch selfchecks include candidate-less dialog to `NONE`, comma price quoting, schema validation, and a sample live-encoder parity check against `scores/tiny2_val.csv` without spending a new validation configuration.
