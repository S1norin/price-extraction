# Proposal

## Why

The train-only OOF feature audit showed that five classifier features are dead or noise and that seller-reaction vocabularies still match inside unrelated words. `is_phone` is obsolete because phones are replaced by `<PHONE-#...>` placeholders, and its guard misclassifies real 7-8 million prices as phones. `excl_delivery` and `seller_counter` have near-zero discrimination, while removing `ends_in_hesitation` and `third_party_quote` was consistently non-negative across four seeds. In addition, substring matching in `seller_accept` fired on 4,704 rows where word-boundary matching fires on 1,227 rows, with 3,477 false triggers caused by fragments such as `ок` inside `пока`.

Keeping noisy columns forces the GBM to waste capacity on unreliable cues and makes the feature report claim meanings that the data does not support. Removing them makes the feature contract smaller and honest, while the accepted cost is zero: the audit measured deltas within noise, with no variant clearing the `+0.005` improvement gate.

## What Changes

- **BREAKING** remove five feature columns from the classifier matrix:
  - `is_phone` (dead phone heuristic, phone numbers are placeholder-masked);
  - `excl_delivery` (near-zero discrimination);
  - `seller_counter` (near-zero discrimination);
  - `ends_in_hesitation` and `third_party_quote`, removing the whole `deal_candidate_flags` block.
- Remove the phone guard from numeric normalization so 7-8 million prices are no longer forced to missing numeric values; simplify `normalize_value` callers and selfchecks accordingly.
- Fix seller-reaction word matching: `seller_accept` uses the existing word-aware `_has_accept` / `ACCEPT_PATTERNS`, and `seller_reject` gets a matching word-aware pattern that still allows inflected long stems. This removes false triggers such as `ок` inside `пока` and `нет` inside longer words.
- Shrink the matrix contract: default encoder path `34 -> 29` columns, classic path `33 -> 28` columns, hand-crafted columns `31 -> 26`, registered blocks `11 -> 10`.
- Measure the pruned 29-column variant on train-only OOF against the shipped 34-column baseline using fixed threshold `0.260626`, own threshold, four seeds, per-vertical slices, and paired bootstrap. Do not run validation; the tiny2 validation result `0.8169` belongs to the old 34-column configuration and is not claimed for the new one.
- If the non-inferiority check passes, rebuild the tiny2 prediction bundle as `artifacts/tiny2-29` from the existing train score table and checkpoint, update the prediction notebook helper and feature report notebooks to the 10-block / 29-column contract, and refresh `answer.csv` with the rebuilt bundle. Keep `artifacts/tiny2-34` untouched for rollback.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: remove the obsolete/noisy feature requirements and the `deal_candidate_flags` block; require word-aware seller reaction matching; update the default/classic matrix widths and hand-crafted feature count from 34/33/31 to 29/28/26.
- `price-prediction`: update the bundle contract and classic fallback from 34/33 columns and 31 hand-crafted features to 29/28 columns and 26 hand-crafted features, and state that the new bundle is train-only scored with no new validation result.

## Impact

- `features.py`: remove the five columns, the `deal_candidate_flags` block, dead phone normalization branch, unused helper vocabularies/state, and update selfchecks and expected widths.
- `classifier.py`, `predict.py`: update feature-count messages, selfchecks, and any hardcoded 33/34-column expectations; training math, threshold protocol, selection, and reconciliation stay unchanged.
- `openspec/specs/candidate-classification/spec.md`, `openspec/specs/price-prediction/spec.md` and this change's delta specs.
- `notebooks/_common.py`, `notebooks/00_overview.ipynb`, `notebooks/03_features.ipynb`, `notebooks/05_pipeline.ipynb`, plus stale feature-width text in `architecture.md` and `HANDOFF.md`.
- Artifacts: new local bundle `artifacts/tiny2-29`; existing `artifacts/tiny2-34` remains as the historical rollback bundle. Existing score tables, encoder checkpoints, `candidate_recall.py`, and `bert_span_scorer.py` logic remain unchanged.
- No new dependencies, no validation run, no change to the official metric, answer selection, surface reconciliation, or the single global threshold protocol.
