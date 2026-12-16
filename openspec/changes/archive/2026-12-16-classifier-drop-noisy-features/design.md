# Design

## Context

See `proposal.md - Why`. The current `features.py` registry emits 31 label-free hand-crafted columns, 2 stage-2 fitted columns (`context_score`, `dialog_prior`), and 1 external encoder column: 34 ordered columns on the default path and 33 on the classic path across 11 blocks. The shipped tiny2 OOF baseline at fixed threshold `0.260626` is `0.8236` macro-F1 (`Goods 0.8919`, `Transport 0.8934`, `Realty 0.8390`, `Services 0.6701`).

The train-only audit measured these removals: `-is_phone` mean fixed macro delta `+0.0001`, `-excl_delivery` `+0.0002`, `-deal_candidate_flags` `+0.0009` with all four seeds positive, and combined removals within `+0.0008` to `+0.0000` on the four seed settings. Fixing `seller_accept` word boundaries changed 3,477 candidate rows (`4,704 -> 1,227` triggers) with mean fixed delta `+0.0006`; fixing `seller_reject` changed 290 rows with mean fixed delta `+0.0005`. No variant cleared the `+0.005` improvement gate, and all paired-bootstrap intervals included zero.

The tiny2 validation result `0.8169` is spent for the 34-column configuration. It is not a validation result for the pruned 29-column configuration, and this change does not run validation. Presentation notebooks and `predict.py` carry hardcoded 34/33-column expectations and must be updated before the change is considered complete.

## Goals / Non-Goals

**Goals:**

- Remove the five dead or noisy feature columns and the `deal_candidate_flags` block, preserving the relative order of all surviving columns.
- Remove the obsolete phone guard from numeric normalization so long numeric prices remain numeric.
- Make seller acceptance and rejection matching word-aware without losing inflected stem matching.
- Keep the OOF non-inferiority check, artifact rebuild, and report updates gated on measured results.
- Keep the change self-consistent across code, selfchecks, manifests, specs, notebooks, and local bundles.

**Non-Goals:**

- No new features, text providers, encoders, model hyperparameters, listwise reranker, or dependency changes.
- No change to candidate generation, span surface, threshold selection protocol, answer selection, or style reconciliation.
- No validation run, no per-vertical threshold, and no claim that old validation `0.8169` applies to the new 29-column bundle.
- No deletion of `artifacts/tiny2-34`, existing score tables, or encoder checkpoints; they stay available for rollback and historical comparison.

## Decisions

### 1. Remove exactly five columns and one block

The removal set comes from the audit's dead/noisy findings:

- `numeric_shape`: remove `is_phone`, leaving `value_log10`, `log_gap_prior`, `in_prior_range`, `is_word_only`, `has_mult`, `roundness`, `n_digits` (7 columns).
- `lexical_frames`: remove `excl_delivery`, leaving `offer_frame`, `quantity_trap`, `excl_discount`, `excl_tradein`, `interrogative` (5 columns).
- `seller_reaction`: remove `seller_counter`, leaving `seller_echo`, `seller_reject`, `seller_accept` (3 columns).
- `dialog_deal_state`: keep `no_buyer_ack` (1 column).
- `deal_span`: keep `value_in_question`, `dimension_adjacent`, `time_slot`, `model_number` (4 columns).
- `deal_candidate_flags`: remove the block and both columns `ends_in_hesitation` and `third_party_quote`.
- `dialog_rank`: keep 4 columns; `cross_candidate_flags`: keep 2 columns; stage-2 providers: keep `context_score`, `dialog_prior`; external encoder block: keep `encoder_score`.

The resulting registry has 10 blocks, 26 label-free columns, 29 default columns, and 28 classic columns. `BASE_FEATURES`, `DEAL_FEATURES`, `FEATURES`, `DEFAULT_BLOCKS`, and the selfcheck width assertions are updated together. Surviving columns keep their existing relative order; no replacement features are added.

### 2. Remove phone logic from numeric normalization, not only the feature column

`_looks_like_phone` is dead because all input phone numbers are replaced by `<PHONE-#...>` placeholders. Keeping the guard would still mark real `7500000`-style prices as unparseable and leave `value_log10`, `log_gap_prior`, and prior-range features missing for them. The change removes `_looks_like_phone` and shrinks `normalize_value` from `(value, is_phone, is_word_only, has_multiplier)` to `(value, is_word_only, has_multiplier)`. Call sites in `features.py` and selfchecks are updated; external callers that only read index `[0]` in `classifier.py` keep working but are checked.

Alternative considered: keep the tuple signature and return `False` for phone. That leaves dead phone semantics in every caller and a misleading selfcheck fixture. Removing the field is cleaner and forces all call sites to be inspected.

### 3. Word-aware seller reaction matching

`_build_seller_reaction` currently uses `any(w in stext for w in ...)` for both acceptance and rejection. `features.py` already has `ACCEPT_PATTERNS` and `_has_accept`, which enforce word boundaries for short entries (`ок`, `давай` etc.) while allowing longer stems to match inflections. Reuse `_has_accept(stext)` for `seller_accept`.

For `seller_reject`, define `REJECT_PATTERNS` with the same boundary rule: escaped word, leading `(?<![\w])`, and trailing `(?![\w])` only when `len(word) <= 3`. `нет` therefore requires whole-word boundaries, while `дорого` still matches `дороговато`, `снизь` matches `снизьте`, and `не отдам` matches the phrase. Selfchecks cover `Пока нет` (`seller_accept = 0`), `быстрый интернет` (`seller_reject = 0`), and positive whole-token cases.

Alternative considered: matching only exact whole tokens for every vocabulary entry. That would miss common inflected seller responses such as `снизьте` and `согласен`, which the existing stem pattern intentionally captures.

### 4. Remove dead deal-closure plumbing and helpers

Removing `deal_candidate_flags` makes `hesitation` and `accept_suffix` unused in `_DialogState` and `dialog_deal_structure`. Keep `dialog_deal_structure` only for `no_buyer_ack`, which still needs `_seller_numeric_values` and `_accept_after` / `_has_accept`. Remove `HESITATION_WORDS`, `RETOLD_WORDS`, `_build_deal_candidate_flags`, the block spec, and the `_DialogState` fields that only served the removed flags.

Remove `seller_counter` logic, its `buyer_vals`/counter scan, `_buyer_digit_values`, and `EXCL_DELIVERY` / its selfcheck fixture. Existing selfcheck fixtures that assert `ends_in_hesitation` or `third_party_quote` values are rewritten to assert the surviving deal-closure behavior and the new block list.

### 5. OOF non-inferiority protocol

The 29-column variant is measured on train-only OOF with the same dialog-grouped 5-fold splits and GBM settings:

- Baseline reproduction: 34 columns, threshold `0.260626`, official OOF macro `0.8236`, verticals `0.8919 / 0.8934 / 0.8390 / 0.6701`.
- Primary check: 29-column fixed-threshold `0.260626` official macro delta compared with baseline. Non-inferiority bar: macro delta `>= -0.003` and no vertical drop `> 0.005`.
- Secondary diagnostic: 29-column own selected threshold macro and threshold value; the threshold may move after feature distribution changes, so both fixed and own numbers are recorded.
- Stability: four GBM seeds `42`, `20261213`, `20261214`, `20261215`, paired bootstrap over dialogs (2,000 resamples, seed `20261215`, fixed threshold) for macro delta.
- Stop point: if the non-inferiority bar fails or a vertical drops more than `0.005`, record the measured result and do not rebuild `artifacts/tiny2-29` or refresh `answer.csv`; revert the code change if the failure is attributable to the pruning.
- Gate waiver recorded after measurement: the pruned variant measured a `0.0051` Services drop (0.0001 above the bar) with macro delta `+0.00039`. The user reviewed the result and explicitly accepted this waiver; the non-inferiority macro bar remains satisfied and the implementation proceeds with the waiver documented in `measurements.md`.
- No validation run is permitted by this change.

Alternative considered: use the old `+0.005` improvement gate. This cleanup is not expected to improve the metric, only remove noise and dead semantics; a non-inferiority bar is the honest criterion while still protecting against regression.

### 6. Artifact and report migration

If the gate passes, rebuild the tiny2 classifier bundle from the existing train score table and checkpoint using `--train-only --save-artifacts artifacts/tiny2-29`. The bundle manifest records 29 features and 10 blocks. `artifacts/tiny2-34` stays untouched for rollback and historical comparison. `predict.py` manifest validation must reject the old 34-column bundle with the existing mismatch error.

The report notebooks currently hardcode 34 columns, 11 blocks, the removed feature examples, and `artifacts/tiny2-34`. Update `notebooks/_common.py` to the new bundle path and update `00_overview.ipynb`, `03_features.ipynb`, `04_bert_models.ipynb`, and `05_pipeline.ipynb` so they show 29 columns / 10 blocks, the surviving examples, and no removed feature references. Re-execute affected notebooks to verify zero errors and deterministic output. Update `architecture.md` and the current-state header in `HANDOFF.md` with the new counts, bundle path, OOF result, and the fact that validation was not run and old `0.8169` is historical for the 34-column configuration.

Regenerate `answer.csv` with the rebuilt `artifacts/tiny2-29` bundle and verify 3,349 rows plus schema invariants. Do not present the new bundle as having a validation score.

## Risks / Trade-offs

- [A removed feature contributes through interactions despite weak univariate signal] -> Run the 29-column OOF non-inferiority check with fixed threshold, four seeds, bootstrap, and per-vertical limits before rebuilding artifacts.
- [Removing the phone guard changes 28 numeric-shape rows] -> Include the behavioral selfcheck on `7500000` and assert finite numeric features; check OOF delta against baseline and revert if it fails the gate.
- [Word-boundary matching shifts the threshold and changes GBM calibration] -> Select the new threshold on OOF only, record fixed-threshold and own-threshold results separately, and keep the single global threshold rule.
- [Old bundles and notebooks fail after width changes] -> Registry-driven manifest validation rejects old bundles explicitly; update `notebooks/_common.py`, hardcoded notebook counts/examples, docs, and selfchecks in the same change.
- [Notebook edits break because removed features are referenced in trigger examples and hardcoded lists] -> Update all affected notebook cells and execute the affected notebooks end to end with zero errors.
- [Accidentally spending validation budget] -> Every training command uses `--train-only`; no task invokes `classifier.py` without it, and the old `0.8169` is documented as historical only.

## Migration Plan

1. Update `features.py` feature lists, block registry, numeric normalization signature, word-aware seller reaction matching, dead helper removal, and selfchecks; run `python3 features.py` and `python3 classifier.py --train-only --skip-selfcheck` to reproduce the 34-column baseline before judging the pruned variant.
2. Measure the pruned 29-column OOF variant on train only; record fixed threshold, own threshold, per-vertical F1s, four-seed deltas, and paired bootstrap in `measurements.md` for this change.
3. Apply the non-inferiority gate. On failure, record the negative result, revert the pruned code changes, and verify the 34-column baseline still reproduces; leave artifacts and notebooks untouched. On success, keep the code changes and proceed.
4. On success, rebuild `artifacts/tiny2-29` from the existing score table and checkpoint with `--train-only`, verify `predict.py --selfcheck`, manifest validation, and batch prediction schema; then update docs and notebooks and regenerate `answer.csv`.
5. Rollback is restoring the old 34-column `features.py` code and using `artifacts/tiny2-34`; no score tables, BERT checkpoints, or validation results need to be rebuilt.
