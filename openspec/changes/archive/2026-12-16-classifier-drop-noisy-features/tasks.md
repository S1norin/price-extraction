# Tasks

## 1. Prune Feature Builder

- [x] 1.1 Record the pre-change baseline before editing code with `python3 classifier.py --train-only --skip-selfcheck`; verify it reports 34 columns, threshold `0.260626`, OOF macro `0.8236`, and verticals `0.8919 / 0.8934 / 0.8390 / 0.6701`
- [x] 1.2 Remove `is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and `third_party_quote` from the feature constants and builders in `features.py`, remove the `deal_candidate_flags` block from `DEFAULT_BLOCKS`, and update `FEATURES`; verify `feat.expected_features(True)` has 29 columns, `feat.expected_features(False)` has 28, and `len(feat.DEFAULT_BLOCKS) == 10`
- [x] 1.3 Remove the dead `EXCL_DELIVERY`, `HESITATION_WORDS`, `RETOLD_WORDS`, `_build_deal_candidate_flags`, `seller_counter` scan, `_buyer_digit_values`, and unused `hesitation` / `accept_suffix` state in `features.py`; simplify `dialog_deal_structure` to return only `no_buyer_ack`; verify `rg` finds no references to removed names and `python3 -c "import features; features.selfcheck()"` passes after updating its fixtures
- [x] 1.4 Remove `_looks_like_phone` and the phone field from `normalize_value`, update all call sites and `classifier.py` selfchecks, and change `normalize_value` to return `(value, is_word_only, has_multiplier)`; verify `normalize_value("7500000")[0] == 7500000.0`, numeric-shape selfchecks pass, and a `<PHONE-#0>` dialog does not produce a phone feature
- [x] 1.5 Update hardcoded feature/block counts and error messages in `features.py`, `classifier.py`, and `predict.py` from 34/33/31/11 to 29/28/26/10; verify `python3 -c "import features; features.selfcheck()"` and `python3 predict.py --selfcheck` pass

## 2. Fix Seller Word Boundaries

- [x] 2.1 Add word-aware `REJECT_PATTERNS` in `features.py` using the same short-word boundary rule as `ACCEPT_PATTERNS`, switch `_build_seller_reaction` to `_has_accept(stext)` and `REJECT_PATTERNS`, and keep longer stems matching inflections; verify selfcheck cases cover `Пока нет` (`seller_accept = 0`), `быстрый интернет` (`seller_reject = 0`), and positive `Ок`, `согласен`, `дорого`, `не отдам`
- [x] 2.2 Add selfcheck assertions that the five removed columns are absent, the default/classic widths are 29/28, the block registry has 10 blocks and omits `deal_candidate_flags`, and `normalize_value("7500000")` is numeric; verify `python3 -c "import features; features.selfcheck()"` passes

## 3. Measure OOF Non-Inferiority

- [x] 3.1 Run the pruned 29-column classifier with `python3 classifier.py --train-only --skip-selfcheck` and record fixed-threshold `0.260626` macro, own threshold/macro, all four per-vertical F1s, four-seed deltas, and paired bootstrap over 2,000 dialog resamples in `openspec/changes/classifier-drop-noisy-features/measurements.md`; verify no validation split was read and the baseline reproduction task remains recorded
- [x] 3.2 Apply the non-inferiority gate: fixed-threshold macro delta must be `>= -0.003` and no vertical drop may exceed `0.005`; verify the recorded numbers pass. If they fail, record the failure, stop before rebuilding artifacts or notebooks, and revert the pruned code changes

## 4. Rebuild Bundle and Predictions

- [x] 4.1 With the gate passing, rebuild the tiny2 bundle from existing train scores and checkpoint with `python3 classifier.py --train-only --save-artifacts artifacts/tiny2-29`; verify its manifest has 29 ordered features, 10 blocks, the OOF-selected threshold, and that `artifacts/tiny2-34`, score tables, and checkpoints are unchanged
- [x] 4.2 Verify `python3 predict.py --selfcheck` passes, a 34-column `artifacts/tiny2-34` manifest is rejected with a mismatch error, and `python3 predict.py --input data/test.csv --output answer.csv --artifacts artifacts/tiny2-29 --device auto` produces 3,349 unique data rows with header `chat_id,target_price` and no empty target

## 5. Update Report and Documentation

- [x] 5.1 Update `notebooks/_common.py` to `artifacts/tiny2-29` and update `notebooks/00_overview.ipynb`, `notebooks/04_bert_models.ipynb`, and `notebooks/05_pipeline.ipynb` from 34 columns / 11 blocks / old bundle path to 29 columns / 10 blocks / `artifacts/tiny2-29`; re-execute each changed notebook and verify zero cell errors
- [x] 5.2 Update `notebooks/03_features.ipynb` to 10 blocks and 29 surviving features, remove the five removed feature descriptions and trigger examples or branches, and keep all surviving trigger examples; execute it end to end and verify zero errors and 29 feature examples
- [x] 5.3 Update `architecture.md` and the current-state section of `HANDOFF.md` with the 26/29/28 counts, 10 blocks, new bundle path, OOF result, and the note that validation was not run and old `0.8169` is historical for the 34-column configuration; verify `rg` finds no stale non-historical 34/33/31-column contract statements
- [x] 5.4 Run final integration checks: `python3 classifier.py --train-only --skip-selfcheck` reproduces the recorded 29-column OOF result, `python3 predict.py --selfcheck` passes, affected notebooks were executed without errors, `git diff --stat` shows only the intended files, and `artifacts/tiny2-34` is untouched
