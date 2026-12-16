# Tasks

## 1. Implement ownership blocks

- [x] 1.1 Capture the pre-change baseline with `python3 classifier.py --train-only` to a log and verify the 34 ordered columns, threshold `0.260626`, and OOF official macro-F1 `0.8236`.
- [x] 1.2 Add the three ownership feature names, regexes, and `OWNERSHIP_FEATURES` constants to `features.py`, extend `FEATURES` with them, and register the two Stage 2 blocks after the existing Stage 2 blocks. Verify `expected_features(True)` has 37 columns in the baseline prefix-plus-ownership-plus-stage3 order and `expected_features(False)` has 36.
- [x] 1.3 Implement the `ownership_dialog` dialog block for `retold_price_dialog` and `role_inverted_buyer` using the expanded hand-written lexicons over buyer messages. Verify fixtures fire on `"Я уже за 2500 нашла"` and `"продаю GTX 970"` and stay 0 on `"За 5000 заберу"`, and that values broadcast to every candidate row.
- [x] 1.4 Implement the `seller_quote_echo` candidate block for `matches_seller_quote` using normalized candidate values against all seller numeric quotes in the dialog. Verify fixtures cover a matching quote, a non-matching value, and an unparseable or phone candidate staying 0.
- [x] 1.5 Update `features.selfcheck()`, `classifier.selfcheck()`, and `predict.selfcheck()` for the new block columns, 37/36 widths, label-free target-stripped parity, registry manifest, and classic dependency resolution. Verify all three selfchecks pass and the existing 31 label-free baseline values are unchanged on the fixture matrix.
- [x] 1.6 Verify no label leakage: build the same fixture with and without a target, assert all 34 label-free columns match, and assert `DialogBatch` still exposes no target field.

## 2. OOF measurement and gate

- [x] 2.1 Run the new default path with `python3 classifier.py --train-only --mlflow` and record the 37-column matrix width, selected threshold, official OOF macro-F1, and per-vertical F1s against the baseline.
- [x] 2.2 Measure the new block at the fixed baseline threshold `0.260626` and at its own selected threshold, comparing the official macro and all four per-vertical F1s against the baseline and checking the no-vertical-drop limit of `0.003`.
- [x] 2.3 Add three pure-noise columns in the same experiment mechanism and verify the noise-column cost at the fixed threshold is measured alongside the real block.
- [x] 2.4 Run the paired-bootstrap check over dialogs and the three fold seeds `20261213`, `20261214`, and `20261215` at the fixed threshold. Verify the fixed-threshold delta stays positive with the expected direction and record the result.
- [x] 2.5 Apply the gate: if the block clears `+0.005` fixed-threshold macro gain with no vertical drop over `0.003`, run leave-one-out over the three columns and keep only a surviving subset that clears the same gate; if it fails, record the measured negative and revert the block changes, then verify threshold `0.260626`, OOF `0.8236`, and 34 columns reproduce.
- [x] 2.6 Verify the validation protocol was not touched: confirm every experiment command used `--train-only`, no validation file was read by the classifier path, and record that val remains spent at `0.8169` unless a separate decision budgets it.

## 3. Artifact and documentation handoff

- [x] 3.1 If the gate passes, rebuild the accepted bundle with `python3 classifier.py --train-only --save-artifacts artifacts/tiny2-37` and verify the v2 manifest lists the ownership blocks, 37 ordered columns, the selected threshold, and unchanged score tables; if the gate fails, keep `artifacts/tiny2-34` untouched.
- [x] 3.2 If the gate passes, run `python3 predict.py --selfcheck` and prediction smoke checks against the rebuilt bundle; verify the output contract and feature-order validation pass. If the gate fails, verify the reverted 34-column bundle still predicts with the original baseline output.
- [x] 3.3 Record the measurement outcome in the change's measurements note and update `HANDOFF.md` with either the accepted block and rebuild command or the measured negative and rollback state. Verify `openspec validate "classifier-ownership-features"` passes, and on an accepted variant verify no changes to `candidate_recall.py`, `bert_span_scorer.py`, `data/`, score tables, or the frozen threshold protocol.
