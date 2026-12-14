# Tasks

## 1. Deal-closure feature group

- [x] 1.1 Add the deal-closure extractors to `classifier.py`: `value_in_question` (candidate's own turn carries the question mark; preceding-seller-turn variant decided from OOF, default turn-only), `dimension_adjacent` (`NNNхNNN`/`NNNxNNN` flanks or glued measure units `см/мм/м/кг/мл/л`), `time_slot` (`H:MM`/`HH:MM` or colon-adjacent), `model_number` (Latin letter glued to or immediately preceding the span). Verify: selfcheck fires each extractor on autopsy excerpts (`120х90`, `17 30`, `acer a315`, an interrogative turn) and does NOT fire on plain price turns.
- [x] 1.2 Add the dialog-structure extractors: `no_buyer_ack` (a seller message carries a price-like value and no later buyer message contains an acceptance word), `ends_in_hesitation` (last buyer message carries hesitation markers and no acceptance word follows the candidate's turn), `third_party_quote` (retelling markers `нашёл/у другого/один написал/говорили/по объявлениям` in the candidate's turn). Verify: selfcheck fires on the autopsy dialogs `27319964664` (quoted, buyer left), `17437037638` (seller quoted 13000, buyer said "хорошо я подумаю"), `41765141110` ("я за 900 нашёл") and stays 0 on a dialog where the buyer accepts a price.
- [x] 1.3 Append the 7 columns to the feature matrix in `dialog_features` (extend `FEATURES`), keeping the existing 24 columns and row alignment with `y`/`chats`/`spans`. Verify: `build_dataset` output has `len(FEATURES)` columns, selfcheck asserts row counts unchanged on a 20-dialog slice, and `selfcheck` passes end-to-end.

## 2. Surface-style reconciliation

- [x] 2.1 Add `mine_style_preference(train_df)`: pattern counts over priced train targets for spaced-vs-glued units, dotted-vs-plain grouping, trailing dot, decimal comma, reversed word-number order (`тысяч 5`), currency suffix. Verify: selfcheck asserts the mined table prefers the non-dotted form for dotted/plain pairs and the spaced form where train targets do (the 43:2 trailing-dot lesson reproduces).
- [x] 2.2 Extend `pick_answers` with within-value reconciliation: group above-threshold pairs by normalized value, keep the group of the best score, and replace the best candidate only when it matches no style counted in the train-mined distribution while a same-value group member does (ties keep the higher score). Verify: selfcheck cases `('5 000','5000')` and `('1000.0','1000')` flip to the counted form, `('380000','380.000')` and `('500тыс','500 тыс')` keep the higher score because both forms are counted, a pair whose best span has no parseable value (`'тысяч 5'`) is left untouched, and a below-threshold best score still yields NONE.

## 3. Protocol and evaluation

- [x] 3.1 Run the pipeline with `--train-only`: OOF train macro-F1 must exceed 0.7373 with the re-selected global threshold; no val evaluation. Verify: the run prints the threshold and OOF macro-F1 and the OOF number is higher than the previous change's 0.7373.
- [x] 3.2 Evaluate val exactly once with the frozen threshold and report per-vertical F1, macro-F1, and threshold against the previous 0.7697 and the public non-BERT reference 0.817. Verify: the scoreboard prints once and the Services F1 improvement is visible in the report.

## 4. Constraint compliance

- [x] 4.1 Confirm no new dependencies and CPU-only: the existing lightgbm/xgboost/catboost import assertion still passes and the full run completes without a GPU. Verify: `python classifier.py` completes on CPU with the assertion intact.