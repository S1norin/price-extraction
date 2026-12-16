# Tasks

## 1. Role-aware dialog assembly

- [x] 1.1 Add speaker-role prefixes to dialog assembly in `bert_span_scorer.py`: buyer messages start with `Покупатель: ` and seller messages start with `Продавец: `. Verify with a fixture that the assembled text contains the correct marker before every message and no message text is altered.
- [x] 1.2 Update message-span and candidate-offset handling so message spans point to the original message text after its prefix and score-table records keep `msg_index`, `local_start`, and `local_end` unchanged. Verify with a fixture spanning both seller and buyer messages that candidate local offsets match `candidate_recall.py` and that truncation remapping still maps a kept tail candidate to the right text.
- [x] 1.3 Update the encoder selfcheck and smoke fixtures for prefixed dialog text, including a truncated dialog case. Verify `python bert_span_scorer.py --smoke tiny2` and the selfcheck pass on CPU, and verify no file in `candidate_recall.py`, `features.py`, `classifier.py`, or `predict.py` changed.

## 2. OOF measurement and gate

- [x] 2.1 Generate a role-conditioned tiny2 OOF table at a new path `scores/tiny2_role_oof_train.csv` without overwriting `scores/tiny2_oof_train.csv` or `scores/tiny2_val.csv`. Verify the new table has one row per classifier candidate location, zero fold-map mismatches, scores in [0, 1], and unchanged hashes for the existing tiny2 tables.
- [x] 2.2 Evaluate the role-conditioned OOF table at the fixed threshold `0.250790` on train only against the current tiny2-29 OOF baseline, reporting official macro-F1, the four per-vertical F1 values, paired bootstrap over dialogs, three fold-seed runs, and truncation counts. Verify the numbers are recorded in `measurements.md` and validation targets were not read.
- [x] 2.3 Apply the pre-registered gate: macro gain at least `+0.005` at the fixed threshold, no vertical drop over `0.003`, positive bootstrap direction, and positive fold-seed direction. Verify the pass or fail decision is recorded in `measurements.md` before touching checkpoints or artifacts.

## 3. Conditional adoption and rollback

- [ ] 3.1 If the gate passes, build the role-conditioned full-train checkpoint, validation score table, and prediction bundle under the new role-marker format, then update the shipped default references and documentation. Verify `predict.py --selfcheck` passes, the bundle manifest matches the new feature contract, and validation is evaluated exactly once with the frozen threshold. (Does not fire: gate failed.)
- [x] 3.2 If the gate fails, keep the existing tiny2-29 tables, checkpoint, and `artifacts/tiny2-29` as the shipped path and record the measured negative. Verify the old baseline reproduces threshold `0.250790`, OOF official macro-F1 `0.8257`, and `answer.csv` remains unchanged.

## 4. Documentation and constraint check

- [x] 4.1 Update `architecture.md` and `HANDOFF.md` to state the shipped speaker-role format, the score-table provenance, and the rollback state. Verify no validation score is claimed for a configuration that was not evaluated, and no dependency or model-family change was introduced.
