# Proposal

## Why

The encoder receives every dialog as message texts joined by newlines and never sees the message `side` field. It cannot tell a buyer's price from the same price quoted by the seller, even though only the buyer's own price counts. On train, 502 priced dialogs contain the target string inside a seller message as well as a buyer message, so this missing role signal directly affects wrong-value and false-price errors.

## What Changes

- Add explicit speaker-role markers before each message in the encoder's assembled dialog text: a buyer marker for `side: false` messages and a seller marker for `side: true` messages.
- Keep every candidate's message-local offsets and score-table join key unchanged. The role prefix shifts dialog-global offsets only, and the existing truncation and record-remapping path must handle the prefixed text.
- Keep the score-table columns and the one-score-per-candidate contract unchanged. The encoder still scores all candidates of a dialog in one encoding pass.
- Measure the role-conditioned encoder on OOF train against the current candidate set at a fixed threshold before adopting it. Write experiment score tables to new paths and leave existing score tables, checkpoints, and artifacts untouched unless the pre-registered gate passes.
- If the gate passes, rebuild the role-conditioned full-train checkpoint, validation table, and prediction bundle under the existing validation-once protocol. If it fails, leave the shipped pipeline unchanged and record the experiment as a measured negative.
- Do not change candidate generation, classifier features, dependency policy, or model family in this change.

## Capabilities

### New Capabilities
<!-- none: the change modifies encoder input behavior inside the existing capability -->

### Modified Capabilities
- `transformer-span-scorer`: the dialog-level encoding requirement gains speaker-role conditioning and requires role prefixes to preserve candidate location keys and the single-pass scoring contract.

## Impact

- `bert_span_scorer.py`: `assemble_dialog`, `dialog_records`, `encode_dialogs`, truncation remapping, and selfcheck fixtures for prefixed dialog text.
- Score tables: new role-conditioned OOF table for measurement, and validation table plus checkpoint and bundle only if the gate passes.
- `scores/`, `models/`, and `artifacts/` remain gitignored and the existing tiny2 tables and `artifacts/tiny2-29` stay untouched for rollback.
- No dependency or candidate-generation change; the classifier stays CPU-only, torch-free, and scikit-learn based.
