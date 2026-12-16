# Proposal

## Why

The corrected OOF error taxonomy shows `565` false-price answers on NONE dialogs, concentrated in multi-candidate haggling dialogs. High-confidence false prices often involve a buyer mentioning a competitor or third-party price, using seller or intermediary wording, or echoing a seller quote. The audit measured lift for three label-free signals over correct priced winners: expanded whole-dialog retold wording (`9.0%` vs `2.0%`), buyer role-inverted wording (`4.8%` vs `0.9%`), and a winning candidate matching a seller quote (`12.9%` vs `6.0%`). The staged `features.py` builder is now in place, so these signals can be tested as one small registered block before any broader feature work.

## What Changes

- Add three label-free ownership feature columns to the default matrix:
  - `retold_price_dialog`: a dialog-level flag for expanded third-party/retold price wording across buyer messages, covering the gender and aspect forms missed by the existing narrow `RETOLD_WORDS` check.
  - `role_inverted_buyer`: a dialog-level flag for buyer-side seller or intermediary wording such as `"продаю"`, `"отдам"`, or `"предложите собственнику"`.
  - `matches_seller_quote`: a per-candidate flag that is 1 when the candidate's normalized value matches any seller numeric quote anywhere in the dialog.
- Register the first two as Stage 2 dialog blocks and the third as a Stage 2 candidate block, appended after the current label-free blocks so existing column order and values stay unchanged. The default matrix grows from `34` to `37` columns (`34` label-free + `2` stage-2 fitted + `1` encoder); the classic matrix grows from `33` to `36` columns.
- Update feature selfchecks for the new blocks, widths, label-free parity, and classic dependency resolution.
- Measure the block on OOF only at the fixed baseline threshold `0.260626`, against the current `0.8236` official macro-F1, with a noise-column control, paired bootstrap, three fold seeds, per-vertical no-drop check, and own-threshold comparison. Do not run validation during the experiment.
- **BREAKING (local artifact format)**: prediction bundles built before the new blocks have 34-column manifests and are rejected by the registry validation; if the experiment clears the gate, rebuild `artifacts/tiny2-34` (and choose the output directory name) as bundle schema v2 with the 37-column manifest. If the experiment fails, log the measured negative and revert the block, keeping the 34-column bundle.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: add the ownership-evidence feature requirement and update the default and artifact matrix widths from 34 to 37 columns.
- `price-prediction`: update the feature count and classic fallback width in the prediction bundle requirements from 34/33/31 to 37/36/34.

## Impact

- `features.py`: new Stage 2 blocks (`ownership_dialog`, `seller_quote_echo`), feature constants, registry entries, and selfchecks; existing blocks and numeric semantics unchanged.
- `classifier.py`, `predict.py`, and `HANDOFF.md`: expected column metadata and bundle validation follow the registry automatically; artifacts must be rebuilt only if the gate passes.
- No changes to `candidate_recall.py`, `bert_span_scorer.py`, `data/`, score tables, model math, threshold protocol, answer selection, or new dependencies.
- OOF train experiment only; val remains unspent for this configuration unless a later decision explicitly budgets a single val run for the final configuration.
