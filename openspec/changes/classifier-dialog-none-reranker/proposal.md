# Proposal

## Why

The classifier still scores every candidate independently and treats `NONE` only as the fallback when the best candidate misses the single global threshold. The corrected OOF audit left `565` false-price answers on `NONE` dialogs, and Services remains the weakest vertical at `0.6701` against the shipped baseline macro-F1 `0.8236` at threshold `0.260626`. A dialog-level reranker with an explicit `NONE` option can model candidate competition and the priced-versus-NONE choice directly instead of adding more hand-written lexicon columns.

## What Changes

- Add a label-free dialog-relative Stage 4 feature block built from the existing encoder and context scores: candidate rank and margin against the dialog maximum, dialog maximum encoder score, top-two encoder gap, and candidate-count scale. The existing 34 ordered columns remain unchanged as the prefix; the encoder-dependent default matrix grows to 39 columns and the classic matrix stays at 33.
- Build a per-dialog option table with one row per generated candidate plus one synthetic `NONE` option row carrying an explicit `is_none_option` flag and the dialog-level features. Candidate-local fields are unavailable rather than invented on the `NONE` row, and candidate-less dialogs continue to answer `NONE` without a reranker row.
- Train a LightGBM `4.7.0` listwise reranker (`LGBMRanker`, `lambdarank` objective) with one relevant option per dialog: the exact-match target candidate for priced dialogs or the `NONE` option for `NONE` dialogs. Score OOF train only; decide a price when the best candidate's option score exceeds the `NONE` option score by the single global margin threshold, otherwise answer `NONE`, keeping the existing surface-style reconciliation among above-threshold candidates.
- Run the pre-registered OOF gate at fixed margin `0` and at the selected global margin, with a noise-column control, paired bootstrap over dialogs, and fold seeds `20261213`, `20261214`, and `20261215`. Ship only if the fixed-margin macro improves by at least `+0.005` with no vertical drop over `0.003` and the stability checks keep the positive direction.
- **BREAKING (local artifact format, conditional)** If the gate passes, switch the default classifier and prediction path to the LightGBM listwise reranker, save the booster and option-feature contract in a `price-prediction-bundle-v3` bundle, and rebuild into `artifacts/tiny2-listwise` while keeping `artifacts/tiny2-34` for rollback. If the gate fails, record the measured negative, revert the experiment code, and keep the sklearn 34-column baseline untouched.
- LightGBM is already installed as an experimental dependency. The shipped runtime changes to import it only if the gate passes; otherwise the current no-LightGBM contract remains.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: add dialog-relative candidate features and an explicit dialog-level `NONE` option with listwise reranker scoring; update the answer-selection rule to use a single global candidate-minus-`NONE` margin threshold; update the dependency requirement to permit LightGBM for the accepted listwise path.
- `price-prediction`: update the prediction bundle and live prediction contract to persist and apply the listwise reranker and `NONE` option feature assembly.

## Impact

- `features.py`: new Stage 4 dialog-relative block, listwise option-row assembly, feature-width metadata, and selfchecks.
- `classifier.py`: listwise OOF experiment runner, LightGBM import gated by the accepted path, margin-threshold selection, MLflow reporting, and bundle persistence.
- `predict.py`: `NONE` option construction from live encoder scores, saved reranker scoring, feature-order validation, and bundle schema checks.
- `HANDOFF.md`, the change measurements note, and a conditional `artifacts/tiny2-listwise` bundle rebuild.
- No changes to `candidate_recall.py`, `bert_span_scorer.py`, `data/`, score tables, encoder checkpoint, validation protocol, or answer output format. Validation remains spent at `0.8169` and is not evaluated by this experiment.
