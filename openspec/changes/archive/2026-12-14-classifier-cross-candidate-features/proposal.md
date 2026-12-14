# Proposal

## Why

The per-candidate matrix scores each candidate independently and lacks two signals that decide the close cases. The first is whether the candidate is the buyer's last numeric turn; the second is how complete its surface form is. On the 797 priced train dialogs with two or more candidates above the reference threshold, 588 answer correctly and 209 do not. Of the 209, 42 are same-value surface choices such as `600т` against `600т. р.`, and the current matrix cannot see the difference, while 167 differ in value and the existing rank features favor the wrong top candidate.

Bulk feature additions are not free in this model. Eight pure-noise columns cost 1.42 points of official out-of-fold macro-F1, reproducibly, and eight seller columns paid nothing. Eight cross-candidate columns gained 0.70 at a fixed threshold, but six of them did not earn their variance. Greedy forward selection stopped after two columns. The two-column subset keeps the gain: +0.76 at a fixed threshold on the default model, stable across three different fold assignments (+0.47, +0.92, +0.74), and it lifts Services from 0.640 to 0.654.

The change is deliberately small. It adds two label-free columns to a 32-column matrix and leaves every other behavior alone.

## What Changes

- Add `is_last_price_turn`, a per-candidate flag that is 1 when no later candidate in the same dialog carries a parseable numeric value. It sharpens the existing `msg_pos_frac` signal for the buyer's final stated price.
- Add `surface_len`, the character length of the candidate span. As a hard rule "prefer the longest span" loses 100 answers; as a feature the tree conditions it on the rest of the record and it pays.
- Extend the hand-crafted feature list from 29 to 31 names. With the two TF-IDF columns and the optional encoder column, the matrix goes from 32 to 34 columns. Both columns are computed from the candidate list and the span string only, with no labels and no fold-dependent statistics, so train, val and test use the identical function.
- Keep candidate generation, the single global threshold protocol, the answer-selection rule, the surface reconciliation, the verbatim output and the model class unchanged.
- Measure on out-of-fold train predictions at a fixed reference threshold under the official metric, with a noise-column control, a paired bootstrap and a three-seed fold reassignment. Ship only if the gain clears +0.5 macro-F1 and no vertical drops more than 0.3.
- Add selfcheck fixtures for both columns: a dialog where a later candidate carries a number must set `is_last_price_turn = 0` on the earlier one, and a span length must match the verbatim candidate text.
- Spend one validation run only if the out-of-fold bar clears.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: per-candidate scoring gains two cross-candidate surface features. The selection rule, the threshold protocol, and the verbatim output do not change.

## Impact

- **Code**: `classifier.py` only. The affected functions are `dialog_features`, the `FEATURES` list and `selfcheck`. `candidate_recall.py`, `data/`, the score-table join and the validation protocol are untouched.
- **Dependencies**: none added. The runtime stays scikit-learn, pandas, numpy and the standard library.
- **Measurement**: out-of-fold train only for the feature decision, with the noise-column control run in the same experiment. Validation is spent once only if the ship bar clears. The MLflow run records the matrix width, the two feature names, and both the official and label-average metrics.
- **Dependency on `classifier-official-metric`**: the official metric defines the objective for this measurement and should land first. If this change is applied alone, the delta is reported under both the official formula and the current per-label average at a fixed threshold, so the result is interpretable either way.
- **Risk**: the two columns are selected on out-of-fold train data, so the point estimate is optimistic. The three-seed check and the paired bootstrap bound the expected gain rather than guarantee it. The noise-column control is part of the acceptance protocol, not an optional diagnostic, because the same experiment showed that irrelevant columns are expensive here.
- **Out of scope**: the other six measured cross-candidate columns, any listwise or reranked selection rule, any threshold change, the candidate grammar, and producing `answer.csv` for the test split.
