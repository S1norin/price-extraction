# Proposal

## Why

The Services vertical sits at F1 0.62 and drags the macro-F1 (0.7697) below the public
non-BERT reference (0.817). An autopsy of its 103 validation misses shows two distinct,
addressable causes. First, 89 false prices: NONE dialogs where the buyer price-shopped
without ever closing a deal — the numbers are dimensions (`120х90`), sizes (`64`), time
slots (`17 30`), third-party quotes (`я за 900 нашёл`), or seller quotes the buyer never
acknowledged. 83/89 of those dialogs are interrogative and 79/89 mention two or more
prices, but the current feature set has no signal for "did a deal close". Second, 13
wrong spans, several of which are surface variants of the same normalized value
(`500 тыс` vs `500тыс`, `тысяч 5` vs `5`): the scorer picks a form that differs from the
labeled target string, and exact-match scoring counts it as a miss.

## What Changes

- Add a deal-closure / negotiation-outcome feature group to the per-candidate feature
  matrix: signals for numbers that appear only inside questions, adjacency to
  dimension/size/time/model-number patterns, buyer non-acknowledgment after a seller
  quote, hesitation-style endings, and third-party retellings. These enter as features,
  never as a hard gate or second threshold.
- Add surface-form reconciliation to answer selection: when the top candidates normalize
  to the same value, prefer the surface form whose style matches the form distribution
  mined from train targets (e.g. spaced vs glued unit abbreviations, dotted vs plain
  numbers). The mined preference comes from train targets only.
- Keep everything else frozen: single global threshold, verbatim-span answers,
  evaluate-val-once protocol, scikit-learn-only stack.

## Capabilities

### New Capabilities

(none)

### Modified Capabilities

- `candidate-classification`: the per-candidate scoring requirement gains a
  deal-closure feature group; the dialog-level answer-selection requirement gains
  surface-form reconciliation among equal-normalized-value candidates.

## Impact

- `classifier.py` (repo root): new feature extractors, extended `FEATURES` list, a
  surface-form preference miner, and a reconciliation step inside answer selection.
- No change to `candidate_recall.py`, the candidate grammar, `data/`, or dependencies.
- Validation is evaluated exactly once with the new frozen threshold; development uses
  out-of-fold train scores only (previous OOF macro-F1: 0.7373, previous val: 0.7697).