# Design

## Context

See proposal.md for motivation. Current state: `classifier.py` scores every verbatim
candidate with 24 features (22 hand-crafted + `context_score` + `dialog_prior`) through a
`HistGradientBoostingClassifier`, picks the highest-scoring candidate above one global
threshold (OOF-tuned), and evaluates val exactly once. It reaches val macro-F1 0.7697.
The Services autopsy (`/tmp/services_misses.csv`, 103 misses) split the residual errors
into 89 unclosed price-shopping dialogs (false prices) and 13 wrong spans, several of
which are surface variants of one normalized value.

Constraints carried over: scikit-learn / pandas / numpy / scipy only (no LightGBM,
XGBoost, CatBoost, no GPU); CPU only; single root-level file convention; `data/`
read-only; validation evaluated exactly once with a frozen global threshold; every mined
statistic from train targets only; no code or vocabularies copied from the public
reference solutions (patterns below are hand-written from this project's own autopsy).

## Goals / Non-Goals

**Goals:**
- Add a deal-closure / negotiation-outcome feature group that separates "price was
  agreed" from "price was shopped and abandoned".
- Reconcile surface variants of the same normalized value at answer selection using a
  train-mined style preference.
- Improve OOF train macro-F1 (currently 0.7373) and, as a result, val macro-F1
  (currently 0.7697).

**Non-Goals:**
- No hard gate, no second threshold, no per-vertical thresholds: the single-global-
  threshold answer-selection contract is unchanged apart from the tie reconciliation.
- No BERT / transformer scorer (still deferred).
- No change to `candidate_recall.py`, the candidate grammar, or numeric normalization.
- No numeric rewriting of spans: reconciliation only chooses among verbatim candidates.

## Decisions

**1. Deal-closure signals are per-candidate features computed from dialog structure.**
New columns appended to the existing matrix (the 24 current columns stay byte-for-byte
unchanged):

- `value_in_question`: the candidate's own message turn contains a question mark and
  the value occurs in a question-framed turn (price-shopping signature: 83/89 FP
  dialogs interrogative).
- `dimension_adjacent`: the span is flanked by a dimension pattern (`NNNхNNN`,
  `NNNxNNN`, `NNNх`/`хNNN`) or a measure unit glued/adjacent (`см`, `мм`, `м`, `кг`,
  `мл`, `л`) — catches `120х90`, `35 кг`, `17 30` time slots.
- `time_slot`: the span matches `H:MM` / `HH:MM` or is immediately followed by a colon
  time pattern — catches `17 30`.
- `model_number`: the span is glued to or immediately preceded by a Latin letter
  (`a315`, `MISL 102`) — catches device-model fragments.
- `no_buyer_ack`: a seller message contains a price-like value and NO later buyer
  message contains an acceptance word; the dialog's last price mention is a seller
  quote — the "quoted, never acknowledged" signature.
- `ends_in_hesitation`: the last buyer message contains hesitation markers
  (`подумаю`, `посмотрю`, `извините`, bare `спасибо` with no agreement word) and no
  acceptance word appears anywhere after the candidate's turn.
- `third_party_quote`: the candidate's turn contains a retelling marker (`нашёл`,
  `у другого`, `один написал`, `говорили`, `по объявлениям`) — the number is someone
  else's price.

Rationale: these are exactly the signatures the autopsy measured on the 89 Services
false prices, they are computable from messages the classifier already reads, and they
enter as features so the GBM can weigh them against the 24 existing columns.
Alternatives considered: a hard "no deal closed -> NONE" rule — rejected, it would be a
second threshold and violates the spec; whole-dialog TF-IDF retraining — rejected, the
stage-2 increment already covers lexical context and the residual error is structural
(who acknowledged what), not lexical.

**2. All deal-closure vocabularies are hand-written from this project's own autopsy.**
The marker lists above come from the Services miss dump and the existing EDA taxonomy,
never from the public reference solutions. No mined statistics are involved except the
style miner in decision 3, which uses train targets only.

**3. Surface-style preference is mined from train targets as pattern counts, and
overrides the score only for candidates that carry no counted style.**
A small set of surface-style patterns is defined over target strings: spaced vs glued
unit abbreviation (`500 тыс` vs `500тыс`), dotted vs plain grouping (`380.000` vs
`380000`), trailing dot, decimal comma, reversed word-number order (`тысяч 5` vs `5`),
currency-suffix presence. For each priced train target, every matching pattern is
counted into a preference table. At answer selection, when the top above-threshold
candidates share one normalized value, the candidate whose surface style has the
highest train count wins the tie; a candidate matching no counted pattern loses to one
that does. Ties between equally-preferred styles keep the higher-scoring candidate.

Rationale: train targets are the only ground truth for which surface form the task
labels prefer (the trailing-dot lesson: train prefers the non-dotted form 43:2).
Pattern counts are stable, leakage-free, and auditable. Alternatives considered:
learning a style classifier — rejected as overkill for a handful of deterministic
patterns; per-value lookup — rejected, train values are too sparse.

The override is deliberately narrow. Applying the mined counts to every same-value
tie was measured on the OOF train loop before this change shipped: it flipped 175
answers, losing 88 correct ones and gaining 34 (OOF macro-F1 0.7460 without
reconciliation, 0.7278 with it). Overriding only a best candidate that matches no
counted style flips 34 answers, losing 1 and gaining 23 (OOF 0.7529). The mined
direction itself is: plain digit grouping 1682 targets against dotted 457, spaced
unit abbreviations 773 against glued 626, reversed word-number order 7, and a
trailing dot 6.

**4. Reconciliation happens inside answer selection, after thresholding.**
`pick_answers` currently takes `max(pairs)`. The reconciliation step groups the
above-threshold pairs by normalized value, keeps the group containing the best score,
and applies the style preference within that group: the best candidate is replaced
only when it carries no counted style and a group member does. It never compares across
different normalized values (that is the hard wrong-span class, out of scope) and never
changes the numeric value answered.

**5. Protocol unchanged.**
Development signal is OOF train macro-F1 via the existing GroupKFold loop on the
augmented matrix (now 24 + 7 columns); threshold re-selected on OOF; val evaluated
exactly once at the end. The `--train-only` dev flag stays available for OOF-only runs.

## Risks / Trade-offs

- [Deal-closure markers may overfit Services phrasing and misfire on Goods/Transport]
  → They are features, not rules; the GBM can down-weight them per vertical, and OOF
  train macro-F1 (all four verticals) is the gate before any val run.
- [Style reconciliation could flip a currently-correct answer when the train preference
  is wrong for a case] → Reconciliation applies only to exact normalized-value ties
  among above-threshold candidates, a narrow set; OOF measurement catches regressions
  before val.
- [`no_buyer_ack` / `ends_in_hesitation` depend on message-side parsing that some
  dialogs do badly] → Acceptable: they are soft features; missing data yields the
  neutral value the GBM already handles.
- [Added compute is negligible] → Seven more numeric columns in the same GBM fits.

## Migration Plan

Not applicable: analysis/pipeline tooling, no deployment. Rollback is deleting the seven
feature columns and the reconciliation step; the previous change's behaviour is the
fallback. `data/` remains read-only throughout.

## Open Questions

- RESOLVED from OOF train macro-F1 (three `--train-only` runs, same splits and
  seed): the candidate's own turn only = 0.7460, the preceding seller turn only =
  0.7439, both = 0.7438. The shipped default is the own-turn clause, so
  `QUESTION_SCOPE = "own"` stays as implemented and seller questions do not mark a
  buyer offer as price-shopping.