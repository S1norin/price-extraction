# Design

## Context

See `proposal.md` for motivation. Current state: `classifier.py` at repo root scores every verbatim candidate from `candidate_recall.py` with 22 hand-crafted features through a `HistGradientBoostingClassifier`, selects one answer per dialog above a single global threshold, and reaches val macro-F1 0.764. `build_dataset` returns a rectangular per-candidate feature matrix whose rows are contiguous per dialog; `main` runs GroupKFold(5)-by-`chat_id` out-of-fold scoring, picks the threshold on OOF train macro-F1, refits on all train, and evaluates val exactly once.

The error autopsy that motivates this increment is already measured: 605 of 770 val misses are NONE dialogs wrongly given a price (56% false-positive over the 1084 NONE dialogs that have candidates), and 81 are different-value wrong-span picks. Both need lexical context the hand-crafted keyword frames approximate but do not capture, plus a dialog-level "is this dialog about a price at all" signal that does not exist today.

Constraints carried over from the previous change: scikit-learn / pandas / numpy / scipy only (no LightGBM, XGBoost, CatBoost, no GPU); CPU only; single root-level file convention; `data/` read-only; validation evaluated exactly once with a frozen global threshold; every mined statistic from train targets only; no code or feature tables from the public reference solutions.

## Goals / Non-Goals

**Goals:**
- Add two leakage-free feature columns to the existing scorer: a TF-IDF local-context score and a stage-2 dialog price prior.
- Keep the answer-selection rule, the single-global-threshold protocol, and the evaluation report byte-for-byte compatible with the previous change.
- Improve OOF train macro-F1 (the honest development signal) and, as a result, val macro-F1.

**Non-Goals:**
- No hard dialog gate and no second threshold: the prior is a feature, never a force-NONE rule.
- No BERT / transformer scorer (still deferred to the Colab increment).
- No change to `candidate_recall.py` or to the candidate grammar.
- No per-vertical thresholds, no `answer.csv`, no numeric rewriting of spans.
- No new dependencies.

## Decisions

**1. The two signals enter as features, not as a gate (resolves the single-threshold invariant).**
`context_score` and `dialog_prior` are appended as two extra columns of the feature matrix consumed by the existing GBM. Decision rationale: the spec's "Threshold tuning protocol" requires exactly one global threshold, and the previous change's "Dialog-level answer selection" defines the answer as the highest-scoring candidate above that threshold. A dialog gate (force NONE when the prior is low) would introduce a second threshold and violate both. Alternatives considered: a hard prior gate — rejected for the reason above; replacing the GBM — rejected because the hand-crafted numeric/dialog features still carry signal the TF-IDF models do not.

**2. Candidate context is a ±120-character window around the span inside its buyer message.**
`candidate_context(text, s, e)` slices `text[max(0, s-120) : e+120]`. This captures the offer / question / quantity / third-party frame that the hand features only approximate with keyword lists, while avoiding the noise of whole-dialog text for a per-candidate decision. The span itself stays inside the window so the model sees the number's surface form in context. Alternatives considered: whole buyer message — rejected (long messages add irrelevant tokens); ±60 like the frame features — considered but too narrow for TF-IDF bigrams.

**3. The dialog prior is fit on the concatenation of all messages (buyer + seller).**
`dialog_text(msgs)` joins every message text. Seller turns carry the counter-offer / rejection / confirmation cues that distinguish a real negotiation from a one-sided price mention, which is exactly the signal needed to suppress the 605 false prices. Alternative considered: buyer-only text — rejected because seller context is predictive of whether a price is on the table.

**4. Helper models: `TfidfVectorizer` + `LogisticRegression`, both sklearn.**
Vectorizer: word `(1,2)`-grams, `sublinear_tf=True`, `min_df=3`, `max_features=30000`, `token_pattern=r"(?u)\b\w+\b"`. Classifier: `LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)`; the dialog model additionally uses `class_weight="balanced"` because priced dialogs are the minority. Rationale: probabilities come out directly (no calibration pass), sparse input is handled natively, and the whole stack stays inside the no-new-dependencies constraint. Alternatives considered: `LinearSVC` — rejected (no calibrated probabilities without extra work); feeding raw TF-IDF sparse columns into HistGB — rejected (high-dimensional sparse input overfits and HistGB does not exploit it well).

**5. Out-of-fold scheme for the two new columns (leakage discipline).**
The context model is produced by GroupKFold(5) split on `chat_id`, so a dialog's candidates never straddle the fit/predict boundary. The dialog model is produced by KFold(5) over dialogs (one row per dialog, so there is no within-dialog nesting to guard). Validation features come from models refit on all of train. The GBM's existing GroupKFold OOF loop for threshold selection is untouched and simply operates on the augmented matrix. Because the new columns are themselves out-of-fold on train, the GBM's OOF scores remain free of both validation and same-dialog leakage.

**6. Broadcasting and alignment.**
`build_contexts(df, wp, tp)` returns the flat per-candidate context list in exactly the order `build_dataset` emits rows (same `itertuples` + `dialog_candidates_pos` iteration), plus one dialog text and the per-dialog candidate count. The dialog prior is one value per dialog, repeated across that dialog's contiguous candidate block. This keeps the feature matrix rectangular and aligned with `y`, `chats`, and `spans`.

## Risks / Trade-offs

- [TF-IDF may overfit to writing style rather than price semantics] → Mitigated by `min_df=3`, `max_features=30000`, L2 regularization, and sublinear TF; the signal is a feature the GBM can down-weight, not a hard rule.
- [The dialog prior could suppress genuine prices in unusual dialogs] → Accepted because it is a feature, not a gate: the GBM can override it, and the single global threshold still decides the answer.
- [OOF train macro-F1 may not track val perfectly] → Mitigated by developing strictly on OOF train and evaluating val exactly once, matching the previous change's protocol.
- [Added compute: 5+1 fits per helper model, two models] → Accepted; LogisticRegression on sparse TF-IDF is fast on CPU, and the total run stays within a few minutes.
- [Val was already evaluated once for the previous model] → This change evaluates val exactly once with the new frozen threshold; development and threshold selection use OOF train only, so this is a single evaluation of a new model, not val iteration.

## Migration Plan

Not applicable: analysis/pipeline tooling, no deployment. Rollback is deleting the two helper columns and the two helper models from `classifier.py`; the previous change's behaviour is the fallback. `data/` remains read-only throughout.

## Open Questions

- Whether the context window (±120) and `max_features` (30000) are at a good operating point, or whether a small OOF sweep is worth it: decide from OOF train macro-F1, not from val.