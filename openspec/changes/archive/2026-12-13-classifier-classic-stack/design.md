# Design

## Context

See proposal.md for motivation. Current state: `candidate_recall.py` at repo root produces verbatim price-span candidates from buyer messages with measured exact-match recall of 0.9810 on train and 0.9763 on val, and `misses.csv` records the 159 non-recalled dialogs as an error taxonomy. The classifier stage is the next increment of the candidate → scorer → threshold architecture.

Data facts from EDA that constrain the design:

- 41.7% of NONE dialogs contain buyer digits (Services 0.64, Goods 0.353, Realty 0.329, Transport 0.295). The discriminator is number *kind*, not number presence.
- Price rates per vertical (train): Transport 0.494, Goods 0.386, Realty 0.294, Services 0.129. Services has both the fewest prices and the longest dialogs.
- Services failures are mostly "wrong kind of number": third-party retellings («фирма 32 за такое окно сказала»), unit prices, quantity traps («1000 шт.»).
- 66% of priced dialogs have exactly one distinct buyer number; 17% have digits after the target occurrence, so positional heuristics fail.
- Labels are noisy (identical «13000?» labeled both price and NONE), which caps achievable F1 below 1.0.

Constraints: no new dependencies may be installed (LightGBM, XGBoost, CatBoost, seaborn are absent; sklearn 1.9, pandas, numpy, scipy are present; torch and transformers are installed but the GPU is occupied by the inference server, so BERT is deferred); CPU only; single root-level file convention; `data/` is read-only; validation is evaluated once per protocol.

Ethical constraint (explicit user decision): this is an internship take-home assignment. Three public solutions to this same assignment were reviewed during exploration, and the pipeline *architecture* (candidates → per-candidate scorer → dialog pick → NONE threshold) is field-standard and convergent. However, no code, feature table, regex list, or algorithm from those solutions may be copied into this project. All features must be derived independently from this project's own EDA findings and vocabularies mined from train. The design doc records this boundary so the provenance stays auditable.

## Goals / Non-Goals

**Goals:**
- `classifier.py` at repo root implementing the full classic loop: candidates → features → scorer → dialog pick → threshold → report.
- Position-aware candidate export from `candidate_recall.py` (message index + span offsets), additive and backwards-compatible.
- An original feature set derived from the EDA error taxonomy (documented per family below).
- A per-candidate scorer trained with scikit-learn only, one global NONE threshold tuned on out-of-fold train scores.
- A validation report (per-vertical F1, macro-F1, threshold) comparable across increments (baseline 0.383; public reference without BERT 0.817).

**Non-Goals:**
- No TF-IDF context models, no stage-2 dialog-relative feature block, no BERT scorer (later increments).
- No per-vertical thresholds.
- No `answer.csv`, no test-set predictions, no manual label corrections.
- No numeric rewriting of answers: output spans are verbatim candidates.

## Decisions

**1. Import `candidate_recall.py` as a library and extend it with a position-aware export (resolves the previous change's open question).**
The classifier needs to know *where* each candidate sits: context windows, seller-echo checks, message position, and range detection all require (message index, span offsets). Decision: add one function to `candidate_recall.py` that returns candidate records `(chat_id, vertical, msg_index, span, span_start, span_end)` for buyer messages. The existing string-only API and recall numbers stay untouched; the classifier consumes the new export. Alternative considered: re-derive positions inside `classifier.py` — rejected because it would duplicate the candidate grammar and risk divergence from the measured-recall source of truth.

**2. Features are derived from this project's EDA taxonomy, in two groups matching the model's two jobs.**
Job A — score one candidate ("is this the buyer's acceptable price?"):
- *Local lexical frame*: boolean flags for an offer frame near the span (offer verbs and price prepositions: отдам, готов, могу, предложу, заберу, возьму, за, до, максимум, не более, бюджет), a quantity-trap frame (шт, метр, км, год, комнат, квадрат, час), an exclusion frame for what the task rules exclude (discount: скидк, уступк, сбавк; delivery: доставк, сдэк, пересыл; trade-in top-up: обмен, доплат), and an interrogative flag (span inside a question or message ending in `?`). Motivated by the 41.7% trap rate and the task's exclusion rules.
- *Numeric semantics*: normalized value using unit multipliers (к/тыс/тыщ/тр = 1e3, млн/млрд = 1e6), decimal-comma handling, a phone guard (7+ digit runs starting with 8/7/+), and a roundness signal (trailing-zero count). Motivated by the writing-style profile (bare 4736, with-unit 1960, word-only 77).
- *Vertical price prior*: the candidate's normalized value relative to the typical price magnitude of its vertical, mined from train targets only. Motivated by the sharp vertical differences (Realty millions vs Goods hundreds).

Job B — dialog-level structure (which candidate is the answer; is there one at all):
- *Seller echo*: whether the candidate's verbatim text or normalized value appeared in an earlier seller message. Motivated by the Services third-party-retelling failure mode.
- *Seller reaction*: flags for rejection (дорого, нет, не отдам), acceptance (давай, ок, согласен), and a counter-number in the seller's next turn. Encoded as features, not hard filters, because the task counts a buyer offer even when the seller refused.
- *Within-dialog rank*: the candidate's value rank among all buyer candidates and its position in the dialog. Motivated by the "max acceptable price" definition.
- *Scale context*: comparison of the candidate's value against the dialog's other large numbers, so a bare `62` in a 60000-frame dialog is not dismissed. Normalization lives in features, never as span rewriting.

Provenance rule: every feature above is motivated by an EDA finding recorded in `eda.ipynb` or `misses.csv`; vocabularies are hand-written Russian keyword lists or mined from train targets. Nothing is transcribed from the public reference implementations.

**3. Scorer: `sklearn HistGradientBoostingClassifier`, label = (candidate text == target verbatim).**
LightGBM is absent and no dependency may be added; HistGB is scikit-learn's native gradient-boosted trees and is the drop-in substitute. Labels are per-candidate binary: a candidate is positive iff its span equals the dialog target exactly; all candidates of a NONE dialog are negative. Alternatives considered: two-class model over "price vs none" (rejected: the task's answer is a specific span, and per-candidate labels keep the metric aligned); token-classification BERT (deferred to the Colab increment).

**4. Evaluation protocol: GroupKFold(5) by dialog on train → OOF scores → one global threshold maximizing train macro-F1 → val evaluated exactly once.**
Grouping by `chat_id` prevents candidates from the same dialog leaking across folds. The threshold is global: per-vertical thresholds helped out-of-fold in the public record but hurt the held-out split, so they are excluded by decision, not by oversight. Val predictions are produced once with the frozen threshold and reported alongside the threshold value.

**5. The feature-record interface is designed for a later model-score column.**
Features are assembled per candidate into a rectangular record (dense numeric columns plus small categorical columns). A future BERT scorer trained on Colab will contribute one extra score column per candidate, stacked into the same GBM, exactly as the public record's stacking step did conceptually. No restructuring is expected when that increment lands.

**6. Expected-error handling.**
The seller-only/placeholder train targets and the non-recalled-dialog miss list bound the achievable score: the classifier cannot emit a span that recall never produced. Services is expected to remain the weakest vertical with hand features alone; that is the documented justification for the later BERT increment rather than a failure of this one.

## Risks / Trade-offs

- [Recall ceiling (0.98) caps the classifier → val macro-F1 cannot approach 1.0] → Accepted; the ceiling is measured and reported, and the residual was classified as label noise and irreducible seller-only targets, not grammar bugs.
- [HistGB may trail LightGBM slightly] → Accepted; the gap is expected to be small relative to the feature contribution, and the alternative (installing LightGBM) is prohibited.
- [Threshold tuned on OOF may overfit train] → Mitigated by evaluating val exactly once, reporting the chosen threshold, and comparing against the fixed baseline numbers.
- [Services has few labeled prices (train price rate 0.129), so the scorer is data-starved there] → Accepted for this increment; the vertical-prior and trap-frame features are designed to carry it, and BERT is the planned rescue.
- [Feature leak via mined statistics] → All mined statistics (vertical prior, word vocabularies) come from train targets only; val and test labels never enter fitting.
- [Keyword lists miss slang (5 О, 2 нал, 20-ку)] → Accepted; the miss taxonomy shows these are a small residue, and chasing them with more lists has diminishing returns.

## Migration Plan

Not applicable: analysis/pipeline tooling, no deployment. Rollback is deleting `classifier.py` and reverting the additive export in `candidate_recall.py`. `data/` remains read-only throughout.

## Open Questions

- Whether the TF-IDF context models and stage-2 dialog features (the later increments) earn their complexity: decide from the val delta after this increment's report, not now.
- Which Russian price model to fine-tune on Colab for the BERT increment (rubert-tiny2-class encoder vs. larger): decide at that change's design time.