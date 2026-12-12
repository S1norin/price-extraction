# Design

## Context

See proposal.md for motivation. Current state: `eda.ipynb` at repo root established the task profile (price rates per vertical, 77 word-only targets, 5 ranges, trap dialogs, verbatim-span requirement) and a metric-faithful `score()` harness. Three public solutions to this same assignment converge on "regex candidates → classifier → max/none threshold" with local val macro-F1 ≈ 0.84-0.85; the best public candidate generator reports ~99.2% recall of exact targets among candidates. Our data facts that constrain the design:

- Targets are verbatim spans of buyer messages: 6757 of 6778 priced train targets appear exactly in buyer text (16 seller-only coincidences).
- Writing styles among priced train targets: bare number 4736, number+unit/currency 1960, word-only 77, range 5.
- Priced dialogs are mostly single-number (66% have exactly one distinct buyer number), but 17% have digits after the target occurrence, so "last number" heuristics fail.
- Labels are noisy (identical «13000?» labeled both price and NONE), so recall is an upper bound on architecture quality, not a target to chase to 100%.

Constraints: no new dependencies (pandas + `re` only), CPU only, single root-level file convention (no package structure), labels used for measurement only.

## Goals / Non-Goals

**Goals:**
- A candidate generator that enumerates verbatim price-span candidates from buyer messages only, covering the observed writing styles.
- Exact-match recall measurement of candidates against `target`, per split (train, val) and per vertical.
- An inspectable miss list (chat_id, vertical, target, dialog excerpt) to serve as the error taxonomy for the next stage.
- A pass/fail verdict against a pre-declared threshold that decides whether to proceed to the classifier stage.

**Non-Goals:**
- No classifier, no features, no model training, no NONE-threshold tuning.
- No numeric normalization or unit conversion in the output (candidates are raw spans; a value column may be attached for reporting but is not part of recall).
- No `answer.csv`, no test-set predictions.
- No handling of label noise; misses are reported, not fixed.

## Decisions

**1. Standalone script `candidate_recall.py` at repo root, not a notebook section.**
The generator will be reused verbatim by the classifier stage; a script is importable and testable, while notebook cells are not. The EDA notebook stays as the analysis record. Alternative considered: extend `eda.ipynb` — rejected because the generator is pipeline code, not exploration.

**2. Candidate grammar: digits with subsequence splits + word-numbers + right-boundary enumeration.**
Three families, mirroring the observed styles:
- Digit runs `[\d][\d\s.,]*` with subsequence splits for adjacent number groups ("400000 или 500000" → both; "2 700" → whole and parts). Splits capped and deduplicated to bound combinatorics on long runs.
- Word-numbers from a mined vocabulary. Source of truth: the 77 word-only train targets plus a hand list (миллион, лям, сотка/сотку, полтинник, пол цены, ...). The generator mines the vocabulary from the target column at report time so the list stays honest; the fixed fallback list covers unseen word-numbers.
- Right-boundary units: up to 3 following tokens from {к, тыс, тысяч, тыщ, т, р, руб, руб., млн, млрд, ₽, т.р., тыс.р.} with and without trailing dot, emitted as separate candidates so the classifier (later) picks the boundary. Rationale: annotation is inconsistent on trailing dots and unit attachment, so the rule enumerates and the model decides.
Alternatives considered: one greedy regex per style (rejected: misses boundary variants, which are a known error source); token-classification candidate finding (rejected: out of scope, no model yet).

**3. Buyer-side messages only.**
Seller prices are excluded by the task rules, and 99.7% of targets live in buyer text. The 21 seller-only train targets are expected misses; they are reported, not recovered. Alternative: include seller spans as candidates — rejected because it inflates candidate count with a class the task forbids.

**4. Recall definition: any candidate exactly equal to the target string, after stripping only leading/trailing whitespace.**
No case folding, no punctuation normalization: the metric is character-exact, so recall must measure the same equality. Alternative: normalized match — rejected because it would overstate recall relative to the real metric.

**5. Pass/fail threshold declared before running: recall ≥ 0.98 on train priced dialogs proceeds to the classifier stage; < 0.97 means the generator is the bottleneck and gets fixed first.**
Rationale: the public reference is ~99.2%; landing below 97% signals a grammar gap (word-numbers, exotic separators) that no classifier can compensate for. The 0.97-0.98 band is judged by inspecting the miss list.

**6. Output: printed per-vertical recall table plus `misses.csv` (chat_id, vertical, split, target, n_candidates, dialog excerpt).**
The miss list is the deliverable for the error taxonomy; the table is the verdict input.

## Risks / Trade-offs

- [Subsequence explosion on long digit runs ("1 600 000" style) → candidate count blowup] → Cap split depth (e.g., max 3 subseqs per run), deduplicate identical spans per dialog, and log candidate-count distribution; if the median dialog exceeds ~15 candidates, tighten.
- [Word-number vocabulary mined from targets leaks val into the generator] → Mine the vocabulary from train only; val word-numbers not in the train vocabulary are expected misses and will show up in the val miss list, which is the honest measurement.
- [Label noise caps measurable recall below 1.0] → Accept; the threshold is set against the public ~99.2% figure, not 1.0, and misses are inspected before judging the grammar.
- [Whitespace/placeholder tokens (`<PERSON_NAME-#0>`) inside spans shift exact match] → Placeholders never appear inside price spans in the EDA sample; if the miss list shows placeholder-adjacent misses, strip placeholder tokens from comparison as a documented post-hoc fix, not in v1.

## Migration Plan

Not applicable: analysis tooling, no deployment. Rollback is deleting the script. The script is read-only with respect to `data/`.

## Open Questions

- Whether the classifier stage should reuse this generator's candidate objects directly or re-import them as a library — decided at classifier-stage design time; does not change this change's scope.