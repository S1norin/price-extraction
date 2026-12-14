# Design

## Context

See proposal.md for motivation. The state that shapes this design:

- `candidate_recall.py` already produces every candidate with its location through `dialog_candidates_pos`, which yields `(span, msg_index, span_start, span_end)`. Recall is 0.9810 on train and 0.9763 on val, and the spec locks those numbers as a floor.
- `classifier.py` builds one matrix row per candidate through `build_dataset`, appends two TF-IDF columns through `add_stage2`, and reaches 31 columns. It already splits out-of-fold and full-fit paths for those columns (`context_score_oof` / `context_score_fullfit`), which is the pattern the new column follows.
- Measured data shape on 2026-12-13: train holds 19,876 dialogs and 39,412 candidates, val holds 3,621 dialogs and 6,429 candidates. Dialog character length is median 166, p90 759, p99 2,156 on train. Candidates per dialog are median 1, p90 5, p99 12, max 49.
- Label shape: 6,778 of 19,876 train dialogs are priced, so roughly 6,650 of the 39,412 candidate rows are positive (about 17%). Services is data-starved, with 560 priced train dialogs out of 4,356, which is the vertical at 0.6312 val F1.
- Constraints: the classifier stays sklearn-only with the lightgbm/xgboost/catboost import assertion intact, `data/` is read-only, the pipeline stays a single root-level file, the local GPU holds 23.0 of 24.5 GB behind the inference server, and validation is spent for every config tried so far.

## Goals / Non-Goals

**Goals:**

- One extra score column that lets the GBM weigh contextual negotiation signals, without touching the candidate grammar, the threshold protocol, or the reconciliation rule.
- A ship decision taken on out-of-fold train signal alone, so the validation split stays intact for the final configuration.
- A reproducible boundary: the score table is a file, so the encoder never has to exist where the classifier runs.

**Non-Goals:**

- No change to `candidate_recall.py`, its grammar, or its recall numbers.
- No per-vertical thresholds, no numeric rewriting of spans, no second model stacked on the answer instead of the feature.
- No `answer.csv` production for `test.csv`; that stays a separate change.
- No LLM prompting route and no zero-shot NER route, both rejected below.

## Decisions

### 1. Two encoders, measured, one ships

`cointegrated/rubert-tiny2` (3 layers, 312 hidden, 2048 positions, vocab 83,828, 12M parameters) and `deepvk/RuModernBERT-base` (22 layers, 768 hidden, 8192 context, vocab 50,368, 150M parameters, the Russian member of the ModernBERT family from arXiv 2412.13663, pretrained on about 2 trillion tokens of Russian, English and code including social media) are wired behind one `--encoder` parameter. The pair brackets the cost range: tiny2 is the cheap baseline that may be enough for a 17%-positive binary label, and RuModernBERT is the capacity option with five years of architectural progress. RuModernBERT is used at its `patched-tokenizer` revision, which encodes six common Russian lowercase letters as single tokens and is the revision its authors recommend for tokenization-granularity-sensitive tasks.

`DeepPavlov/rubert-base-cased-conversational` was the original dialogue-pretrained option and is dropped. It ships no `tokenizer.json`, only `vocab.txt`, so `AutoTokenizer.from_pretrained` fails on the installed transformers 5.22, and building a fast tokenizer from that `vocab.txt` returned `[UNK]` for every token tested. Character offsets are load-bearing for this design, so that checkpoint would have needed a tokenizer conversion before a single score could be produced.

Other alternatives rejected: `ai-forever/ruBert-base` is a strong general Russian encoder with no dialogue or chat pretraining and an older architecture than RuModernBERT; `deepvk/RuModernBERT-small` (35M) would add a third point on the size curve but costs another Colab run for a question this change does not need answered; `Gherman/bert-base-NER-Russian` and the other Russian token-classification checkpoints are PER/LOC/ORG taggers with no money or price label; GLiNER-style zero-shot schema NER needs a new dependency and puts verbatim-span fidelity at risk on an exact-match metric; LLM prompting is the wrong cost shape for a fixed-label task, which arXiv 2602.06370 measures as one to two orders of magnitude more expensive than a fine-tuned encoder at equal or worse macro-F1.

### 2. One encoding pass per dialog at the encoder's own ceiling, no truncation in practice

Each dialog is encoded once and every candidate's score is read out of that pass, because 39,412 candidates collapse to 19,876 encodings and a per-candidate cross-encoder would multiply the epoch cost for a signal the GBM can combine itself.

The maximum sequence length is the selected encoder's own ceiling rather than one shared value: 2048 for tiny2, which is its maximum position count, and 8192 for RuModernBERT. Measured on the 19,876 train dialogs, 3 exceed tiny2's ceiling and none exceeds RuModernBERT's, and on the 3,621 val dialogs the counts are 1 and 0. Whole dialogs therefore fit, and the 460 truncated dialogs and 848 unscoreable candidates that a 384-token limit would have produced on train disappear.

Head-plus-tail truncation is retained only as the fallback for those four dialogs, keeping the first `ceiling - tail` tokens and the last `tail` tokens joined by the separator, so the dialog ending that carries the hesitation signal is never the part lost. The scorer reports how many dialogs it truncated, and the expected number is zero or near-zero.

Alternatives rejected: one shared 2048 ceiling would truncate RuModernBERT dialogs that fit its 8192 context for no benefit; a fixed 384-token limit truncates 2.3% of train dialogs under tiny2 and creates an unscoreable-span failure mode for nothing; chunked encoding with max-pooling across chunks multiplies cost and needs a pooling choice the data cannot validate yet.

### 3. Span readout pools the tokens overlapping the candidate's range

Token states come from the final hidden layer, and the head is a small MLP over the concatenation of the mean-pooled states of the candidate's tokens and the `[CLS]` vector, ending in one sigmoid logit. Mean-pooling keeps the score span-specific, which a `[CLS]`-only logit would not be, since a dialog holds up to 49 candidates that must be told apart.

The tokens are those whose character range *overlaps* the candidate's range, not those fully contained inside it. Measured over the 39,412 train candidates, 47.71% have no token fully contained in their range under RuModernBERT and 9.96% under tiny2, because a number often shares a token with adjacent punctuation or a following word. Overlap covers 100% of candidates under both tokenizers, so a containment rule would silently drop nearly half the candidates from the score.

Alternatives rejected: containment pooling drops 47.71% or 9.96% of candidates depending on the encoder; a `[CLS]`-only logit cannot separate candidates from the same dialog; max-pooling is more sensitive to a single outlier token; a full cross-encoder head over `(dialog, span)` pairs is decision 2's rejected alternative.

### 4. The score table is the integration boundary, not an inline torch path

`bert_span_scorer.py` writes a CSV keyed by `chat_id`, message index, and offsets, carrying the score, the fold index, and the encoder name. `classifier.py` joins it and stays sklearn-only. This keeps the single-root-level-file convention for the pipeline, keeps the no-new-dependencies assertion true on the machine that runs the classifier, and makes the encoder reproducible from a file rather than from a live GPU session.

Alternatives rejected: importing torch inside `classifier.py` breaks the dependency constraint and the single-file convention; scoring on the fly from a checkpoint needs a GPU at inference and makes every classifier run depend on Colab; joint training of encoder and GBM is not expressible through the existing fold loop.

Because a table can go stale when the grammar changes, the classifier refuses to run when a candidate has no matching record, naming the missing location, instead of imputing a score. That is the scenario the spec adds.

### 5. Fold assignment is computed over dialogs and asserted equal in both processes

The encoder folds are `GroupKFold(5)` over the unique `chat_id` values of the train split in DataFrame order, exported per dialog in the table. `classifier.py` builds the same map over the same unique ids in the same order and asserts the two maps are identical before joining. Matching the existing row-level `GroupKFold` fold numbers is not required; what must hold is that no dialog straddles a fold boundary in either loop, which the existing assertions already check.

Alternatives rejected: letting the two processes derive folds independently risks a train-side score produced by a model that trained on the same dialog, which would leak and inflate the OOF number that drives the ship decision.

### 6. Early stopping uses a dialog-disjoint slice of the training fold

Each fold holds out 10% of its own training dialogs for early stopping. The evaluation fold is never used for stopping, and the out-of-fold score table is never used either, since stopping on it would tune the encoder against the metric the ship decision reads.

Alternatives rejected: a fixed epoch count risks under- or over-fitting across two very different model sizes; early stopping on the OOF split leaks the ship-decision signal.

### 7. Plain binary cross-entropy, no class weighting in the first pass

About 17% of candidate rows are positive, which is mild enough that weighting is a tuning knob rather than a fix, and the downstream global threshold already absorbs calibration drift. Per-encoder weighting is recorded as an open question rather than decided now.

### 8. Output location and provenance

The table is written to `scores/` at repo root, outside the read-only `data/`, named by encoder and fold set, and added to `.gitignore` since a 39,412-row table with provenance columns is regenerable. The filename and the in-file columns carry the encoder name so a run cannot be joined to the wrong model.

## Risks / Trade-offs

- **tiny2 may be too shallow for the contextual judgements that cause the false prices** → the conversational base is measured in the same change, and the ship decision is made on out-of-fold numbers rather than on model size or popularity.
- **Services has 560 priced train dialogs, so the encoder is data-starved exactly where the metric is worst** → per-vertical out-of-fold F1 is tracked from the first run, and Services is reported separately so a global gain that hides a Services regression cannot ship.
- **RuModernBERT's tokenizer segments candidate spans worse than tiny2's, so span states are noisier for the larger model** → the overlap rule in decision 3 covers every candidate under both tokenizers, and the containment ratio is reported per encoder so a segmentation effect can be told apart from a modelling effect.
- **Four dialogs exceed tiny2's 2048-token ceiling, so the truncation fallback still runs in practice for that encoder** → the fallback keeps the head and the tail, and the scorer reports the truncated count rather than assuming it is zero.
- **The increment may measure negative like the last one** → the change keeps the measured-negative record and the shipped config stays byte-identical, so rollback is dropping the join and returning to 0.7529 OOF and 0.7710 val.
- **Tuning on the OOF loop can overfit it, since five folds and many configs make the OOF number noisy** → the number of configurations is capped, every run is reported rather than only the best, and the val run stays single per config.
- **Truncation may cut the price out of a long dialog** → the truncated-dialog count is reported and checked against the miss list before any conclusion is drawn.
- **A stale score table can silently mis-join after a grammar change** → the missing-location refusal stops the run instead of imputing, and offsets rather than span text are the join key.
- **Colab session and weight downloads sit on the critical path, and no Russian weights exist locally** → the scorer is a plain script with pinned versions so a session can be re-provisioned, and the table it writes is committed-adjacent provenance rather than a live dependency.

## Migration Plan

1. Write `bert_span_scorer.py` and produce the train-side out-of-fold table for each encoder on Colab.
2. Join it in `classifier.py` behind an optional table argument, run `--train-only`, and read the OOF per-vertical F1s against the shipped 0.7529 baseline.
3. Repeat for the conversational encoder and pick the winner on out-of-fold signal only.
4. Produce the validation-side table from the full-train encoder, run validation exactly once for that configuration, and report against 0.7710 and the public non-BERT reference 0.817.
5. Rollback is removing the join: the classifier falls back to the 31-column matrix and reproduces the shipped numbers exactly.

## Open Questions

- Whether RuModernBERT should run at its `patched-tokenizer` revision or the main revision; the patched revision is the authors' recommendation for span-sensitive tasks and is the default here, but it needs its own weight download.
- Whether class weighting or focal loss helps on the 17%-positive candidate rows; a tuning knob decided after the first out-of-fold number.
- Whether a dialog-level price-presence head adds anything beyond the existing `dialog_prior` column; deferred, since it would be a second column and this change adds one.
- Whether the validation and test tables should be produced in the same Colab session as the train tables; deferred to the `answer.csv` change.