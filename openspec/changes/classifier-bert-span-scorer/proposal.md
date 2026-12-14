# Proposal

## Why

The residual error is one dominant class: 2,162 OOF train dialogs where the pipeline answers a price while the gold answer is `NONE`, and 811 of those (38%) are Services, the weakest vertical at 0.6312 val F1. The feature-column lever for that class is now measured and exhausted: the `classifier-false-price-residual` change landed between 0.7430 and 0.7527 OOF macro-F1 on every variant against the shipped 0.7529, so neither extra columns nor grammar suppression moved the metric. What is left are contextual judgements that hand-written vocabularies cannot express: whether a number is the buyer's own offer, whether the seller refused a quote, whether "25" belongs to "25 февраля". The archived classic-stack design already reserved a slot for a model score column stacked into the same GBM, and the position-aware candidate export already exposes the character offsets such a scorer needs, so the increment lands without restructuring the pipeline.

## What Changes

- Add a root-level `bert_span_scorer.py` that fine-tunes a Russian encoder on Colab and emits one score per candidate, keyed by `chat_id`, message index, and the span's character offsets.
- Measure two encoders on the OOF train loop and ship the winner: `cointegrated/rubert-tiny2` (3 layers, 312 hidden, 2048 positions, 12M parameters) and `deepvk/RuModernBERT-base` (22 layers, 768 hidden, 8192 context, 150M parameters, the Russian member of the ModernBERT family, pretrained on about 2 trillion tokens of Russian, English and code including social media), using the `patched-tokenizer` revision that encodes six common Russian lowercase letters as single tokens.
- Encode each whole dialog in one pass at that encoder's own ceiling, 2048 for tiny2 and 8192 for RuModernBERT, and pool token states over each candidate's offsets so all of a dialog's candidates are scored in that one pass. Measured on the 19,876 train dialogs, 3 exceed tiny2's ceiling and none exceeds RuModernBERT's, so head-plus-tail truncation stays only as a fallback for those.
- Pool tokens that overlap the candidate's character range rather than tokens contained inside it: 47.71% of the 39,412 train candidates have no token fully contained in their range under RuModernBERT and 9.96% under tiny2, while overlap covers every candidate.
- Have `classifier.py` consume the scores as exactly one extra column, taking the matrix from 31 to 32 columns, through the same out-of-fold and full-fit split the two TF-IDF columns already use.
- Change nothing else observable: the candidate grammar, the single global threshold (0.016413), the surface-style reconciliation, the verbatim span output, and the once-per-config validation protocol all stay as they are.

## Capabilities

### New Capabilities
- `transformer-span-scorer`: Colab fine-tuning of a Russian encoder over dialogs and the score-table export contract that carries one score per candidate, including the out-of-fold rule for train-side scores and the leakage boundary between fitted artifacts and the validation split.

### Modified Capabilities
- `candidate-classification`: per-candidate scoring gains a transformer score column, and that column SHALL be produced out-of-fold on the train side so no validation or same-fold training information reaches the GBM.

## Impact

- **Code**: new `bert_span_scorer.py` at repo root; `classifier.py` gains a score-table join in `build_dataset` and `add_stage2`, plus a `FEATURES`-adjacent column name; no change to `candidate_recall.py`.
- **Dependencies**: `torch 2.13.0+cu130`, `transformers 5.22.1`, and `datasets 5.1.0` are installed locally but training runs on Colab, because the local GPU holds 23.0 of 24.5 GB behind the inference server. Both chosen encoders are now cached in the local Hugging Face cache, with the RuModernBERT weights verified to load and run a span-pooling forward pass on CPU, so the tokenizer and offset machinery can be checked without a GPU. The classifier itself stays sklearn-only and the lightgbm/xgboost/catboost import assertion in `main` stays intact.
- **Measurement**: validation is spent for every config tried so far, so both encoders are tuned and compared on the OOF train loop only. Each config gets its own single validation run when it is declared final, per the existing protocol.
- **Tracking**: the run logs to the existing MLflow experiment `avito-price-classifier` with the encoder name, pooling configuration, and the resulting OOF per-vertical F1s.
- **Out of scope**: producing `answer.csv` for `test.csv` (no code path for it exists yet and it stays a separate change), replacing the rule-based candidate generator, per-vertical thresholds, and any numeric rewriting of spans.
- **Dropped candidate**: `DeepPavlov/rubert-base-cased-conversational` was the original dialogue-pretrained option and is removed. It ships no `tokenizer.json`, only `vocab.txt`, so `AutoTokenizer.from_pretrained` fails on transformers 5.22, and constructing a fast tokenizer from that `vocab.txt` returned `[UNK]` for every token. Character offsets are required by this design, so the checkpoint would have needed a tokenizer conversion before any measurement.