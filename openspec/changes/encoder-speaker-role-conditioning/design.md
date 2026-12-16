# Design

## Context

See `proposal.md - Why`. `bert_span_scorer.py` builds the encoder text with `assemble_dialog(msgs)`, which joins every message's `text` with `"\n"` and returns each message's character span. `dialog_records` converts buyer-side candidates from message-local offsets into dialog-global offsets for truncation and token overlap, while the emitted score table keeps the message-local `span_start`/`span_end` join key. `SpanScorer` pools final-layer states of tokens overlapping the candidate range and scores all candidates of a dialog in one encoding pass.

The current shipped classifier is the 29-column tiny2 configuration, threshold `0.250790`, OOF official macro-F1 `0.8257`. Validation was not evaluated for this configuration; the historical `0.8169` belongs to the earlier 34-column configuration. Existing score tables (`scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`), `models/tiny2_fulltrain.pt`, and `artifacts/tiny2-29` must remain untouched until a role-conditioned configuration clears its OOF gate.

## Goals / Non-Goals

**Goals:**

- Make speaker roles visible in the single dialog encoding pass for both supported encoders.
- Preserve every score-table join key and the one-score-per-candidate table schema.
- Measure role conditioning on the current candidate set with OOF train only and adopt it only if it clears the pre-registered gate.

**Non-Goals:**

- No candidate-generation, classifier-feature, dependency, algorithm, threshold, or model-family change.
- No placeholder rewriting or tokenizer vocabulary expansion in this change.
- No validation evaluation for the role experiment; validation runs only once for a final accepted configuration.

## Decisions

### 1. Russian role word prefixes mark each message

`assemble_dialog` adds a literal prefix before each message's text: `Покупатель: ` when `side` is `False` and `Продавец: ` when `side` is `True`. Using pretrained Russian words avoids adding special tokens and resizing the encoder embedding table. The tokenizer already represents these words as subword tokens, so both tiny2 and ModernBERT work through the same code path.

Alternative considered: add `[BUYER]` and `[SELLER]` special tokens. That would require resizing the vocabulary and training new embeddings in every fold, with a larger checkpoint and a training-state mismatch for the pretrained model.

### 2. Message-local locations remain the join key

The returned message spans point to the original message text after its role prefix, not to the prefix itself. `dialog_records` continues to compute global candidate offsets from each message's text start, so role prefixes shift global offsets without changing `msg_index`, `local_start`, or `local_end`. Truncation and `remap_record` operate on the prefixed dialog coordinates, and `score_examples` continues to write the message-local pair. Selfcheck fixtures must prove that a candidate inside a prefixed message keeps the same local join key and that prefixes are present in the assembled text.

### 3. Role markers count toward the encoder ceiling

The single encoding pass still respects the selected encoder ceiling. Role prefixes become part of the assembled dialog and increase the token count by roughly three to four tokens per message. A dialog that crosses the ceiling remains truncated by the existing stated head-plus-tail rule, and the truncation report continues to count such dialogs. The role marker is part of the encoded text, so a truncation cut may remove a marker along with its message; no special prefix preservation rule is added.

### 4. Measure on the current tiny2 candidate set first

Add an explicit role-marker option to the encoder path and use it to produce a new OOF table at a new path, for example `scores/tiny2_role_oof_train.csv`, without overwriting existing tables. Evaluate through the existing classifier fixed-threshold OOF protocol at `0.250790`: report official macro-F1 and the four per-vertical F1 values, paired bootstrap over dialogs, and three fold-seed runs. The pre-registered gate is the same shape used by the previous classifier experiment: macro gain at least `+0.005` at the fixed threshold, no vertical drop over `0.003`, positive bootstrap direction, and positive fold-seed direction. If tiny2 passes, build the role-conditioned full-train checkpoint, validation table, and prediction bundle, then apply the once-per-configuration validation budget. If it fails, keep the shipped tiny2-29 path untouched and record the measured negative.

Alternative considered: run ModernBERT directly. Tiny2 on the current candidate set is cheaper and isolates the input-format change; the same role prefix path is shared by ModernBERT when its adoption is decided separately.

## Risks / Trade-offs

- Extra prefix tokens may push a few more tiny2 dialogs past the 2048-token ceiling and into head-plus-tail truncation → report `truncated` and `hard_trim` counts in the OOF log; ModernBERT at 8192 has ample headroom.
- A role marker inside truncated text can be cut while its message text remains → keep the documented existing truncation rule and report counts rather than inventing a second rule.
- Prefix wording affects tokenization and learned behavior → fix the literal wording in selfchecks before any GPU run and reuse it unchanged across train and scoring.
- Old parity checks compare live scores against pre-role tables and will disagree by design → compare role-conditioned scoring against a role-conditioned table and keep old tables unchanged for rollback.
- A measured gain could reflect token budget or classifier threshold movement → compare at the fixed `0.250790` threshold and keep the official-metric selection protocol unchanged.

## Migration Plan

1. Add the role-marker option and offset-preserving assembly with selfchecks on CPU.
2. Generate a new role-conditioned OOF table on Colab or a free GPU, leaving `scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` unchanged.
3. Run the fixed-threshold OOF gate and record the result in `measurements.md`.
4. On success, build the role-conditioned full-train checkpoint, validation table, and bundle, run prediction selfchecks, and evaluate validation once with the frozen threshold. On failure, keep the existing tiny2-29 configuration and artifacts as the shipped path and keep the experiment note in the change directory.
