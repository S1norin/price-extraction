# Design (role-marker-submission)

## Context

See `proposal.md - Why`. The current shipped configuration is `artifacts/tiny2-29` with unprefixed tiny2 scoring, threshold `0.250790`, and OOF official macro-F1 `0.8257`. The role-conditioned OOF table `scores/tiny2_role_oof_train.csv` already exists on the same 39,294 candidate locations. At the fixed gate threshold `0.250790` it scores `0.8236`, while its own OOF-selected threshold `0.311380` scores `0.8269` with Goods `0.8957`, Transport `0.9010`, Realty `0.8430`, and Services `0.6679`. The role input also increases truncation to 6 dialogs / 13 `cls_fallback` candidates versus 3 / 8 for the shipped table.

The original `encoder-speaker-role-conditioning` change recorded the fixed-threshold failure and kept the role table as an ignored measurement artifact. This change keeps that historical record intact and implements the later explicit user decision to ship the role-conditioned configuration at its own OOF-selected threshold and evaluate validation once.

`bert_span_scorer.py` already supports `--role-markers` for OOF, full-train validation, and split scoring. The missing pieces are the full-train role checkpoint, role validation table, a role-aware bundle contract, role-mode live prediction, a role bundle, the regenerated answer file, and updated evidence documentation.

## Goals / Non-Goals

**Goals:**

- Make the role-conditioned `tiny2-29` configuration the current submission path while keeping the old unprefixed `tiny2-29` artifacts loadable and reproducible for rollback.
- Record role-marker mode in the bundle manifest and apply it consistently during live prediction, including parity verification against the matching role validation table.
- Record the gate waiver, single validation evaluation, artifact provenance, and rollback state in measurements and presentation documents.

**Non-Goals:**

- No change to candidate generation, feature columns, the official metric, answer selection, surface reconciliation, model family, or dependencies.
- No change to the original `encoder-speaker-role-conditioning` measurements or its failed fixed-threshold decision.
- No validation-driven tuning, no ModernBERT adoption, no morphology parser restoration, and no overwriting of shipped tiny2 tables, checkpoint, or bundle.

## Decisions

### 1. Extend the v2 manifest with an optional role-marker flag inside `encoder`

The bundle manifest gains an optional boolean field, `encoder.role_markers`, recording whether live scoring must prefix messages with the buyer and seller role markers. A missing field defaults to `false`, so `artifacts/tiny2-29` remains valid and keeps unprefixed scoring. `predict.py` validates the field as an optional boolean, preserves it in the normalized manifest, and passes it to `score_dialogs(..., role_markers=...)`.

Alternative considered: bump to `price-prediction-bundle-v3`. Rejected because it would reject the existing shipped bundle and add migration work for no behavioral gain. The input mode is a compatible extension of the existing encoder identity block.

### 2. The classifier records role mode only for encoder artifact saving

`classifier.py` gains a `--role-markers` flag for encoder-backed artifact saving. It conflicts with `--classic`, is rejected without `--save-artifacts` (an inert flag would be misleading), and only writes `encoder.role_markers = true` into the saved manifest. The classifier itself never runs an encoder; complete train-only and train+val runs using role tables do not need the flag because the role scores are already in the joined CSV tables.

Alternative considered: pass `--role-markers` globally to classifier runs. Rejected because it would have no effect on threshold selection or metrics and would violate the project's existing strict rejection of inert CLI flags.

### 3. Generate role full-train artifacts with explicit paths

The full-train role encoder and role validation table come from the existing scorer path:

```bash
python bert_span_scorer.py --val tiny2 --role-markers \
  --out scores/tiny2_role_val.csv \
  --save-model models/tiny2_role_fulltrain.pt
```

Both paths must be passed explicitly. The default `--out` and `--save-model` values would overwrite `scores/tiny2_val.csv` and `models/tiny2_fulltrain.pt`. Training uses the existing early-stopping slice from train and never reads validation targets. The role validation table preserves the existing schema, message-local join keys, and fold/encoder fields, and is written to a new path.

### 4. Build a separate role bundle and current answer file

The current role bundle is saved under a new directory, `artifacts/tiny2-role-29`, using:

```bash
python classifier.py --train-only \
  --role-markers \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-model models/tiny2_role_fulltrain.pt \
  --save-artifacts artifacts/tiny2-role-29
```

The classifier selects the threshold on the role OOF table under the existing threshold search protocol. The expected frozen threshold is `0.311380` and the expected OOF official macro-F1 is `0.8269`; the run must stop for investigation if either differs. Saving artifacts remains train-only and does not read validation.

A temporary role answer file is generated with `predict.py` and verified before replacing root `answer.csv`. The old `answer.csv` remains reproducible from `artifacts/tiny2-29`, and its hash is recorded before replacement. `artifacts/tiny2-29`, `models/tiny2_fulltrain.pt`, `scores/tiny2_oof_train.csv`, and `scores/tiny2_val.csv` stay untouched.

Alternative considered: overwrite `artifacts/tiny2-29`. Rejected because rollback and comparison need the old bundle, and the role bundle must carry a different manifest input mode.

### 5. Freeze threshold once and evaluate validation once

After the role bundle artifacts are verified, run the full classifier path with the role OOF table and role validation table:

```bash
python classifier.py \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-val-scores scores/tiny2_role_val.csv
```

The threshold is selected from role OOF scores exactly as in the bundle build and must remain `0.311380`. The validation split is scored once with that frozen threshold and the official per-vertical and macro results are recorded as-is in `measurements.md`, regardless of whether they exceed prior historical numbers. The validation result is reporting evidence, not a tuning signal; no threshold or configuration changes follow from it.

### 6. Parity and selfchecks cover both input modes

`bert_span_scorer.py` parity checking gains role-marker support so a role-configured checkpoint can be compared with `scores/tiny2_role_val.csv` using prefixed dialogs. `predict.py` selfchecks cover:
- an old manifest without the field defaults to unprefixed scoring;
- a role manifest records and passes the flag to live scoring;
- a role-mode live score matches the role validation table on a sample;
- invalid role-marker values are rejected with a clear manifest error.

The existing unprefixed parity check against `scores/tiny2_val.csv` and `models/tiny2_fulltrain.pt` remains valid and unchanged.

### 7. Preserve the historical negative and document the waiver

The original `encoder-speaker-role-conditioning` change remains the record of the fixed-threshold gate failure. The new change records the explicit waiver in its own `measurements.md`, including both OOF points (`0.8236` at fixed `0.250790` and `0.8269` at own `0.311380`), the bootstrap interval spanning zero, the Services movement, and the role truncation counts. `HANDOFF.md`, `architecture.md`, and the report notebooks are updated to present the role configuration as the current submission with that context visible, plus the single validation result and rollback paths.

## Risks / Trade-offs

- **Post-hoc threshold and pre-registered gate waiver are easy to hide in a headline** -> record both OOF points, the CI, and the waiver in `measurements.md`, `HANDOFF.md`, `architecture.md`, and notebooks `00`, `04`, and `06`.
- **Role table and checkpoint share the encoder name `tiny2` with the unprefixed files** -> use explicit role filenames, record hashes, and verify live role scoring parity against `scores/tiny2_role_val.csv` before generating the submission answer.
- **Running the scorer without explicit paths could overwrite shipped tiny2 artifacts** -> always pass `--out scores/tiny2_role_val.csv` and `--save-model models/tiny2_role_fulltrain.pt`; verify old file hashes before and after.
- **Role-mode bundle could accidentally be loaded by unprefixed prediction** -> validate and propagate `encoder.role_markers` in `predict.py`, test both modes in selfchecks, and add a role parity check.
- **Validation could come back below expectations** -> freeze threshold and configuration before the one-shot run, report the result as-is, and do not retune or re-evaluate.
- **Role prefixes increase truncation** -> report the 6 dialogs / 13 `cls_fallback` counts in measurements and notebook comparison; do not change the truncation rule in this change.
- **Colab or GPU contention with the local LLM** -> run full-train role scoring on Colab T4 as before; the classifier and prediction checks remain CPU-only.

## Migration Plan

1. Add the manifest field, classifier save flag, prediction propagation, and role-mode parity/selfcheck coverage while keeping old bundle behavior unchanged.
2. Run the full-train role scorer with explicit artifact paths on Colab T4 and verify the new table/checkpoint hashes and old file hashes.
3. Build `artifacts/tiny2-role-29`, verify threshold `0.311380` and OOF `0.8269`, generate and verify the role answer, and replace root `answer.csv`.
4. Run the one-shot validation evaluation at frozen threshold `0.311380` and record the result.
5. Update `HANDOFF.md`, `architecture.md`, `notebooks/_common.py`, and the report notebooks, then run all notebook and module selfchecks plus rollback verification against the old bundle and old hashes.

Rollback: keep `artifacts/tiny2-29`, `models/tiny2_fulltrain.pt`, `scores/tiny2_oof_train.csv`, and `scores/tiny2_val.csv` untouched. The old `answer.csv` can be regenerated from the old bundle, and the historical role measurement remains in `encoder-speaker-role-conditioning/measurements.md`.

## Open Questions

- The single validation score of the role configuration is unknown until the frozen-threshold run. It is recorded as evidence and does not change the selected configuration or threshold.
