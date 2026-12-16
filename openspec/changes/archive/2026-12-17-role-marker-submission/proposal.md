# Proposal (role-marker-submission)

## Why

The role-conditioned encoder has an explicit presentation advantage and its own OOF-selected threshold `0.311380` reaches official macro-F1 `0.8269` on the 29-column matrix, slightly above the shipped unprefixed `tiny2-29` score `0.8257`. The project now wants this role-conditioned configuration to be presented and submitted as the main solution.

The role experiment originally failed the pre-registered fixed-threshold gate at `0.250790` (`0.8236`, Services `-0.0096`, bootstrap CI spanning zero, 2/3 fold seeds positive). The role OOF score table exists, but the full-train role checkpoint, role validation table, role-aware prediction bundle, and role-generated `answer.csv` do not. The prediction contract also has no way to carry role-marker mode, so a role-trained checkpoint loaded by the current predictor would score unprefixed dialogs and disagree with its training input.

## What Changes

- **Record an explicit gate waiver**: adopt role-conditioned `tiny2-29` with its OOF-selected threshold `0.311380` as the main submission configuration. Record the fixed-threshold negative result and the post-hoc threshold status alongside the acceptance decision, without mutating the historical negative record in `encoder-speaker-role-conditioning`.
- **Make role-marker mode part of the prediction contract**: extend the v2 bundle manifest with an optional boolean field recording whether live encoder scoring applies speaker-role markers, defaulting to `false` for existing bundles. Validate the field in `predict.py`, pass it to live encoder scoring, and add an encoder-mode flag to `classifier.py` artifact saving so a role bundle records the mode. Existing `artifacts/tiny2-29` must remain loadable and keep using unprefixed scoring.
- **Create role encoder artifacts without overwriting shipped files**: train the full-train role encoder from `bert_span_scorer.py --val tiny2 --role-markers` with explicit output paths for `models/tiny2_role_fulltrain.pt` and `scores/tiny2_role_val.csv`. Keep `models/tiny2_fulltrain.pt`, `scores/tiny2_oof_train.csv`, and `scores/tiny2_val.csv` untouched.
- **Build the role submission artifacts**: build a new role-aware prediction bundle from `scores/tiny2_role_oof_train.csv` and `models/tiny2_role_fulltrain.pt`, using the existing 29-column feature matrix. Verify its threshold is `0.311380` and its OOF official macro-F1 is `0.8269` with Goods `0.8957`, Transport `0.9010`, Realty `0.8430`, Services `0.6679`. Regenerate `answer.csv` from this bundle.
- **Evaluate validation once for the final role configuration**: run the train+validation classifier path with the role OOF and role validation tables and frozen threshold `0.311380`. Record the single official validation macro-F1 and per-vertical scores as reported evidence, without using them to retune the threshold or configuration.
- **Update presentation and operational docs**: update `HANDOFF.md`, `architecture.md`, and the report notebooks so the role submission, its waiver, OOF evidence, one-shot validation result, artifact provenance, and rollback state are represented consistently. Keep `artifacts/tiny2-29` and the old answer reproducible for rollback.
- **Out of scope**: no candidate-generation or feature changes, no morphology parser restoration, no ModernBERT adoption, no model-family or dependency change, no threshold-selection algorithm change, and no overwrite of shipped tiny2 tables, checkpoint, bundle, or historical role measurement files.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `transformer-span-scorer`: require the speaker-role marker input mode to be explicit and consistent between full-train validation scoring and role score-table generation, while preserving candidate location keys, score-table schema, and truncation reporting.
- `price-prediction`: require the bundle manifest to carry the encoder role-marker mode and require live prediction to apply the same role-marker format when enabled, with old bundles defaulting to unprefixed scoring and role parity checked against the role validation table.
- `candidate-classification`: require the classifier to accept and record the role-marker mode during encoder artifact saving, reject conflicting classic/role combinations, and preserve the existing threshold selection and validation-once protocol.

## Impact

- Code: `classifier.py` (role-mode flag and manifest propagation), `predict.py` (manifest validation and role-marker live scoring), `bert_span_scorer.py` (only if role parity/selfcheck wiring needs an explicit option; existing `--role-markers` behavior stays), and selfchecks.
- Artifacts: new ignored files `models/tiny2_role_fulltrain.pt`, `scores/tiny2_role_val.csv`, and a new role bundle directory (`artifacts/tiny2-role-29`), plus regenerated root `answer.csv`. Existing `models/tiny2_fulltrain.pt`, `scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`, and `artifacts/tiny2-29` stay unchanged for rollback.
- Specs: delta specs for `transformer-span-scorer`, `price-prediction`, and `candidate-classification`.
- Docs and notebooks: `HANDOFF.md`, `architecture.md`, `notebooks/_common.py`, and the affected report notebooks (`00_overview`, `03_features` if manifest details change, `04_bert_models`, `05_pipeline`, `06_experiments`).
- Validation: exactly one official validation evaluation for the role configuration; no validation-driven tuning.
- Dependencies: no new packages; Colab T4 or an equivalent free GPU is needed only to train the full-train role checkpoint.
