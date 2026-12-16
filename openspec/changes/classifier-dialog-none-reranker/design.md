# Design

## Context

See `proposal.md - Why`. The current shipped classifier is the committed 34-column sklearn stack:

- `features.py` owns the label-free Stage 1 and Stage 2 blocks, the two fitted Stage 3 providers (`context_score`, `dialog_prior`), the external `encoder_score` column, and the Stage 4 derived block contract. `build_label_free_features` emits 31 hand-crafted columns; the default matrix has 34 columns and the classic matrix has 33.
- `classifier.py` trains `HistGradientBoostingClassifier` per candidate, selects one global threshold on OOF train, and applies `pick_answers` plus surface-style reconciliation. `predict.py` validates the v2 bundle and scores candidates live with the fine-tuned tiny2 encoder.
- The baseline is threshold `0.260626`, OOF official macro-F1 `0.8236` (`Goods 0.8919`, `Transport 0.8934`, `Realty 0.8390`, `Services 0.6701`). Validation is spent at `0.8169` and must not be evaluated by this change.
- `lightgbm 4.7.0` is installed in the environment for this experiment. Current code and spec still forbid importing it; the shipped path changes only if the gate passes.
- A read-only check on `scores/tiny2_oof_train.csv` showed per-dialog maximum encoder score has AUC `0.9678` for priced versus NONE dialogs, so the residual false-price cases are in the difficult overlap rather than in trivially low-score NONE dialogs.

## Goals / Non-Goals

**Goals:**

- Add five label-free dialog-relative features without changing the existing 34 ordered columns.
- Build one option table per dialog with candidate rows plus exactly one synthetic `NONE` option and train a LightGBM listwise reranker on OOF train only.
- Keep the single global threshold protocol by selecting one margin threshold on candidate-minus-`NONE` scores.
- Make adoption conditional on a fixed-margin OOF gate and preserve the sklearn 34-column baseline as the rollback state.

**Non-Goals:**

- No encoder retraining, score-table regeneration, or encoder replacement.
- No candidate grammar change, new hand-crafted lexical block, or surface-style rule change.
- No per-vertical threshold, validation evaluation, or new answer output format.
- No LightGBM dependency in the classic fallback path.

## Decisions

### 1. Five Stage 4 dialog-relative candidate features

A new `dialog_relative` BlockSpec with stage `4`, scope `candidate`, provenance `derived`, and `requires_columns=("encoder_score",)` produces these five columns in this order after the existing 34 columns:

- `encoder_rank_frac`: fraction of the dialog's other candidates with a lower encoder score; `0.5` when the dialog has one candidate, matching the existing `value_rank_frac` convention.
- `encoder_margin_max`: candidate encoder score minus the dialog maximum encoder score, so the top candidate is `0.0` and others are negative.
- `dialog_max_encoder_score`: the dialog maximum encoder score broadcast to every candidate.
- `dialog_encoder_top2_gap`: dialog maximum minus the second-highest encoder score, using `0.0` as the missing second score for a one-candidate dialog, broadcast to every candidate.
- `dialog_candidate_count_log`: `log1p` of the dialog's candidate count.

The default candidate matrix grows from 34 to 39 columns in the order `34 existing columns + 5 dialog-relative columns`. The classic resolution skips the new block because `encoder_score` is unavailable, keeping 33 columns. The block is label-free and deterministic, and the existing 31-column label-free prefix and its fixture hash stay unchanged.

Alternative considered: put the relative features in Stage 2. That is impossible under registry dependency resolution because they require the Stage 3 external `encoder_score` column. Stage 4 is the existing mechanism for derived features depending on fitted or external columns.

### 2. Option table with one synthetic NONE row per dialog

A shared label-free assembly function builds model option rows from the candidate matrix and the dialog batch:

- Every candidate row keeps all 39 candidate columns and gets `is_none_option=0`.
- Every dialog with at least one candidate gets exactly one `NONE` row with `is_none_option=1`. Its candidate-local fields are marked unavailable (`NaN`) rather than filled with fake values. Its dialog-level fields are `dialog_prior`, `dialog_max_encoder_score`, `dialog_encoder_top2_gap`, and `dialog_candidate_count_log`.
- The model feature order is the 39 candidate columns plus `is_none_option` as the final option indicator.
- Candidate-less dialogs build no option rows and keep the existing early `NONE` answer.

Training labels put exactly one positive option in each dialog: the exact-match candidate for a priced dialog, or the `NONE` option for a `NONE` dialog. Priced dialogs whose target is absent from the generated candidates have zero positive option rows, so they are excluded from listwise training groups and their excluded count is reported; they remain in evaluation and prediction. The option assembly never reads targets for its feature values.

Alternative considered: keep the old per-candidate label table and add a separate dialog-level gate. That would either use two thresholds, which conflicts with the single global threshold requirement, or require a second model whose gate score is not integrated into candidate selection. The explicit option row makes the priced-versus-`NONE` competition part of one model and one threshold.

### 3. Listwise scorer, relative score, and single margin threshold

The experiment uses LightGBM `4.7.0` with `LGBMRanker(objective="lambdarank")`, `n_estimators=300`, `learning_rate=0.06`, `random_state=42`, and dialog `group` ids. These settings mirror the baseline iteration budget and learning rate; no hyperparameter search is part of this change. Each option row receives a scalar rank score. For a dialog with candidates, the candidate relative score is `s(candidate) - s(NONE)`; the top candidate is answered when its relative score exceeds the single global margin threshold, otherwise the answer is `NONE`. The existing `pick_answers` and surface reconciliation operate on these relative candidate scores with no selection-rule change beyond the score definition, and the existing threshold sweep selects the single global margin threshold on OOF train.

The classic path keeps `HistGradientBoostingClassifier` and the existing [0, 1] probability contract. The listwise path exposes relative scores that may be negative. This requires a deliberate spec modification rather than pretending raw rank scores are probabilities.

Alternative considered: use `LGBMClassifier` probabilities on candidate rows and a separate NONE classifier. That separates the two decisions and makes comparison between candidate and NONE awkward. The ranker with an explicit NONE row directly optimizes option ordering within each dialog.

### 4. Experiment and pre-registered gate

The measurement stays train-only and uses the existing dialog-grouped 5-fold `GroupKFold` by `chat_id`:

1. Reproduce the 34-column sklearn baseline: threshold `0.260626`, OOF macro `0.8236`.
2. Run a LightGBM binary `LGBMClassifier` control on the same candidate matrix and folds to measure the library effect separately from the listwise objective.
3. Run the listwise `LGBMRanker` with the option table, fixed decision margin `0` (choose the best candidate only when its score beats NONE), and report the selected global margin threshold as a secondary check.
4. Add three pure-noise option features through the same option-table mechanism and measure their fixed-margin cost.
5. Run a paired bootstrap over dialogs at fixed margin `0` and repeat fold reassignment for seeds `20261213`, `20261214`, and `20261215` using dialog-level `StratifiedGroupKFold(shuffle=True)` and re-derived OOF features.

Primary gate: official OOF macro at fixed margin `0` must improve on baseline `0.8236` by at least `+0.005`, no vertical may drop more than `0.003`, the paired bootstrap direction must stay positive, and the fold-seed check must keep the positive direction. The selected global margin must also be at least baseline for interpretation. If the gate fails, no validation run is made and the experiment is reverted.

Alternative considered: judge only the selected global margin. The ownership experiment showed an own-threshold gain can reverse at a fixed threshold, so the un-tuned margin `0` is the primary bar and the selected margin is secondary.

### 5. Conditional LightGBM switch and bundle v3

LightGBM remains an experiment dependency until the gate passes. During the experiment it is imported only in the experimental runner and never in the sklearn baseline path.

If the gate passes:

- `classifier.py` imports LightGBM lazily for the default listwise path and no longer asserts that LightGBM is absent there; the classic fallback still runs without importing LightGBM. `xgboost`, `catboost`, and GPU remain forbidden.
- `features.py` exposes the 39-column candidate matrix and shared option assembly. `classifier.py` persists the fitted `LGBMRanker` plus option-feature metadata and the frozen global margin threshold in `price-prediction-bundle-v3`; `predict.py` validates the new schema, builds the option table from live encoder scores, and applies the reranker. Version 2 bundles are rejected with a rebuild message.
- The accepted bundle is rebuilt into `artifacts/tiny2-listwise`; `artifacts/tiny2-34` stays untouched for rollback.
- `HANDOFF.md` and the change measurements note record the accepted configuration, and `openspec validate "classifier-dialog-none-reranker"` passes.

If the gate fails:

- Record the measured negative in `measurements.md`, revert the block, option table, and reranker experiment code, restore the LightGBM import assertion, and keep the 34-column sklearn baseline and `artifacts/tiny2-34` untouched.
- Verify `python3 classifier.py --train-only` reproduces threshold `0.260626`, OOF `0.8236`, and 34 columns, and that the untouched bundle predicts the original `answer.csv` byte-for-byte.

## Risks / Trade-offs

- [Listwise objective overfits OOF] -> Fixed decision margin `0` is the primary gate, with noise option features, paired bootstrap, three fold seeds, and no validation run.
- [Synthetic NONE row with missing candidate features behaves like a trivial shortcut] -> Keep `NONE` row features explicit (`is_none_option`, dialog-level broadcasts, missing candidate-local fields), add fixture checks for priced and NONE dialogs, and compare against noise control.
- [Priced dialogs with missed targets have no positive option] -> Exclude them from listwise training groups, report the count, and keep them in evaluation.
- [Raw rank scores are not calibrated probabilities] -> Make the scoring-contract change explicit in the delta spec, use relative candidate-minus-NONE scores, and keep one global margin threshold on OOF train.
- [Bundle format break affects prediction] -> Keep `artifacts/tiny2-34` unchanged, reject old v2 bundles with a rebuild message, and rebuild into a new directory only if accepted.
- [Current spec and code forbid LightGBM] -> Treat LightGBM as experimental until the gate; only update the spec and remove the runtime assertion in the accepted branch.
- [Validation budget could be re-spent] -> Every experiment command uses `--train-only` or the train-only measurement runner; validation remains spent at `0.8169` unless a separate decision budgets it.

## Migration Plan

1. Add the Stage 4 `dialog_relative` block, option-row assembly, fixtures, and selfchecks for 39-column default and 33-column classic resolution.
2. Run the baseline reproduction and the LightGBM binary control, then the listwise NONE-option OOF experiment with fixed margin `0`, selected margin, noise control, paired bootstrap, and three fold seeds.
3. Apply the gate. On success, switch the default path and bundle to LightGBM listwise v3, rebuild `artifacts/tiny2-listwise`, run prediction selfchecks and smoke checks, and update documentation. On failure, revert the experiment, verify baseline reproduction, and keep `artifacts/tiny2-34` untouched.
4. Rollback on a shipped regression is removing the dialog-relative block and listwise reranker changes, restoring the LightGBM import assertion, and restoring `artifacts/tiny2-34`; score tables, encoder checkpoint, and data stay unchanged.
