# Design

## Context

See proposal.md for the motivation. The state that shapes this design:

- `classifier.py` builds one feature dict per candidate inside `dialog_features`. The function already computes the dialog's normalized candidate values (`cand_vals`), the dialog maximum, `value_rank_frac`, `is_dialog_max`, `log_scale_gap` and `msg_pos_frac`. The matrix is 29 hand-crafted columns plus two TF-IDF columns plus an optional encoder column, so 32 columns in the shipped configuration.
- On the 797 priced train dialogs with two or more candidates above 0.2985, 588 answer correctly and 209 do not. Of the 209, 42 are same-value surface choices such as `600т` against `600т. р.`, and 167 differ in value.
- Hard surface rules fail. Preferring the longest span gains 30 correct answers and loses 100. Preferring a currency suffix gains 4 and loses 5. Preferring no trailing dot gains 4 and loses 218. Preferring the shortest span gains 7 and loses 247. The model's score is already a good surface selector globally; only a conditional feature can help.
- Bulk feature additions have a measurable cost. Eight pure-noise columns cost 1.42 official points at a fixed threshold, reproducibly across seeds and with `early_stopping=False`. Eight seller columns paid nothing. Eight cross-candidate columns paid +0.70 at a fixed threshold, but leave-one-out showed six of them did not earn their variance. Greedy forward selection stopped after two columns.
- The two-column set (`is_last_price_turn`, `surface_len`) measured +0.76 at the fixed threshold on the default model, +0.82 at its own optimum, and stayed positive across three different fold assignments (+0.47, +0.92, +0.74). Services moved from 0.640 to 0.654.
- Constraints: one root-level file, sklearn-only, `data/` read-only, one global threshold, validation once per configuration, and the official metric from `classifier-official-metric` as the objective.

## Goals / Non-Goals

**Goals:**

- Add exactly two label-free columns, taking the hand-crafted list from 29 to 31 and the shipped matrix from 32 to 34.
- Prove the gain above the noise floor with a fixed-threshold comparison, a paired bootstrap, a three-seed fold reassignment, and a noise-column control in the same experiment.
- Keep every other behavior identical: candidate generation, the threshold protocol, the selection rule, reconciliation, and the verbatim output.

**Non-Goals:**

- The other six measured cross-candidate columns (`same_value_count`, `value_gap_nearest`, `n_distinct_values`, `has_currency`, `trailing_dot`, `spaced_unit`). They are recorded as measured and not shipped.
- Any listwise or reranked selection rule, any per-vertical threshold, any change to reconciliation.
- Any change to the candidate grammar or the encoder score table.
- Test-split inference.

## Decisions

### 1. Two columns, not eight

The full eight measured +0.70 at a fixed threshold, and the two-column set measured +0.76 on the same model and threshold. The other six buy no additional point estimate and each contributes to the 1.4-point noise tax. Greedy forward selection chose `is_last_price_turn` first and `surface_len` second, then stopped. The simpler set was chosen because it is equally accurate, cheaper, and easier to roll back.

The alternative, shipping all eight because the point estimate is fractionally higher at the model's own optimum, was rejected: the leave-one-out check showed that removing `n_distinct_values` alone gains 0.44, so the eighth column's apparent contribution is mostly variance.

### 2. `is_last_price_turn` is a candidate-level suffix flag

The flag is 1 when no later candidate in the same dialog carries a parseable numeric value, and 0 otherwise. It is computed over the candidate list, not over messages, because one buyer message can carry several numbers. Phones are excluded through the existing `normalize_value` phone flag, the same rule the rest of the feature builder uses.

The alternative was a message-level "is the last buyer message" flag. It is too coarse: a final message can contain a range or a quantity, and the candidate-level definition is the one that matches the measured 80% "gold is the last buyer number" pattern. The feature is a sharper `msg_pos_frac`, not a replacement for it.

### 3. `surface_len` is the raw span length, not a style score

The feature is `len(span)`, the verbatim candidate length in characters. It is a proxy for surface completeness, and it is intentionally weak on its own: a range such as `450, 500` is longer than `450`, so the tree must learn when length means completeness and when it means a range. That is exactly why the hard rule failed and the feature succeeds.

The alternative was `style_strength` from the existing train-mined preference table. That table is dominated by plain versus spaced forms, and the measured hard override lost 88 answers against 34 gained in the earlier change. As a feature it would duplicate the reconciliation rule rather than add conditional information. The raw length was the column greedy selection actually chose.

### 4. Both columns are computed inside the existing per-dialog loop

`dialog_features` already builds `cand_vals` before the per-candidate loop. `is_last_price_turn` is `not any(v is not None for v in cand_vals[idx+1:])`, and `surface_len` is `len(span)`. The worst case is a 49-candidate dialog, so the suffix scan is negligible and a pre-computed suffix array is not worth the extra code.

Both features are pure functions of the candidate list and the span text. They read no target, no fold assignment, and no train-mined statistic, so the same code produces the same values for train, val and test. The style preference table is not used, which keeps the leakage boundary exactly where it is today.

### 5. Width assertions move to 31 hand-crafted columns

The two names are appended to `FEATURES` after the deal-closure block. The selfcheck assertion becomes `len(FEATURES) == 31`, and the matrix-width expectations become 33 without the encoder column and 34 with it. The MLflow `n_features` parameter follows the actual matrix width. The column order is part of the contract, so the selfcheck also asserts that the first 29 names are unchanged.

### 6. Acceptance is a fixed-threshold, paired, three-seed test

The ship bar is +0.5 official macro at the fixed reference threshold 0.2985, with no vertical dropping more than 0.3. The measurement runs a noise-column control in the same experiment and a paired bootstrap over dialogs, and repeats the fold assignment with three different seeds. On the default model config that ships today, the 34-column matrix gives 0.8210 against 0.8134 at the fixed threshold. The paired-bootstrap interval and the three-seed reassignment were measured with a fixed 300-iteration model to remove early-stopping variance: the interval is +0.0002 to +0.0143, and the per-fold deltas are +0.47, +0.92 and +0.74.

The alternative, accepting the model's own re-tuned optimum as the headline, was rejected: a threshold shift can masquerade as a feature gain. The fixed-threshold gain is the robust number, and the re-tuned optimum is reported only as a secondary figure.

### 7. The feature change depends on the official metric, but is measured under both

`classifier-official-metric` defines the objective. If it lands first, the feature experiment uses its threshold and official numbers. If this change is applied alone, the same experiment runs at the current shipped threshold and reports both the official and the per-label average, so the result is interpretable either way. The ship decision waits for the official metric either way.

## Risks / Trade-offs

- **The two columns were selected on the same out-of-fold data.** The point estimate is optimistic. Mitigation: the three-seed fold reassignment, the paired bootstrap, the noise-column control, and the +0.5 bar. If any of those fails, the columns are dropped and the measured negative is recorded.
- **`surface_len` may be a dataset artifact.** Many gold spans include a unit or currency suffix, and a future grammar change could alter the length distribution. Mitigation: the feature is one line to remove, the selfcheck pins its meaning, and the ablation includes a version without it.
- **Adding two columns still costs variance.** The noise control quantifies the cost in the same run, and the two-column gain already includes it.
- **Services is data-starved, so its +1.4 gain could be noise.** Mitigation: the per-vertical report applies a no-drop rule, and the three-seed check includes Services separately.
- **A future candidate grammar changes the last-turn semantics.** The flag is defined over the generated candidate list, so it stays valid for any grammar, but the fixture must be updated if the candidate set changes. Mitigation: the selfcheck fixture is explicit about the dialog it pins.
- **The validation run is spent only once.** If the OOF bar fails, validation is not touched; if it clears, the val run is the single decision point for this configuration.

## Migration Plan

1. Add the two columns and the selfcheck fixtures. Run `--train-only` without the encoder and confirm the matrix width is 33 and the first 29 feature names are unchanged.
2. Run the official-metric baseline and the two-column model at the fixed threshold. Run the noise-column control, the paired bootstrap, and the three-seed fold reassignment.
3. If the bar clears, run the val path once with the frozen threshold and log to MLflow. If it fails, record the measured negative in this change and leave the shipped matrix untouched.
4. Rollback is removing the two names from `FEATURES` and the selfcheck assertion. The matrix returns to 32 columns and the old numbers reproduce exactly.

## Open Questions

- Whether `surface_len` should be normalized by the message length or measured in tokens. The measured version is raw characters, and a normalized variant is a separate experiment that would need its own noise control.
- Whether a third column becomes worth its variance once the metric change lands. The two-column set is the current answer; the other six are recorded so a future change can re-test one at a time rather than all eight.
