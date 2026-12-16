# Design

## Context

See `proposal.md - Why`. The staged builder in `features.py` is in place after the archived `classifier-feature-builder` change:

- `DEFAULT_BLOCKS` currently emits 31 label-free columns, 2 Stage 3 fitted columns (`context_score`, `dialog_prior`), and 1 external encoder column (`encoder_score`): 34 default columns and 33 classic columns by dependency resolution.
- The audited baseline on the corrected tiny2 tables is threshold `0.260626` and OOF official macro-F1 `0.8236` (`Goods 0.8919`, `Transport 0.8934`, `Realty 0.8390`, `Services 0.6701`). Validation is spent for this configuration (`0.8169`) and must not be evaluated by this experiment.
- The error audit measured these candidate signals on the OOF training set: expanded whole-dialog retold wording in `9.0%` of false-price winners vs `2.0%` of correct priced winners, buyer role-inverted wording in `4.8%` vs `0.9%`, and winning candidate matching a seller quote in `12.9%` vs `6.0%`. These are diagnostic rates, not causal feature gains.

## Goals / Non-Goals

**Goals:**

- Add exactly three label-free ownership features through the existing block contract, without changing any existing feature value or relative order.
- Keep the experiment isolated to OOF train measurements until the gate passes.
- Make the block cheap to ablate, leave-one-out, and roll back if it does not beat the noise floor.

**Non-Goals:**

- No new fitted text provider, listwise block, candidate grammar change, encoder change, model hyperparameter change, threshold rule change, or selection change.
- No validation run, no second threshold, and no per-vertical threshold.
- No change to existing `third_party_quote`, `seller_echo`, `value_in_question`, or `no_buyer_ack` values.
- No new dependency or GPU work.

## Decisions

### 1. Three columns, appended before Stage 3

The block adds three columns:

- `retold_price_dialog`: Stage 2 dialog-scope flag, broadcast to every candidate. It is 1 when any buyer-side message matches the expanded retold/third-party price lexicon.
- `role_inverted_buyer`: Stage 2 dialog-scope flag, broadcast to every candidate. It is 1 when any buyer-side message matches seller or intermediary role wording.
- `matches_seller_quote`: Stage 2 candidate-scope flag. It is 1 when the candidate's normalized numeric value matches any seller numeric quote anywhere in the dialog.

Two Stage 2 blocks are registered after the existing Stage 2 blocks and before Stage 3:

- `ownership_dialog` (scope `dialog`, produces `retold_price_dialog`, `role_inverted_buyer`) computes one value per dialog; the builder broadcasts them to contiguous candidate rows.
- `seller_quote_echo` (scope `candidate`, produces `matches_seller_quote`) computes one value per candidate and reuses the dialog's seller numeric set once per dialog.

The resulting default order is the existing 31 label-free columns, then the three new columns, then `context_score`, `dialog_prior`, `encoder_score`: 37 columns. Classic ordering is the same without `encoder_score`: 36 columns. Existing columns keep their relative order. The new columns are placed before Stage 3 because the registry orders columns by stage and block registration; a Stage 4 placement would misrepresent a label-free fact as a derived listwise feature.

Alternative considered: append the columns after the encoder score using Stage 4. That would preserve the old 34-column prefix byte-for-byte but wrongly describe simple label-free facts as Stage 4 derived features. The experiment measures columns, not positional compatibility, so the staged placement is preferred.

### 2. Exact label-free definitions

`retold_price_dialog` scans all buyer messages in the dialog (seller wording does not trigger it). The hand-written lexicon extends the existing `RETOLD_WORDS` with the gender, aspect, and comparison forms observed in the OOF audit: `на[шс][её]л`, `нашл[аи]`, `у знаком`, `мне сказ`, `мне предло`, `у другого`, `в магазин`, `в интернет`, `на авито`, `скинул`, `договорил`, `говорили`, `по объявлен`, `обтянули`, `мне посчитал`, `ребята делали`, `уже за`, `есть дешевле`, `видел[а]? за`, `на сайте`, `сравнива`. Matching is case-insensitive substring on normalized lowercase text. The existing `third_party_quote` column stays untouched as a candidate-message-only flag.

`role_inverted_buyer` scans all buyer messages for case-insensitive wording `продаю`, `продам`, `отдам`, `забирайте`, `предложите собственник`, `я продавец`, `мы продаем`, `мы продаём`.

`matches_seller_quote` normalizes the candidate span with the existing `normalize_value` and treats phone/unparseable candidates as 0. Seller numeric values are collected with `_seller_numeric_values` over every seller message in the dialog; a candidate matches when `_value_matches` holds against any seller value, whether the seller quote came before or after the candidate turn. This differs from `seller_echo`, which checks earlier seller messages for either the verbatim span or normalized value and keeps its existing output unchanged.

Alternative considered: widening `RETOLD_WORDS` in place. That would change the value of the existing `third_party_quote` column and make the baseline comparison ambiguous. The new column isolates the hypothesis and keeps the old feature available as a control.

### 3. Registry and bundle behavior

`OWNERSHIP_FEATURES = ["retold_price_dialog", "role_inverted_buyer", "matches_seller_quote"]` becomes part of the derived feature metadata. `expected_features(encoder_available=True)` returns 37 columns and `expected_features(encoder_available=False)` returns 36. `block_manifest` includes the two new block entries with version 1.

Bundle schema stays `price-prediction-bundle-v2`. Its validation is registry-driven, so a manifest that lists only the old 34-column blocks or feature names is rejected until rebuilt. If the experiment clears the gate, rebuild into a new directory `artifacts/tiny2-37` to keep the old `artifacts/tiny2-34` bundle available for rollback; update the rebuild command in `HANDOFF.md`. If the gate fails, no artifact rebuild is needed and the old bundle remains valid after reverting the code.

Alternative considered: keep the default registry at 34 columns and add a temporary experimental switch. The existing block registry already makes ablation a matter of adding or removing block specs in the experiment; keeping the rejected block out of the shipped default is cleaner than a permanent CLI flag.

### 4. OOF measurement protocol

The baseline is the committed 34-column configuration: threshold `0.260626`, OOF official macro-F1 `0.8236`, `Goods 0.8919`, `Transport 0.8934`, `Realty 0.8390`, `Services 0.6701`.

For the 37-column variant, run train-only OOF only:

- Primary check: official macro-F1 at the fixed baseline threshold `0.260626`, so a threshold move cannot masquerade as a feature gain.
- Secondary check: official macro-F1 at the variant's own selected threshold; it must also be positive for interpretation, but the fixed-threshold result decides the gate.
- Per-vertical check: no vertical may drop more than `0.003` absolute (`0.3` percentage points) at the fixed threshold.
- Gate bar: fixed-threshold official macro-F1 must improve by at least `0.005` absolute (`0.5` percentage points).
- Noise control: append three pure-noise columns through the same block mechanism and measure their cost in the same experiment; the real block must beat that noise floor.
- Paired bootstrap over dialogs and three fold seeds `20261213`, `20261214`, and `20261215` (same model settings, fixed threshold) must keep the sign of the fixed-threshold delta positive.
- If the full three-column block passes, run leave-one-out over the three columns; keep only the subset that clears the same bar and re-run the gate on that subset. If the block fails, record the measured negative in the change and revert the block code; do not sync or archive the failed feature.

Validation is not run by this experiment. The current tiny2 validation score is spent. If the OOF gate passes, recording a new configuration and deciding whether to budget one validation run for it is a separate protocol decision.

Alternative considered: judging only the variant's own re-tuned threshold. The earlier feature work showed threshold shifts can look like feature gains, so the fixed-threshold measurement is the primary bar.

### 5. Label-free leakage boundary

All three columns are deterministic functions of dialog messages, candidate spans, and existing numeric normalization. They read no target, no fold assignment, no fitted provider, and no train-mined label statistic. `DialogBatch` remains target-free, and the existing target-stripped parity selfcheck must pass with the new blocks active.

Alternative considered: mining retold/role phrases from train targets or labels. The audit lists are hand-written from observed train text; no label statistic enters a feature value, and keeping them hand-written avoids a new fold-dependent resource.

## Risks / Trade-offs

- [Lexicon overfits the audited examples and adds noise] -> Measure the three-column block against the noise-column control, paired bootstrap, three fold seeds, and per-vertical no-drop rule; record a measured negative and revert if it fails the bar.
- [`retold_price_dialog` or `role_inverted_buyer` fires on legitimate buyer offers] -> They are features, never gates; existing threshold/selection rules stay unchanged, and leave-one-out drops a harmful individual column.
- [`matches_seller_quote` conflicts with the task rule that a buyer offer counts after seller refusal] -> It compares ownership of the numeric value, not refusal; seller quote values are a signal only, and the existing `seller_rerject`/`deal-closure` columns stay untouched.
- [Column order changes from 34 to 37 and breaks old bundle validation] -> Registry-driven manifest validation rejects old bundles with a clear message; rebuild `artifacts/tiny2-37` only after the gate passes, and keep `artifacts/tiny2-34` for rollback.
- [The block fails and leaves stale spec/code changes] -> Tasks make the OOF gate a stop point: on failure record the measured negative, revert the block, and verify the baseline 34/33-column reproduction before stopping.
- [Validation budget is accidentally re-spent] -> Every experiment command uses `--train-only`; no task runs `classifier.py` without `--train-only`.

## Migration Plan

1. Implement the two Stage 2 blocks and three feature constants in `features.py`, update selfchecks and feature width expectations (37 default, 36 classic), and verify the existing 34-column prefix values/order remain unchanged.
2. Run the baseline `--train-only` reproduction and the 37-column variant OOF run; record fixed-threshold, own-threshold, per-vertical, noise-control, bootstrap, and three-seed results.
3. Apply the gate. On failure: record the measured negative in `measurements.md`, revert the new blocks/constants, verify the 34-column threshold `0.260626` and OOF `0.8236` reproduce, and leave the change unshipped. On success: keep only the surviving subset, rebuild `artifacts/tiny2-37`, update `HANDOFF.md`, and sync specs.
4. Rollback on a shipped regression is removing the new block specs/constants and the `OWNERSHIP_FEATURES` list from `features.py`, then restoring `artifacts/tiny2-34`; existing score tables and encoder checkpoint are unchanged.
