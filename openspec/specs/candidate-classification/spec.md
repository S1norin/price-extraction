# candidate-classification Specification

## Purpose
Score verbatim price-span candidates as "is this the buyer's acceptable price", aggregate the per-candidate scores into one answer per dialog (a candidate span or NONE), and measure the result as per-vertical and macro F1 on the validation split.

## Requirements

### Requirement: Position-aware candidate export
The candidate-generation module SHALL provide an export in which every candidate span is tied to the buyer message index and the span's character offsets within that message, in addition to the existing string-only API. The existing API and the measured recall behavior SHALL remain unchanged.

#### Scenario: Every candidate carries its location
- **WHEN** the position-aware export is run on a labeled dialog
- **THEN** each candidate record identifies the buyer message it came from and the exact verbatim span, and the span text matches the corresponding string-only candidate

#### Scenario: Existing recall behavior is preserved
- **WHEN** recall is re-measured after the extension
- **THEN** the per-split recall numbers are identical to the values recorded by the candidate-generation change (train 0.9810, val 0.9763)

### Requirement: Per-candidate scoring
The classifier SHALL assign every generated candidate a score in [0, 1] interpreted as the probability that the candidate span is the dialog's acceptable price, where a candidate is labeled positive if and only if its text equals the dialog's target verbatim. In its default scoring path the candidate feature record SHALL include exactly one encoder score column carrying the fine-tuned encoder's probability for that candidate's span, joined by candidate location, and that column SHALL NOT replace any existing feature column. The classifier SHALL also expose an explicit classic fallback path whose candidate feature record omits the encoder score column and whose run SHALL record the encoder score as absent.

#### Scenario: Training uses train labels only
- **WHEN** the scorer is fitted
- **THEN** labels come exclusively from the train split, and no validation target enters any fitted artifact

#### Scenario: None-dialog candidates are all negative
- **WHEN** a dialog's target is NONE
- **THEN** all of its candidates carry the negative label

#### Scenario: The encoder score arrives as one column
- **WHEN** the feature matrix is assembled without the classic flag
- **THEN** its width equals the previous column count plus one, and every candidate row carries an encoder score in [0, 1]

#### Scenario: A candidate with no encoder score is refused
- **WHEN** a candidate produced by the generator has no matching record in the score table on the default path
- **THEN** the run stops with a message naming the missing location, rather than silently imputing a score

#### Scenario: Default encoder table is resolved automatically
- **WHEN** the classifier is run without an encoder score flag and without the classic flag
- **THEN** it joins the shipped encoder score table and proceeds with the 29-column matrix

#### Scenario: Missing default encoder table fails loudly
- **WHEN** the default encoder score table is absent
- **THEN** the run stops with an error naming the expected path and the command to generate it, and it does not silently fall back to the classic stack

#### Scenario: Classic fallback is explicit
- **WHEN** the classifier is run with the classic flag
- **THEN** the encoder score column is omitted, the matrix uses the 28-column classic width, and the run records the encoder score as absent

#### Scenario: Conflicting scoring flags are rejected
- **WHEN** the classic flag is combined with an encoder score, validation-score, or model flag, or with artifact saving
- **THEN** the run stops with an error instead of choosing a mode silently

#### Scenario: Encoder path flags name the encoder score inputs
- **WHEN** the user overrides the encoder score table, encoder validation-score table, or encoder checkpoint
- **THEN** the command accepts `--bert-scores`, `--bert-val-scores`, and `--bert-model`, and the former `--scores`, `--val-scores`, and `--encoder-model` names are rejected

#### Scenario: Artifact saving stays encoder-only
- **WHEN** artifact saving is requested
- **THEN** the run requires an encoder score table and an encoder checkpoint, resolves their defaults when not overridden, and produces the same 29-column self-contained bundle contract

### Requirement: Dialog-level answer selection
The system SHALL select one answer per dialog: the candidate with the highest score if that score exceeds a single global threshold, otherwise NONE. When the highest-scoring candidate above the threshold carries no surface style counted in the distribution mined from train targets, and another above-threshold candidate normalizes to the same numeric value while carrying a counted style, the selected answer SHALL be that counted candidate's surface form (for example spaced versus glued unit abbreviations, or plain versus dotted number forms). When both candidates carry counted styles, the higher score SHALL win. The selected answer SHALL be the candidate's verbatim span text, and reconciliation SHALL NOT change the numeric value chosen or introduce any threshold.

#### Scenario: Best candidate passes the threshold
- **WHEN** a dialog has at least one candidate whose score exceeds the threshold
- **THEN** the answer is the verbatim text of the highest-scoring candidate

#### Scenario: No candidate passes the threshold
- **WHEN** every candidate in a dialog scores at or below the threshold
- **THEN** the answer is NONE

#### Scenario: Dialog has no candidates
- **WHEN** the candidate generator produces no candidates for a dialog
- **THEN** the answer is NONE

#### Scenario: Surface variants are reconciled by train-mined style
- **WHEN** the highest-scoring candidate above the threshold matches no style counted in the train-mined distribution, and at least one other above-threshold candidate normalizes to the same value and matches a counted style
- **THEN** the answer is the counted variant, and the numeric value of the answer equals that of the highest-scoring candidate

#### Scenario: Two counted styles keep the higher score
- **WHEN** the highest-scoring candidate and a same-value candidate above the threshold both match counted styles
- **THEN** the answer is the higher-scoring candidate's verbatim span, because the OOF train run measured that overriding a counted style with a stronger-counted rival loses more correct answers than it gains

#### Scenario: Reconciliation never spans different values
- **WHEN** two above-threshold candidates normalize to different numeric values
- **THEN** reconciliation does not apply and the highest-scoring candidate's verbatim span is answered

### Requirement: Threshold tuning protocol
The system SHALL use exactly one global threshold, chosen on out-of-fold predictions over the train split using dialog-grouped cross-validation, maximizing the official per-vertical macro-F1 on exact string match. The official metric SHALL follow the `2*C/(P+T)` definition and SHALL be computed per vertical before the equal-weight macro mean. Per-vertical thresholds SHALL NOT be used. The per-label F1 average SHALL NOT influence the choice of threshold. The validation split SHALL be evaluated exactly once after the threshold is fixed.

#### Scenario: Threshold is fixed on out-of-fold scores
- **WHEN** the threshold is selected
- **THEN** it is computed from out-of-fold train scores only, and the same value is applied to every vertical

#### Scenario: Validation is evaluated once
- **WHEN** the validation report is produced
- **THEN** validation predictions are generated exactly once with the frozen threshold, and no validation information influenced fitting or threshold selection

#### Scenario: The sweep maximizes the official metric
- **WHEN** candidate thresholds are scored
- **THEN** each candidate is evaluated with `2*C/(P+T)` per vertical and the equal-weight macro mean, and the threshold with the highest official macro-F1 is selected

#### Scenario: The per-label average cannot move the threshold
- **WHEN** the official macro-F1 and the per-label average disagree about the best threshold
- **THEN** the official macro-F1 decides

### Requirement: Evaluation report
The system SHALL report, for the validation split: the official per-vertical F1 (Goods, Transport, Realty, Services) computed on exact string match with NONE as a class using `F1 = 2*C/(P+T)`, the official macro-F1 across the four verticals, the selected threshold value, and the per-label F1 average as a secondary diagnostic. The official number SHALL be the headline metric in the printed scoreboard and in MLflow. The per-label average SHALL be reported alongside under an explicit name that distinguishes it from the official metric.

#### Scenario: End-to-end run prints the scoreboard
- **WHEN** the classifier entry point is run on train and val
- **THEN** it prints the four official per-vertical F1 values, the official macro-F1, the threshold used, and the per-label macro-F1 as a secondary line

#### Scenario: MLflow keeps both metrics distinguishable
- **WHEN** a run is logged
- **THEN** the official numbers are logged under the existing `oof_train_macro_f1` and `val_macro_f1` names, the label-average numbers under explicit `*_label_macro_f1` names, and the run carries a tag naming the metric version

#### Scenario: The report names the metric it used
- **WHEN** the scoreboard is printed
- **THEN** the official macro-F1 is labelled as the Stepik `2*C/(P+T)` metric, so it cannot be confused with the per-label average

### Requirement: No new dependencies
The classifier SHALL run using only packages already installed in the project environment (pandas, numpy, scikit-learn, and the standard library). It SHALL NOT require LightGBM, XGBoost, CatBoost, or any GPU.

#### Scenario: Runs without gradient-boosting libraries beyond scikit-learn
- **WHEN** the classifier is executed in an environment without lightgbm, xgboost, or catboost
- **THEN** it completes training, threshold selection, and reporting without importing any of them

### Requirement: Context-aware candidate scoring
The per-candidate score SHALL incorporate the local lexical context surrounding each candidate — the wording of the buyer message and its immediate neighborhood — so that a number written inside an offer frame is distinguishable from the same number written inside a question, a quantity, or a third-party retelling. The context signal SHALL enter the scorer as an additional per-candidate feature and SHALL NOT replace the existing feature set or the existing answer-selection rule.

#### Scenario: Context changes the score without changing the contract
- **WHEN** two candidates carry the same numeric value but appear in different lexical frames
- **THEN** their scores may differ, while the answer-selection rule (highest score above the single global threshold) and the verbatim-span output remain unchanged

#### Scenario: Context features are leakage-free
- **WHEN** the context signal is fitted
- **THEN** it is fitted on train labels only and produced out-of-fold by dialog-grouped cross-validation, so no validation target and no same-dialog information enters any fitted feature

### Requirement: Stage-2 dialog price prior
The per-candidate score SHALL incorporate a dialog-level estimate of the probability that the dialog contains an acceptable price at all, broadcast to every candidate of that dialog. This prior SHALL be used as an additional per-candidate feature and SHALL NOT act as a hard gate or a second threshold; the single-global-threshold answer-selection rule SHALL remain the only place a threshold is applied.

#### Scenario: Low-price-probability dialogs are down-weighted
- **WHEN** a dialog is estimated to be unlikely to contain an acceptable price
- **THEN** its candidates receive a lowered score, reducing the rate at which NONE dialogs clear the global threshold

#### Scenario: The prior is a feature, not a gate
- **WHEN** the dialog prior is computed
- **THEN** it is added to the feature matrix rather than used to force NONE, and exactly one global threshold still decides the answer

#### Scenario: The prior is leakage-free
- **WHEN** the dialog prior is fitted
- **THEN** it is fitted on train dialog labels only and produced out-of-fold by dialog-grouped cross-validation, and the validation split is still evaluated exactly once with a frozen threshold

### Requirement: Deal-closure negotiation features
The per-candidate score SHALL incorporate the remaining negotiation-outcome signals that distinguish a dialog where an acceptable price was actually agreed from a price-shopping dialog that never closed: whether the candidate value appears only inside interrogative turns, whether the number sits adjacent to dimension, size, time-slot, or model-number patterns, and whether a seller quote was never acknowledged by the buyer. The end-of-dialog hesitation and third-party retelling columns are excluded from the feature matrix because the audit showed no stable contribution. These signals SHALL enter the scorer as additional per-candidate features and SHALL NOT act as a hard gate, a second threshold, or a replacement for the existing feature set or answer-selection rule.

#### Scenario: Unclosed price-shopping dialogs are down-weighted
- **WHEN** a NONE dialog contains quoted numbers and the last seller quote was never acknowledged by the buyer
- **THEN** its candidates receive lowered scores, reducing the rate at which such dialogs clear the single global threshold

#### Scenario: The features are signals, not rules
- **WHEN** a deal-closure feature fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the threshold, and the answer-selection rule (highest score above the single global threshold) is unchanged

#### Scenario: Deal-closure features are leakage-free
- **WHEN** the deal-closure signal is fitted or mined
- **THEN** it is fitted on train labels and train targets only, produced out-of-fold by dialog-grouped cross-validation, and no validation information enters any fitted artifact

### Requirement: Cross-candidate surface features
The per-candidate feature record SHALL include two cross-candidate surface features. The first SHALL be a last-price-turn flag that is 1 when no later candidate in the same dialog carries a parseable numeric value, and 0 otherwise. The second SHALL be the character length of the candidate span. Both features SHALL be computed from the candidate list and the span text alone, with no target label and no fold-dependent statistic, so the same function produces the same values on train, validation and test. These features SHALL NOT change the score interpretation, the positive-label rule, the single global threshold, or the answer-selection rule.

#### Scenario: A later numeric candidate clears the flag
- **WHEN** a dialog has an earlier candidate carrying a price and a later candidate carrying a number
- **THEN** the earlier candidate's last-price-turn flag is 0 and the later candidate's flag is 1

#### Scenario: The final numeric candidate keeps the flag
- **WHEN** no candidate after a given candidate carries a parseable number
- **THEN** that candidate's last-price-turn flag is 1

#### Scenario: Surface length is the verbatim span length
- **WHEN** the candidate span is `12,5к`
- **THEN** the surface-length feature is 5

#### Scenario: The features are label-free
- **WHEN** the features are computed for the validation split
- **THEN** no train or validation target is read, and the same dialog produces the same two values as it did on the train split

#### Scenario: The selection rule is unchanged
- **WHEN** the two features are present in the matrix
- **THEN** the answer is still the highest-scoring candidate above the single global threshold, with the existing reconciliation rule unchanged

### Requirement: Official Stepik metric
The system SHALL compute the official per-vertical F1 on exact string match as `F1 = 2*C/(P+T)`, where `P` is the number of dialogs answered with a price, `T` the number of dialogs whose gold target is a price, and `C` the number of dialogs where the answer and the gold target are identical strings. A dialog where both the answer and the gold target are NONE SHALL change no counter. A priced gold target answered with a different price string SHALL increment `P` and `T` but not `C`, and a NONE gold target answered with a price SHALL increment `P` only. Macro-F1 SHALL be the equal-weight mean of the four per-vertical F1 values, and a vertical with no priced dialogs SHALL contribute 0.

#### Scenario: The worked example from the task text
- **WHEN** five Goods dialogs carry `P=3`, `T=3`, `C=1`
- **THEN** the Goods F1 is `2*1/(3+3) = 1/3`, and the NONE-NONE dialog changes no counter

#### Scenario: A wrong surface counts in both denominators
- **WHEN** a dialog has a gold price and the answer is a different price string
- **THEN** both `P` and `T` increase by one and `C` does not

#### Scenario: A false price on a NONE dialog pressurizes precision
- **WHEN** a dialog has a gold target of NONE and the answer is a price
- **THEN** `P` increases by one, `T` and `C` do not, and the vertical F1 reflects the added false price

#### Scenario: NONE-NONE is neutral
- **WHEN** both the answer and the gold target are NONE
- **THEN** `P`, `T` and `C` are unchanged

### Requirement: Encoder scores are out-of-fold on the train side
The classifier SHALL join train-side encoder scores produced out-of-fold by dialog-grouped folds, and SHALL join validation-side encoder scores produced by the encoder fitted on all train dialogs. A single encoder model SHALL NOT supply both the train-side and the validation-side scores of one run.

#### Scenario: Train-side scores are out-of-fold
- **WHEN** the augmented train matrix is assembled
- **THEN** each train candidate's encoder score comes from a model that trained on no dialog sharing its `chat_id`

#### Scenario: Validation-side scores come from the full-train encoder
- **WHEN** the validation matrix is assembled
- **THEN** its encoder scores come from the encoder fitted on all train dialogs, with no validation target involved

#### Scenario: Fold grouping matches the gradient-boosting folds
- **WHEN** both fold loops run in one execution
- **THEN** the encoder fold assignment and the gradient-boosting fold assignment use the same dialog grouping, so no dialog straddles a fold boundary in either

### Requirement: Threshold and reconciliation protocol is unchanged by the encoder column
Adding the encoder score column SHALL NOT change the single global threshold protocol, the surface-style reconciliation rule, or the verbatim span output. The threshold SHALL still be selected on out-of-fold train scores under the same protocol, and validation SHALL still be evaluated exactly once per configuration.

#### Scenario: One global threshold still applies
- **WHEN** the threshold is selected with the encoder column present
- **THEN** one global value is chosen on out-of-fold train scores and applied to every vertical, with no per-vertical threshold introduced

#### Scenario: Validation is evaluated once for the new configuration
- **WHEN** validation is run for a configuration that includes the encoder column
- **THEN** validation is scored exactly once with that configuration's frozen threshold, and the report prints the four per-vertical F1s, the macro-F1, and the threshold

#### Scenario: Answers stay verbatim spans
- **WHEN** an answer is produced for a dialog
- **THEN** the answer is the verbatim text of a candidate span produced by the generator, and the encoder contributes no rewriting, normalization, or numeric substitution

### Requirement: Pruned noisy classifier features
The classifier feature matrix SHALL exclude the removed noisy and obsolete columns `is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and `third_party_quote`, and SHALL omit the `deal_candidate_flags` block. The default encoder path SHALL contain 29 columns made of 26 hand-crafted columns, 2 stage-2 probability columns, and 1 encoder score column. The classic path SHALL contain 28 columns without the encoder score column. The registered block set SHALL contain 10 active blocks, and the relative order of all surviving columns SHALL remain unchanged.

#### Scenario: Removed columns are absent
- **WHEN** the feature matrix is assembled on any split
- **THEN** the columns `is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and `third_party_quote` do not exist in the matrix

#### Scenario: Widths and block count match the pruned contract
- **WHEN** the registry is resolved with the encoder available
- **THEN** the feature record has 29 ordered columns and 10 active blocks, and the classic resolution has 28 ordered columns and omits only the encoder score and encoder block

#### Scenario: Legacy bundle manifests are rejected
- **WHEN** prediction receives a bundle whose manifest describes the old 34-column feature order or the removed `deal_candidate_flags` block
- **THEN** prediction stops with a manifest mismatch error instead of scoring with a shifted feature layout

### Requirement: Numeric normalization has no phone heuristic
Numeric normalization SHALL NOT classify a digit run as a phone number based on its digit count and leading digit, because input phone numbers are replaced by `<PHONE-#...>` placeholders. A long numeric price such as `7500000` SHALL yield a normal numeric value and numeric shape features such as `value_log10` SHALL be computed for it.

#### Scenario: Long numeric price remains numeric
- **WHEN** a candidate is `7500000`
- **THEN** numeric normalization returns 7500000 rather than an unparseable phone value, and the numeric shape feature `value_log10` is finite

#### Scenario: Phone placeholders are not candidates or features
- **WHEN** a dialog contains `<PHONE-#0>`
- **THEN** no phone-specific feature column is emitted and the placeholder text is not treated as a numeric price

### Requirement: Word-aware seller reaction matching
Seller acceptance and rejection signals SHALL match whole tokens rather than arbitrary substrings. Short entries of up to three characters SHALL require token boundaries on both sides, and longer entries SHALL require a boundary at the start while still matching inflected continuations of the same stem. A substring such as `ок` inside `пока` SHALL NOT count as acceptance, and `нет` inside a longer word SHALL NOT count as rejection.

#### Scenario: Embedded accept substring is ignored
- **WHEN** the next seller message is `Пока нет` and no whole acceptance word is present
- **THEN** the seller acceptance signal is 0

#### Scenario: Embedded reject substring is ignored
- **WHEN** the next seller message mentions `быстрый интернет` and no standalone rejection word is present
- **THEN** the seller rejection signal is 0

#### Scenario: Whole words and inflected stems still match
- **WHEN** the next seller message contains `Ок` or `согласен` for acceptance, or `дорого` or `не отдам` for rejection
- **THEN** the corresponding seller reaction signal is 1

### Requirement: Role-marker mode for encoder artifact saving

The classifier SHALL accept an explicit encoder role-marker flag for encoder-backed artifact saving, SHALL record that mode in the saved bundle manifest, and SHALL treat a missing mode as unprefixed. The flag SHALL be rejected when combined with the classic stack or when it has no encoder artifact-saving effect. Threshold selection SHALL continue to use out-of-fold train scores from the configured score table, and the single validation evaluation protocol SHALL remain unchanged.

#### Scenario: Role-mode artifact save records the mode
- **WHEN** the classifier saves an encoder bundle with the role-marker flag enabled
- **THEN** the saved manifest records the enabled role-marker mode and the classifier reports the role input mode with the bundle

#### Scenario: Default save remains unprefixed
- **WHEN** the classifier saves an encoder bundle without the role-marker flag
- **THEN** the saved manifest records unprefixed mode or omits the field, and existing bundle behavior is preserved

#### Scenario: Conflicting classic and role flags are rejected
- **WHEN** the classic flag is combined with the role-marker flag
- **THEN** the run stops with an error instead of selecting a mode silently

#### Scenario: Threshold still comes from out-of-fold role scores
- **WHEN** the classifier builds a bundle from a role-conditioned out-of-fold score table
- **THEN** the threshold is selected on those out-of-fold train scores under the existing single-global-threshold protocol, and no validation target is read
