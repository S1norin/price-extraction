# Spec Delta

## ADDED Requirements

### Requirement: Dialog-relative candidate features
The per-candidate feature record SHALL include five label-free dialog-relative features appended after the existing hand-crafted columns: `encoder_rank_frac`, the fraction of other candidates in the same dialog with a lower encoder score; `encoder_margin_max`, the candidate encoder score minus the dialog maximum encoder score; `dialog_max_encoder_score`, the dialog maximum encoder score broadcast to every candidate; `dialog_encoder_top2_gap`, the difference between the top two encoder scores broadcast to every candidate, using zero as the missing second score when a dialog has one candidate; and `dialog_candidate_count_log`, `log1p` of the dialog candidate count. These features SHALL be computed from the candidate list and existing encoder scores alone, SHALL NOT change any existing column order or value, SHALL NOT read targets or validation labels, and SHALL be omitted by dependency resolution in the classic path that has no encoder score column.

#### Scenario: Every candidate gets its relative encoder rank and margin
- **WHEN** a dialog has candidates with encoder scores `0.2` and `0.7`
- **THEN** the `0.2` candidate has `encoder_rank_frac=0.0` and `encoder_margin_max=-0.5`, and the `0.7` candidate has `encoder_rank_frac=1.0` and `encoder_margin_max=0.0`

#### Scenario: Dialog aggregates are broadcast to every candidate
- **WHEN** a dialog has candidates with encoder scores `0.2` and `0.7`
- **THEN** every candidate has `dialog_max_encoder_score=0.7`, `dialog_encoder_top2_gap=0.5`, and `dialog_candidate_count_log=log(3)`

#### Scenario: A single candidate has a zero missing second score
- **WHEN** a dialog has one candidate with encoder score `0.7`
- **THEN** `dialog_max_encoder_score=0.7`, `dialog_encoder_top2_gap=0.7`, and `dialog_candidate_count_log=log(2)`

#### Scenario: Classic fallback omits the encoder-dependent block
- **WHEN** the classifier runs in classic mode without an encoder score column
- **THEN** the five dialog-relative columns are absent and the classic matrix remains 33 columns

#### Scenario: Relative features are label-free
- **WHEN** the same dialog is assembled with and without its target and on validation or test input
- **THEN** all five dialog-relative feature values are identical and no target was read

### Requirement: Dialog-level NONE option and listwise scoring
For every dialog that produces candidates, the default classifier SHALL form an option table containing one row per generated candidate plus exactly one synthetic `NONE` option row. Candidate rows SHALL carry `is_none_option=0` and keep their verbatim span features; the `NONE` row SHALL carry `is_none_option=1` and the dialog-level feature values, with candidate-local fields marked unavailable rather than filled with invented price values. Each dialog SHALL have exactly one positive option for training: the target-matching candidate for a priced dialog, or the `NONE` option for a `NONE` dialog. The default listwise reranker SHALL be fitted on train labels only using dialog-grouped out-of-fold folds, SHALL emit one scalar option score per option, and SHALL expose a candidate's relative score as its option score minus its dialog's `NONE` option score. Candidate-less dialogs SHALL not receive option rows and SHALL answer `NONE`.

#### Scenario: A priced dialog labels only its target candidate
- **WHEN** a priced dialog has three candidates and one matches the target verbatim
- **THEN** the option table has four rows, exactly the matching candidate is labeled positive, and the `NONE` option and other candidates are negative

#### Scenario: A NONE dialog labels only the NONE option
- **WHEN** a dialog's target is `NONE` and it has two candidates
- **THEN** the option table has three rows, only the `NONE` option is labeled positive, and both candidates are negative

#### Scenario: The NONE option carries dialog-level features and no invented candidate span
- **WHEN** the `NONE` option is assembled for a dialog
- **THEN** `is_none_option=1`, the dialog-level feature values match the broadcasts seen by its candidates, and no candidate span or normalized value is created for the `NONE` row

#### Scenario: Candidate-less dialog bypasses the reranker
- **WHEN** a dialog produces no candidates
- **THEN** no option rows are built, the reranker is not called for it, and its answer is `NONE`

#### Scenario: Listwise fitting is fold-honest and label-honest
- **WHEN** the listwise reranker is fitted out of fold
- **THEN** each dialog's options are scored by a model that trained on no dialog sharing its `chat_id`, and no validation target enters any fit

#### Scenario: NONE option can win over a high-scoring candidate
- **WHEN** a `NONE` dialog has a candidate with a high option score and the model gives the dialog's `NONE` option a higher score by the decision margin
- **THEN** the dialog answers `NONE` instead of that candidate

## MODIFIED Requirements

### Requirement: Per-candidate scoring
The classifier SHALL assign every generated candidate a comparable scalar score. A candidate is labeled positive if and only if its text equals the dialog's target verbatim; in the listwise path the dialog's `NONE` option is labeled positive when the target is `NONE`. In its default listwise scoring path the candidate feature record SHALL include exactly one encoder score column carrying the fine-tuned encoder's probability for that candidate's span, joined by candidate location, and that column SHALL NOT replace any existing feature column; the candidate's reported score SHALL be its listwise option score minus its dialog's `NONE` option score. The classifier SHALL also expose an explicit classic fallback path whose candidate feature record omits the encoder score column and whose run SHALL record the encoder score as absent.

#### Scenario: Training uses train labels only
- **WHEN** the scorer is fitted
- **THEN** labels come exclusively from the train split, and no validation target enters any fitted artifact

#### Scenario: None-dialog candidates are all negative
- **WHEN** a dialog's target is NONE
- **THEN** all of its candidate rows carry the negative label and the dialog's NONE option carries the positive label

#### Scenario: The encoder score arrives as one column
- **WHEN** the feature matrix is assembled without the classic flag
- **THEN** its width equals the previous column count plus one for the encoder score, and every candidate row carries an encoder score in [0, 1]

#### Scenario: A candidate with no encoder score is refused
- **WHEN** a candidate produced by the generator has no matching record in the score table on the default path
- **THEN** the run stops with a message naming the missing location, rather than silently imputing a score

#### Scenario: Default encoder table is resolved automatically
- **WHEN** the classifier is run without an encoder score flag and without the classic flag
- **THEN** it joins the shipped encoder score table and proceeds with the 39-column candidate matrix

#### Scenario: Missing default encoder table fails loudly
- **WHEN** the default encoder score table is absent
- **THEN** the run stops with an error naming the expected path and the command to generate it, and it does not silently fall back to the classic stack

#### Scenario: Classic fallback is explicit
- **WHEN** the classifier is run with the classic flag
- **THEN** the encoder score column and dialog-relative encoder features are omitted, the matrix uses the classic width, and the run records the encoder score as absent

#### Scenario: Conflicting scoring flags are rejected
- **WHEN** the classic flag is combined with an encoder score, validation-score, or model flag, or with artifact saving
- **THEN** the run stops with an error instead of choosing a mode silently

#### Scenario: Encoder path flags name the encoder score inputs
- **WHEN** the user overrides the encoder score table, encoder validation-score table, or encoder checkpoint
- **THEN** the command accepts `--bert-scores`, `--bert-val-scores`, and `--bert-model`, and the former `--scores`, `--val-scores`, and `--encoder-model` names are rejected

#### Scenario: Artifact saving stays encoder-only
- **WHEN** artifact saving is requested
- **THEN** the run requires an encoder score table and an encoder checkpoint, resolves their defaults when not overridden, and produces the self-contained listwise prediction bundle contract

### Requirement: Dialog-level answer selection
The system SHALL select one answer per dialog from its candidate options and its `NONE` option. Let each candidate's relative score be its option score minus the dialog's `NONE` option score; the system SHALL answer the highest-scoring candidate whose relative score exceeds a single global threshold, and otherwise answer `NONE`. When the highest-scoring candidate above the threshold carries no surface style counted in the distribution mined from train targets, and another above-threshold candidate normalizes to the same numeric value while carrying a counted style, the selected answer SHALL be that counted candidate's surface form (for example spaced versus glued unit abbreviations, or plain versus dotted number forms). When both candidates carry counted styles, the higher score SHALL win. The selected answer SHALL be the candidate's verbatim span text, and reconciliation SHALL NOT change the numeric value chosen or introduce any threshold.

#### Scenario: Best candidate passes the threshold
- **WHEN** a dialog has at least one candidate whose relative score exceeds the threshold
- **THEN** the answer is the verbatim text of the highest-scoring candidate above the threshold

#### Scenario: No candidate passes the threshold
- **WHEN** every candidate in a dialog has a relative score at or below the threshold
- **THEN** the answer is NONE

#### Scenario: NONE option wins the comparison
- **WHEN** the highest candidate option score does not exceed the dialog's NONE option score by more than the threshold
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

### Requirement: No new dependencies
The classifier SHALL run using packages already installed in the project environment. The default listwise path SHALL require only pandas, numpy, scikit-learn, LightGBM `4.7.0`, and the standard library, with no GPU required. The classic fallback SHALL NOT require LightGBM to be imported, and neither path SHALL require XGBoost, CatBoost, or torch.

#### Scenario: Default listwise path uses the installed LightGBM runtime
- **WHEN** the classifier runs in its default listwise mode in an environment without xgboost, catboost, or a GPU
- **THEN** training, listwise reranking, margin threshold selection, and reporting complete using the installed LightGBM package

#### Scenario: Runs without gradient-boosting libraries beyond scikit-learn
- **WHEN** the classifier is executed in classic mode in an environment without lightgbm, xgboost, or catboost
- **THEN** it completes training, threshold selection, and reporting without importing any of them
