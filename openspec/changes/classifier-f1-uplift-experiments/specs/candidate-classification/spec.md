# Spec Delta

## ADDED Requirements

### Requirement: Surface-preserving candidate variants

The candidate generator and answer selector SHALL preserve exact surface variants needed for exact-string answers, including trailing punctuation after a unit or currency (`5 т.`, `300тыс.`), attached currency symbols (`7000₽`), and multiword unit phrases (`40 тыс рублей`). Existing candidate spans, string-only and position-aware APIs, and numeric normalization rules SHALL remain valid. Style counts SHALL be mined from train targets only, and reconciliation SHALL select a same-value counted surface variant without changing the numeric value, the single global threshold, or the verbatim-span output rule.

#### Scenario: Trailing punctuation variants are preserved

- **WHEN** a buyer message contains `5 т.` or `300тыс.`
- **THEN** the candidate export includes the exact punctuation-bearing span, and when both a dotted and undotted same-value variant are above the threshold the counted training style wins

#### Scenario: Currency suffix variants are preserved

- **WHEN** a buyer message contains `7000₽` or `2500 руб.`
- **THEN** the candidate export includes the currency-bearing span and selection can return that exact verbatim surface

#### Scenario: Multiword unit variants are preserved

- **WHEN** a buyer message contains `40 тыс рублей`
- **THEN** the full multiword unit span is a candidate and is not reduced to a bare number

#### Scenario: Surface preservation does not rewrite values

- **WHEN** reconciliation chooses among same-value surface variants
- **THEN** every candidate keeps its original verbatim text and normalized numeric value, and the chosen numeric value is unchanged

#### Scenario: Style preference remains train-only

- **WHEN** style counts and surface fixtures are computed
- **THEN** they read priced train targets only and no validation target affects the selected variant

### Requirement: Vertical-aware scoring experiments

The classifier SHALL support explicit experimental variants that expose the dialog vertical as label-free candidate features or apply fold-local macro-balanced sample weights. Vertical metadata SHALL be available consistently on train, validation, and test without targets, per-fold weights SHALL be computed from the training fold only, and every vertical SHALL still be scored against the same single global threshold.

#### Scenario: Vertical identity is label-free

- **WHEN** candidate features for a dialog in Goods, Transport, Realty, or Services are assembled
- **THEN** the vertical indicator values match the input dialog, are deterministic across splits, and read no target

#### Scenario: Vertical-balanced weights are fold-honest

- **WHEN** a vertical-balanced experiment variant fits one training fold
- **THEN** its sample weights are derived from that training fold only, no validation target enters them, and the held-out fold is scored unchanged

#### Scenario: No per-vertical threshold is introduced

- **WHEN** any vertical-aware variant selects answers
- **THEN** one global threshold applies to every vertical and the existing answer-selection and reconciliation rules remain in force

### Requirement: Model family and ensemble experiment variants

The classifier SHALL support explicit train-only experiment variants for the existing gradient-boosted model, a LightGBM binary model, seed-averaged probabilities, and a calibrated ensemble of the accepted candidate models. Every variant SHALL emit candidate scores in `[0, 1]`, use the same dialog-grouped folds and official metric, and use one global threshold. The baseline configuration SHALL remain the default unless the shared OOF gate selects a variant.

#### Scenario: Experiment variants are explicit

- **WHEN** a model-family or ensemble experiment is run
- **THEN** the selected variant is recorded with its feature order, seed/averaging configuration, and model identity rather than changing the baseline silently

#### Scenario: Candidate scores stay comparable

- **WHEN** a LightGBM, seed-averaged, or ensemble variant produces predictions
- **THEN** every candidate receives a score in `[0, 1]` and the single global threshold remains the only decision threshold

#### Scenario: Baseline remains reproducible

- **WHEN** no experiment variant clears the shared gate
- **THEN** the default classifier still reproduces the 34-column baseline threshold `0.260626`, OOF macro-F1 `0.8236`, and its answer contract

#### Scenario: Classic fallback stays functional

- **WHEN** the classic flag runs with the baseline feature contract
- **THEN** it completes without depending on an experimental model family or a GPU

### Requirement: Text-provider experiment variants

The classifier SHALL support train-only experiment variants for the label-free `context_score` and `dialog_prior` providers while preserving their single-column feature contract, dialog-grouped out-of-fold fitting, and no-validation-target rule. Character n-gram, regularization, and provider-combination variants SHALL be compared through the same official OOF gate as other arms.

#### Scenario: Provider variants keep the column contract

- **WHEN** a stronger text provider is used
- **THEN** `context_score` and `dialog_prior` each still contribute one feature column with the existing names and row alignment

#### Scenario: Provider fitting is fold-honest

- **WHEN** a provider variant is fitted out of fold
- **THEN** each dialog's feature value comes from a model that trained on no dialog sharing its `chat_id`, and no validation target enters the model

#### Scenario: Provider variant is gated

- **WHEN** a provider variant is evaluated
- **THEN** its fixed-threshold official macro-F1, per-vertical F1s, bootstrap, and fold-seed checks are recorded before it can replace the baseline provider

### Requirement: Shared OOF experiment gate and conditional combination

The experiment suite SHALL evaluate every arm on train-only dialog-grouped out-of-fold predictions with the official Stepik macro-F1. The primary gate SHALL require at least `+0.005` macro gain over `0.8236` at the fixed baseline threshold `0.260626`, no vertical drop greater than `0.003`, a positive paired-bootstrap direction over dialogs, and stability across fold seeds `20261213`, `20261214`, and `20261215`. Variants adding model or feature capacity SHALL also be measured against a pure-noise control. Only arms passing the gate SHALL be combined, and the combined configuration SHALL re-run the same gate before replacing the baseline; if no arm passes, the baseline SHALL remain unchanged.

#### Scenario: Fixed-threshold gain decides the gate

- **WHEN** an experiment arm reports a gain only at its own tuned threshold
- **THEN** it does not pass the primary gate without a fixed-threshold macro gain of at least `+0.005`

#### Scenario: Vertical no-drop rule is enforced

- **WHEN** any vertical drops more than `0.003` absolute at the fixed threshold
- **THEN** the arm fails even if its macro average rises

#### Scenario: Stability checks are required

- **WHEN** the paired-bootstrap direction is not positive or fold seeds do not keep the positive direction
- **THEN** the arm is rejected or recorded as unstable rather than shipped

#### Scenario: Noise floor is measured

- **WHEN** a capacity-adding arm is evaluated
- **THEN** its fixed-threshold score is reported beside a pure-noise control measured through the same feature or model mechanism

#### Scenario: Combined arms are re-gated

- **WHEN** more than one arm passes individually
- **THEN** the combined configuration is re-evaluated under the same fixed-threshold gate and the best accepted single arm or baseline is retained if the combination fails

#### Scenario: No validation target influences an experiment

- **WHEN** any arm is implemented, selected, or combined
- **THEN** only train data and train-side out-of-fold artifacts are used and the spent validation split is not evaluated

## MODIFIED Requirements

### Requirement: Position-aware candidate export

The candidate-generation module SHALL provide an export in which every candidate span is tied to the buyer message index and the span's character offsets within that message, in addition to the existing string-only API. The existing string-only API and every existing candidate span SHALL remain valid. Surface-preserving variants MAY add additional candidate spans, but measured recall SHALL NOT fall below the existing floors (train `0.9810`, val `0.9763`).

#### Scenario: Every candidate carries its location

- **WHEN** the position-aware export is run on a labeled dialog
- **THEN** each candidate record identifies the buyer message it came from and the exact verbatim span, and the span text matches the corresponding string-only candidate

#### Scenario: Existing recall behavior is preserved

- **WHEN** recall is re-measured after the extension
- **THEN** the per-split recall values are at least the recorded floors (train `0.9810`, val `0.9763`), and the previously available candidate spans remain present

### Requirement: Dialog-level answer selection

The system SHALL select one answer per dialog: the candidate with the highest score if that score exceeds a single global threshold, otherwise NONE. Among above-threshold candidates that normalize to the same numeric value, the system SHALL prefer the candidate whose train-mined surface compatibility is stronger; when one candidate carries no counted style and another carries a counted style the counted style wins, and when both carry counted styles the higher train-mined surface compatibility wins with ties keeping the higher score. The selected answer SHALL be the candidate's verbatim span text, and reconciliation SHALL NOT change the numeric value chosen, the single global threshold, or introduce another threshold.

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
- **THEN** the candidate with the stronger train-mined surface compatibility wins, with ties keeping the higher score, and the numeric value of the answer is unchanged

#### Scenario: Reconciliation never spans different values

- **WHEN** two above-threshold candidates normalize to different numeric values
- **THEN** reconciliation does not apply and the highest-scoring candidate's verbatim span is answered

### Requirement: No new dependencies

The classifier SHALL run using packages already installed in the project environment. The baseline and classic paths SHALL require only pandas, numpy, scikit-learn, and the standard library. LightGBM `4.7.0` SHALL be required only when the accepted experiment gate selects a LightGBM or ensemble default path; no path SHALL require XGBoost, CatBoost, or a GPU. When LightGBM is not selected, the classifier SHALL complete without importing it.

#### Scenario: Runs without gradient-boosting libraries beyond scikit-learn

- **WHEN** the baseline or classic classifier is executed in an environment without lightgbm, xgboost, or catboost
- **THEN** it completes training, threshold selection, and reporting without importing any of them

#### Scenario: Accepted LightGBM or ensemble variant uses the installed runtime

- **WHEN** the accepted default experiment variant selects a LightGBM or ensemble model
- **THEN** training, threshold selection, and reporting complete using LightGBM `4.7.0` without xgboost, catboost, or a GPU
