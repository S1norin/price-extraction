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
The classifier SHALL assign every generated candidate a score in [0, 1] interpreted as the probability that the candidate span is the dialog's acceptable price, where a candidate is labeled positive if and only if its text equals the dialog's target verbatim.

#### Scenario: Training uses train labels only
- **WHEN** the scorer is fitted
- **THEN** labels come exclusively from the train split, and no validation target enters any fitted artifact

#### Scenario: None-dialog candidates are all negative
- **WHEN** a dialog's target is NONE
- **THEN** all of its candidates carry the negative label

### Requirement: Dialog-level answer selection
The system SHALL select one answer per dialog: the candidate with the highest score if that score exceeds a single global threshold, otherwise NONE. The selected answer SHALL be the candidate's verbatim span text.

#### Scenario: Best candidate passes the threshold
- **WHEN** a dialog has at least one candidate whose score exceeds the threshold
- **THEN** the answer is the verbatim text of the highest-scoring candidate

#### Scenario: No candidate passes the threshold
- **WHEN** every candidate in a dialog scores at or below the threshold
- **THEN** the answer is NONE

#### Scenario: Dialog has no candidates
- **WHEN** the candidate generator produces no candidates for a dialog
- **THEN** the answer is NONE

### Requirement: Threshold tuning protocol
The system SHALL use exactly one global threshold, chosen on out-of-fold predictions over the train split using dialog-grouped cross-validation, maximizing train macro-F1. Per-vertical thresholds SHALL NOT be used. The validation split SHALL be evaluated exactly once after the threshold is fixed.

#### Scenario: Threshold is fixed on out-of-fold scores
- **WHEN** the threshold is selected
- **THEN** it is computed from out-of-fold train scores only, and the same value is applied to every vertical

#### Scenario: Validation is evaluated once
- **WHEN** the validation report is produced
- **THEN** validation predictions are generated exactly once with the frozen threshold, and no validation information influenced fitting or threshold selection

### Requirement: Evaluation report
The system SHALL report, for the validation split: F1 per vertical (Goods, Transport, Realty, Services) computed on exact string match with NONE as a class, the macro-F1 across the four verticals, and the selected threshold value.

#### Scenario: End-to-end run prints the scoreboard
- **WHEN** the classifier entry point is run on train and val
- **THEN** it prints the four per-vertical F1 values, the macro-F1, and the threshold used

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
