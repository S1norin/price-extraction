# price-prediction Specification

## Purpose
Produce the required `answer.csv` predictions for unlabeled dialogs from a self-contained trained artifact bundle, using the fine-tuned encoder live at prediction time without retraining, refitting, or changing the classifier contract.

## Requirements

### Requirement: Self-contained prediction artifact bundle

The system SHALL save a prediction artifact bundle from a train-only run that contains the fitted classifier state, the fine-tuned encoder checkpoint, and a manifest describing the feature order, frozen threshold, encoder identity, candidate vocabulary, and schema versions. Saving the bundle SHALL NOT read the validation split or change the frozen threshold protocol.

#### Scenario: Bundle is complete and self-contained
- **WHEN** a train-only run saves prediction artifacts to a target directory
- **THEN** the directory contains the manifest, the fitted classifier state (final gradient-boosting model, both stage-2 TF-IDF and logistic helpers, vertical priors, and style-preference table), and the encoder checkpoint, and prediction can load it using that directory alone

#### Scenario: Saving does not read validation
- **WHEN** artifacts are saved from a train-only execution
- **THEN** no validation payload or validation target is read during threshold selection, final model fitting, or artifact writing, and the threshold equals the value selected on out-of-fold train predictions

#### Scenario: Mismatched bundle is rejected
- **WHEN** the manifest's feature order, schema version, or encoder identity disagrees with the loaded artifacts or the generated prediction rows
- **THEN** prediction stops with an error naming the mismatch instead of producing answers

### Requirement: Live encoder scoring at prediction time

The system SHALL score candidate spans for prediction with the saved fine-tuned encoder loaded from the artifact bundle. Each dialog SHALL be encoded in one pass at the encoder's own sequence ceiling with the existing overlap-based span readout, and prediction SHALL NOT require an intermediate score-table file. The encoder SHALL be mandatory for the 34-column prediction bundle.

#### Scenario: Encoder scores candidates live
- **WHEN** prediction runs on an unlabeled dialog with candidates
- **THEN** every candidate receives an encoder score in [0, 1] from the loaded fine-tuned encoder in one dialog pass, without reading or writing a score-table CSV

#### Scenario: Device selection follows availability
- **WHEN** the prediction device is not explicitly set
- **THEN** the accelerator is used when available and the CPU otherwise, and scoring produces the same candidate semantics on either device

#### Scenario: Missing encoder fails loudly
- **WHEN** the bundle's encoder checkpoint is missing or cannot be loaded
- **THEN** prediction stops with an error naming the missing or invalid checkpoint and does not silently fall back to the 33-column classic stack

### Requirement: Batch prediction from an unlabeled CSV

The system SHALL accept an input CSV with the task schema (`chat_id`, `vertical`, `payload`) without requiring a `target` column and SHALL produce exactly one prediction per input dialog. The prediction SHALL run candidate generation, the existing 31 hand-crafted features, the saved stage-2 helpers, the live encoder score, the saved final model with the frozen global threshold, and the existing surface-style reconciliation.

#### Scenario: Test split produces one answer per dialog
- **WHEN** prediction runs on `data/test.csv`
- **THEN** the output contains one row for every input `chat_id`, including dialogs with no candidate

#### Scenario: Candidate-less dialog answers NONE
- **WHEN** an input dialog produces no candidates
- **THEN** its answer is `NONE`

#### Scenario: Prediction uses only train-fitted state
- **WHEN** prediction runs with an input that includes or omits a `target` column
- **THEN** the input target is never used, no model, helper, vocabulary, or threshold is fitted or changed during prediction, and all values come from the loaded artifact bundle

### Requirement: Prediction output contract

The system SHALL write an UTF-8 comma-delimited CSV with the exact header `chat_id,target_price`. Every input dialog SHALL appear exactly once, `chat_id` SHALL be preserved as a string, and `target_price` SHALL be the verbatim selected candidate span or uppercase `NONE`. Fields containing a comma SHALL be quoted so the written CSV can be parsed back without losing the price text.

#### Scenario: Header and row identity
- **WHEN** prediction finishes for an input split
- **THEN** the output header is exactly `chat_id,target_price` and the set of output `chat_id` values equals the input set with no empty target field

#### Scenario: Comma price is preserved
- **WHEN** the selected answer is `12,5к`
- **THEN** the written row contains `12,5к` as one valid CSV field, quoted so a CSV reader recovers the exact string

#### Scenario: Answers stay verbatim
- **WHEN** a dialog receives a price answer
- **THEN** the answer is exactly the text of a candidate span produced by the candidate generator, with no numeric rewriting, unit conversion, or trimming beyond the candidate grammar

### Requirement: Prediction parity with the offline encoder table

The live encoder scoring path SHALL agree with the existing offline encoder score table when both are produced from the same checkpoint. A parity check SHALL compare scores on a sample of dialogs against `scores/tiny2_val.csv` using the existing `models/tiny2_fulltrain.pt` checkpoint, without re-running or changing the single validation evaluation of the shipped configuration.

#### Scenario: Live scores match the offline table
- **WHEN** the same sample of validation dialogs is scored live with the saved full-train encoder
- **THEN** each candidate's live score matches the corresponding row in the offline score table within the recorded numerical tolerance

#### Scenario: Validation protocol is not re-spent
- **WHEN** the parity check or prediction selfcheck runs
- **THEN** it does not select a threshold, tune a configuration, or run a second validation evaluation
