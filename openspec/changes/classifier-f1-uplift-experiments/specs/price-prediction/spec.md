# Spec Delta

## MODIFIED Requirements

### Requirement: Self-contained prediction artifact bundle

The system SHALL save a prediction artifact bundle from a train-only run that contains the fitted classifier state for the accepted experiment configuration, the fine-tuned encoder checkpoint, and a manifest describing the accepted feature contract, model family or ensemble members, frozen threshold, encoder identity, candidate vocabulary, and schema versions. Saving the bundle SHALL NOT read the validation split or change the frozen threshold protocol.

#### Scenario: Bundle is complete and self-contained

- **WHEN** a train-only run saves prediction artifacts to a target directory
- **THEN** the directory contains the manifest, the fitted classifier state (the accepted model or ensemble members, both stage-2 TF-IDF and logistic helpers, vertical priors, and the style-preference table), and the encoder checkpoint, and prediction can load it using that directory alone

#### Scenario: Accepted variant contract is recorded in the manifest

- **WHEN** artifacts are saved after an experiment combination is accepted
- **THEN** the manifest records the accepted schema version, ordered feature names, model family or ensemble metadata, vertical/text feature flags if present, frozen threshold, and encoder identity

#### Scenario: Saving does not read validation

- **WHEN** artifacts are saved from a train-only execution
- **THEN** no validation payload or validation target is read during threshold selection, final model fitting, or artifact writing, and the threshold equals the value selected on out-of-fold train predictions

#### Scenario: Mismatched bundle is rejected

- **WHEN** the manifest's feature order, model-family or ensemble metadata, schema version, or encoder identity disagrees with the loaded artifacts or the generated prediction rows
- **THEN** prediction stops with an error naming the mismatch instead of producing answers

#### Scenario: Legacy mismatched bundle is rejected with a rebuild message

- **WHEN** prediction is asked to load a bundle whose contract predates an accepted experiment configuration
- **THEN** it stops with an error naming the unsupported contract and the rebuild command instead of applying the old feature or model contract

### Requirement: Live encoder scoring at prediction time

The system SHALL score candidate spans for prediction with the saved fine-tuned encoder loaded from the artifact bundle. Each dialog SHALL be encoded in one pass at the encoder's own sequence ceiling with the existing overlap-based span readout, and prediction SHALL NOT require an intermediate score-table file. The encoder SHALL be mandatory for the accepted default prediction bundle, and its score column SHALL feed the accepted feature contract and answer selector.

#### Scenario: Encoder scores candidates live

- **WHEN** prediction runs on an unlabeled dialog with candidates
- **THEN** every candidate receives an encoder score in [0, 1] from the loaded fine-tuned encoder in one dialog pass, without reading or writing a score-table CSV

#### Scenario: Accepted encoder variant uses its saved checkpoint

- **WHEN** the accepted experiment configuration selects a different encoder or encoder table
- **THEN** prediction loads that saved checkpoint named by the manifest and produces scores with the same candidate-location semantics

#### Scenario: Device selection follows availability

- **WHEN** the prediction device is not explicitly set
- **THEN** the accelerator is used when available and the CPU otherwise, and scoring produces the same candidate semantics on either device

#### Scenario: Missing encoder fails loudly

- **WHEN** the bundle's encoder checkpoint is missing or cannot be loaded
- **THEN** prediction stops with an error naming the missing or invalid checkpoint and does not silently fall back to the classic stack

### Requirement: Batch prediction from an unlabeled CSV

The system SHALL accept an input CSV with the task schema (`chat_id`, `vertical`, `payload`) without requiring a `target` column and SHALL produce exactly one prediction per input dialog. The prediction SHALL run candidate generation, the accepted candidate feature contract and vertical/text features, the saved stage-2 helpers, the live encoder score, the accepted model or ensemble with the frozen single global threshold, and the accepted surface-style reconciliation.

#### Scenario: Test split produces one answer per dialog

- **WHEN** prediction runs on `data/test.csv`
- **THEN** the output contains one row for every input `chat_id`, including dialogs with no candidate

#### Scenario: Candidate-less dialog answers NONE

- **WHEN** an input dialog produces no candidates
- **THEN** its answer is `NONE`

#### Scenario: Prediction uses only train-fitted state

- **WHEN** prediction runs with an input that includes or omits a `target` column
- **THEN** the input target is never used, no model, helper, vocabulary, or threshold is fitted or changed during prediction, and all values come from the loaded artifact bundle

#### Scenario: Accepted variant prediction matches its saved contract

- **WHEN** prediction builds features or ensemble scores for the accepted configuration
- **THEN** the feature order, vertical/text feature flags, model-family metadata, and frozen threshold match the manifest and answer selection uses the single global threshold

### Requirement: Prediction parity with the offline encoder table

The live encoder scoring path SHALL agree with the accepted encoder's offline score table when both are produced from the same checkpoint. A parity check SHALL compare scores on a sample of dialogs against the accepted encoder's offline table and checkpoint without re-running or changing the single validation evaluation of the shipped configuration.

#### Scenario: Live scores match the offline table

- **WHEN** the same sample of validation dialogs is scored live with the accepted full-train encoder
- **THEN** each candidate's live score matches the corresponding row in the accepted offline table within the recorded numerical tolerance

#### Scenario: Validation protocol is not re-spent

- **WHEN** the parity check or prediction selfcheck runs
- **THEN** it does not select a threshold, tune a configuration, or run a second validation evaluation
