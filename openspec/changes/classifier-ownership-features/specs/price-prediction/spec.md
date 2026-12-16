# Spec Delta

## MODIFIED Requirements

### Requirement: Live encoder scoring at prediction time

The system SHALL score candidate spans for prediction with the saved fine-tuned encoder loaded from the artifact bundle. Each dialog SHALL be encoded in one pass at the encoder's own sequence ceiling with the existing overlap-based span readout, and prediction SHALL NOT require an intermediate score-table file. The encoder SHALL be mandatory for the 37-column prediction bundle.

#### Scenario: Encoder scores candidates live
- **WHEN** prediction runs on an unlabeled dialog with candidates
- **THEN** every candidate receives an encoder score in [0, 1] from the loaded fine-tuned encoder in one dialog pass, without reading or writing a score-table CSV

#### Scenario: Device selection follows availability
- **WHEN** the prediction device is not explicitly set
- **THEN** the accelerator is used when available and the CPU otherwise, and scoring produces the same candidate semantics on either device

#### Scenario: Missing encoder fails loudly
- **WHEN** the bundle's encoder checkpoint is missing or cannot be loaded
- **THEN** prediction stops with an error naming the missing or invalid checkpoint and does not silently fall back to the 36-column classic stack

### Requirement: Batch prediction from an unlabeled CSV

The system SHALL accept an input CSV with the task schema (`chat_id`, `vertical`, `payload`) without requiring a `target` column and SHALL produce exactly one prediction per input dialog. The prediction SHALL run candidate generation, the existing 34 hand-crafted features, the saved stage-2 helpers, the live encoder score, the saved final model with the frozen global threshold, and the existing surface-style reconciliation.

#### Scenario: Test split produces one answer per dialog
- **WHEN** prediction runs on `data/test.csv`
- **THEN** the output contains one row for every input `chat_id`, including dialogs with no candidate

#### Scenario: Candidate-less dialog answers NONE
- **WHEN** an input dialog produces no candidates
- **THEN** its answer is `NONE`

#### Scenario: Prediction uses only train-fitted state
- **WHEN** prediction runs with an input that includes or omits a `target` column
- **THEN** the input target is never used, no model, helper, vocabulary, or threshold is fitted or changed during prediction, and all values come from the loaded artifact bundle
