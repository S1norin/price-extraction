# Spec Delta

## MODIFIED Requirements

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
- **THEN** it joins the shipped encoder score table and proceeds with the 34-column matrix

#### Scenario: Missing default encoder table fails loudly
- **WHEN** the default encoder score table is absent
- **THEN** the run stops with an error naming the expected path and the command to generate it, and it does not silently fall back to the classic stack

#### Scenario: Classic fallback is explicit
- **WHEN** the classifier is run with the classic flag
- **THEN** the encoder score column is omitted, the matrix uses the classic width, and the run records the encoder score as absent

#### Scenario: Conflicting scoring flags are rejected
- **WHEN** the classic flag is combined with an encoder score, validation-score, or model flag, or with artifact saving
- **THEN** the run stops with an error instead of choosing a mode silently

#### Scenario: Encoder path flags name the encoder score inputs
- **WHEN** the user overrides the encoder score table, encoder validation-score table, or encoder checkpoint
- **THEN** the command accepts `--bert-scores`, `--bert-val-scores`, and `--bert-model`, and the former `--scores`, `--val-scores`, and `--encoder-model` names are rejected

#### Scenario: Artifact saving stays encoder-only
- **WHEN** artifact saving is requested
- **THEN** the run requires an encoder score table and an encoder checkpoint, resolves their defaults when not overridden, and produces the same 34-column self-contained bundle contract
