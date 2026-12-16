# Spec Delta

## ADDED Requirements

### Requirement: Dialog-level priced-versus-NONE auxiliary encoder objective

The span scorer SHALL support an optional training variant that adds a fixed-weight dialog-level binary auxiliary loss on whether the dialog contains an acceptable price at all, using the same single dialog encoding pass and a dialog representation from that pass. The candidate span score table SHALL keep its existing row, location, score-range, and fold semantics, and any auxiliary variant SHALL be evaluated only through the shared train-only OOF gate with no validation targets.

#### Scenario: Auxiliary label comes from train targets only

- **WHEN** the auxiliary encoder variant is trained on a training fold
- **THEN** its dialog-level positive label is derived only from that fold's train targets, grouped by dialog id, with no validation target read

#### Scenario: Auxiliary objective keeps the score-table contract

- **WHEN** an auxiliary encoder variant writes its OOF train table
- **THEN** the table has the existing location key columns, one score in [0, 1] per generated candidate, the encoder and fold identifiers, and writes to a new table path without overwriting existing tiny2 or ModernBERT tables

#### Scenario: Auxiliary variant is gated on OOF train

- **WHEN** the auxiliary encoder variant is compared with the baseline encoder
- **THEN** the comparison reports fixed-threshold official OOF macro-F1 and per-vertical F1s and the variant replaces the baseline encoder only if the shared gate passes

## MODIFIED Requirements

### Requirement: Both encoders are measured before one ships

The scorer SHALL be runnable with either of the two candidate encoders selected by a single parameter, and an encoder or auxiliary-objective ship decision SHALL be made only on out-of-fold train macro-F1 and per-vertical out-of-fold F1 through the shared fixed-threshold gate, with no validation evaluation used to choose between them.

#### Scenario: Encoder is a parameter

- **WHEN** the scorer is run for the second encoder
- **THEN** the same script produces scores without code changes beyond the encoder parameter

#### Scenario: Ship decision uses train signal only

- **WHEN** the two encoders or an auxiliary-objective variant are compared
- **THEN** the comparison reports out-of-fold train macro-F1 and the four per-vertical out-of-fold F1s, and no validation number appears in the decision

#### Scenario: ModernBERT OOF table is measured before selection

- **WHEN** the encoder experiment runs the ModernBERT candidate
- **THEN** its train-side scores are emitted out of fold to a separate score table with the same dialog-grouped fold assignment as the classifier, and the existing tiny2 table remains unchanged

#### Scenario: Auxiliary objective does not bypass encoder gating

- **WHEN** a dialog-level auxiliary encoder variant is proposed
- **THEN** it is compared on the same split, fold map, fixed threshold, bootstrap, and seed checks before it can replace the baseline encoder
