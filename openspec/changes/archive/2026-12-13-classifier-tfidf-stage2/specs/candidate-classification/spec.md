# Spec Delta

## Purpose

Extend the `candidate-classification` capability so the per-candidate score reflects not only the candidate's own numeric and dialog-structure features, but also the local lexical context around the number and the dialog's overall likelihood of containing an acceptable price. All existing requirements (position-aware export, per-candidate scoring semantics, dialog-level answer selection, the single-global-threshold protocol, the evaluation report, and the no-new-dependencies constraint) are preserved unchanged.

## ADDED Requirements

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