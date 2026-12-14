# Spec Delta — candidate-classification

## ADDED Requirements

### Requirement: Deal-closure negotiation features
The per-candidate score SHALL incorporate negotiation-outcome signals that
distinguish a dialog where an acceptable price was actually agreed from a
price-shopping dialog that never closed: whether the candidate value appears
only inside interrogative turns, whether the number sits adjacent to
dimension, size, time-slot, or model-number patterns, whether a seller quote was
never acknowledged by the buyer, whether the dialog ends in buyer hesitation, and
whether the number is a third-party retelling ("someone else said", "I found it
for"). These signals SHALL enter the scorer as additional per-candidate features
and SHALL NOT act as a hard gate, a second threshold, or a replacement for the
existing feature set or answer-selection rule.

#### Scenario: Unclosed price-shopping dialogs are down-weighted
- **WHEN** a NONE dialog contains quoted numbers but the buyer never acknowledged any price and the dialog ends in hesitation
- **THEN** its candidates receive lowered scores, reducing the rate at which such dialogs clear the single global threshold

#### Scenario: The features are signals, not rules
- **WHEN** a deal-closure feature fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the threshold, and the answer-selection rule (highest score above the single global threshold) is unchanged

#### Scenario: Deal-closure features are leakage-free
- **WHEN** the deal-closure signal is fitted or mined
- **THEN** it is fitted on train labels and train targets only, produced out-of-fold by dialog-grouped cross-validation, and no validation information enters any fitted artifact

## MODIFIED Requirements

### Requirement: Dialog-level answer selection
The system SHALL select one answer per dialog: the candidate with the highest
score if that score exceeds a single global threshold, otherwise NONE. When the
highest-scoring candidate above the threshold carries no surface style counted in
the distribution mined from train targets, and another above-threshold candidate
normalizes to the same numeric value while carrying a counted style, the selected
answer SHALL be that counted candidate's surface form (for example spaced versus
glued unit abbreviations, or plain versus dotted number forms). When both
candidates carry counted styles, the higher score SHALL win. The selected answer
SHALL be the candidate's verbatim span text, and reconciliation SHALL NOT change
the numeric value chosen or introduce any threshold.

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