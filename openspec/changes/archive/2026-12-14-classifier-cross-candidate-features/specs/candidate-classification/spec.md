# Spec Delta

## ADDED Requirements

### Requirement: Cross-candidate surface features
The per-candidate feature record SHALL include two cross-candidate surface features. The first SHALL be a last-price-turn flag that is 1 when no later candidate in the same dialog carries a parseable numeric value, and 0 otherwise. The second SHALL be the character length of the candidate span. Both features SHALL be computed from the candidate list and the span text alone, with no target label and no fold-dependent statistic, so the same function produces the same values on train, validation and test. These features SHALL NOT change the score interpretation, the positive-label rule, the single global threshold, or the answer-selection rule.

#### Scenario: A later numeric candidate clears the flag
- **WHEN** a dialog has an earlier candidate carrying a price and a later candidate carrying a number
- **THEN** the earlier candidate's last-price-turn flag is 0 and the later candidate's flag is 1

#### Scenario: The final numeric candidate keeps the flag
- **WHEN** no candidate after a given candidate carries a parseable number
- **THEN** that candidate's last-price-turn flag is 1

#### Scenario: Surface length is the verbatim span length
- **WHEN** the candidate span is `12,5к`
- **THEN** the surface-length feature is 5

#### Scenario: The features are label-free
- **WHEN** the features are computed for the validation split
- **THEN** no train or validation target is read, and the same dialog produces the same two values as it did on the train split

#### Scenario: The selection rule is unchanged
- **WHEN** the two features are present in the matrix
- **THEN** the answer is still the highest-scoring candidate above the single global threshold, with the existing reconciliation rule unchanged
