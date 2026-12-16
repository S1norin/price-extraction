# Spec Delta

## ADDED Requirements

### Requirement: Role-marker mode for encoder artifact saving

The classifier SHALL accept an explicit encoder role-marker flag for encoder-backed artifact saving, SHALL record that mode in the saved bundle manifest, and SHALL treat a missing mode as unprefixed. The flag SHALL be rejected when combined with the classic stack or when it has no encoder artifact-saving effect. Threshold selection SHALL continue to use out-of-fold train scores from the configured score table, and the single validation evaluation protocol SHALL remain unchanged.

#### Scenario: Role-mode artifact save records the mode
- **WHEN** the classifier saves an encoder bundle with the role-marker flag enabled
- **THEN** the saved manifest records the enabled role-marker mode and the classifier reports the role input mode with the bundle

#### Scenario: Default save remains unprefixed
- **WHEN** the classifier saves an encoder bundle without the role-marker flag
- **THEN** the saved manifest records unprefixed mode or omits the field, and existing bundle behavior is preserved

#### Scenario: Conflicting classic and role flags are rejected
- **WHEN** the classic flag is combined with the role-marker flag
- **THEN** the run stops with an error instead of selecting a mode silently

#### Scenario: Threshold still comes from out-of-fold role scores
- **WHEN** the classifier builds a bundle from a role-conditioned out-of-fold score table
- **THEN** the threshold is selected on those out-of-fold train scores under the existing single-global-threshold protocol, and no validation target is read
