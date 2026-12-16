# Spec Delta

## MODIFIED Requirements

### Requirement: Scores come from a dialog-level encoding
The scorer SHALL score all candidates of a dialog in a single encoding pass over that dialog's messages at the selected encoder's own maximum sequence length, and SHALL NOT re-encode one dialog separately per candidate. The encoded dialog SHALL make each message's speaker role visible using a buyer marker for buyer messages and a seller marker for seller messages, and the assembled text SHALL be derived from the same message order and message text. A dialog longer than the encoder ceiling SHALL be reduced by a truncation rule that is stated and applied consistently to every such dialog.

#### Scenario: One pass covers every candidate of a dialog
- **WHEN** a dialog with several candidates is scored
- **THEN** all of its candidates receive scores from the same encoding pass over the dialog text

#### Scenario: Speaker roles are visible to the encoder
- **WHEN** a dialog contains both buyer and seller messages
- **THEN** each message in the assembled dialog carries the marker for its `side`, with buyer messages marked as buyer and seller messages marked as seller

#### Scenario: Role markers preserve candidate locations
- **WHEN** a buyer message candidate is scored with role markers present
- **THEN** its emitted table record keeps the same `chat_id`, message index, and message-local start and end offsets it has without role markers

#### Scenario: Whole dialogs fit inside the encoder ceiling
- **WHEN** the scorer runs on a split whose dialogs all fit the selected encoder's maximum sequence length
- **THEN** no dialog is truncated and every candidate is scored from the full dialog text

#### Scenario: An over-ceiling dialog is truncated by a stated rule
- **WHEN** a dialog exceeds the selected encoder's maximum sequence length
- **THEN** the same truncation rule is applied to every such dialog, and the scorer reports how many dialogs were truncated
