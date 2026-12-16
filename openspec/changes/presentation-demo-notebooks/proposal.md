# Proposal

## Why

The solution already has the measured evidence needed for the final presentation, but it is spread across `HANDOFF.md`, OpenSpec measurements, module code, and ignored score tables. The deadline is tomorrow, so the audience needs a clear Russian report that explains candidate generation, feature construction, the encoder comparison, the end-to-end pipeline, and the rejected experiments without rerunning training or spending the validation split again.

## What Changes

- Add seven executed Russian notebooks under `notebooks/`:
  - `00_overview.ipynb`: task, Stepik metric, pipeline architecture, and the two-column scoreboard for tiny2 and ModernBERT.
  - `01_data.ipynb`: data splits, class balance, dialog anatomy, target styles, trap dialogs, max-versus-last evidence, placeholders, and the regex baseline.
  - `02_candidates.ipynb`: the four candidate grammar families, position-aware records, recall table, and real misses.
  - `03_features.ipynb`: the 34 columns in 11 blocks across 3 stages, shown on real dialogs with leakage rules.
  - `04_bert_models.ipynb`: tiny2 vs ModernBERT comparison, length ceilings, token-overlap pooling, OOF evidence, and the dropped encoder.
  - `05_pipeline.ipynb`: one dialog from payload to final answer, the v2 artifact bundle, and batch prediction to `answer.csv`.
  - `06_experiments.ipynb`: the pre-registered gate, rejected experiments with reasons, delta chart, and lessons.
- Add an optional small `notebooks/_common.py` helper for repository paths, data loading, dialog display, and Cyrillic plot styling.
- Present both encoder configurations side by side. ModernBERT stays an OOF-measured challenger; the notebooks do not evaluate ModernBERT on validation or declare the submitted configuration.
- Keep the notebooks read-only with respect to the pipeline: they import production modules and read `data/`, `scores/`, `models/`, and `artifacts/`, and they save their own outputs only inside the notebook files.

## Capabilities

No capability changes. This change adds presentation report artifacts only; the candidate generator, classifier, encoder scorer, prediction bundle, and metric behavior remain unchanged. Specs are deliberately skipped with `skip_specs: true`.

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- New files: `notebooks/00_overview.ipynb` through `notebooks/06_experiments.ipynb`, plus optional `notebooks/_common.py`.
- No changes to `candidate_recall.py`, `features.py`, `classifier.py`, `bert_span_scorer.py`, `predict.py`, `data/`, `openspec/specs/`, or existing change records.
- No new dependencies; notebooks use packages already present in the environment.
- No validation evaluation is performed by any notebook.
- `architecture.md` and `architecture.html` are out of scope and may contain stale figures; they are not updated by this change.
