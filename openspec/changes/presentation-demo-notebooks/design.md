# Design

## Context

See `proposal.md` for motivation. The repository has a complete CPU inference pipeline with three root-level modules (`candidate_recall.py`, `features.py`, `classifier.py`), an encoder scorer (`bert_span_scorer.py`), and batch prediction (`predict.py`). The evidence for the report already exists in `HANDOFF.md`, `openspec/changes/*/measurements.md`, `scores/*.csv`, `misses.csv`, `answer.csv`, and `artifacts/tiny2-34/`. The shipped bundle uses tiny2, while ModernBERT cleared the OOF gate and has a full-train checkpoint and val score table, but no shipped bundle or declared final decision.

The report must be in Russian, self-contained, and safe to present tomorrow. The validation split is budgeted: tiny2 already has its single frozen record (0.8169), and no notebook may spend validation for ModernBERT or any other configuration. The existing `architecture.md` is stale in several places and is not part of this change.

## Goals / Non-Goals

**Goals:**

- Produce seven executed Russian notebooks under `notebooks/` that read as one report: overview, data, candidates, features, BERT comparison, full pipeline, and experiments.
- Reuse the production modules and precomputed artifacts instead of copying pipeline logic into notebooks.
- Show tiny2 and ModernBERT side by side without declaring the submitted configuration.
- Keep reruns fast and deterministic, with no training, no GPU requirement, and no validation evaluation.
- Cite the source of every headline number and provide the relevant reproduction command.

**Non-Goals:**

- Changing `candidate_recall.py`, `features.py`, `classifier.py`, `bert_span_scorer.py`, `predict.py`, `data/`, `openspec/specs/`, or any score table/artifact.
- Adopting ModernBERT, rebuilding `artifacts/`, or producing a new `answer.csv`.
- Translating or modifying the existing `eda.ipynb`.
- Updating `architecture.md` or `architecture.html`.
- Adding new dependencies or changing the pipeline contract.

## Decisions

**1. Seven notebooks in a fixed narrative order.**
Create `00_overview.ipynb`, `01_data.ipynb`, `02_candidates.ipynb`, `03_features.ipynb`, `04_bert_models.ipynb`, `05_pipeline.ipynb`, and `06_experiments.ipynb`. ASCII filenames avoid link and path problems, while all titles, markdown, plot labels, and table headers inside them are Russian. The overview notebook is both the executive summary and the table of contents. Alternative: five notebooks without a separate overview and data notebook; rejected because the user wants a self-contained report and a dedicated Russian data section.

**2. Self-contained report style with saved outputs.**
Each notebook opens with its question, explains the relevant design decision in Russian, shows computed tables/plots, and ends with a reproduction command or a pointer to the source file for the numbers. All notebooks are executed top-to-bottom with outputs saved. Code identifiers, CLI flags, and file paths stay verbatim. Alternative: short presenter notes with live demos; rejected by the chosen usage mode.

**3. Import production modules and read real artifacts.**
Notebooks import `candidate_recall`, `features`, `classifier`, `bert_span_scorer`, and `predict` from the repository root instead of reimplementing logic. They read `data/`, `scores/`, `misses.csv`, `answer.csv`, and `artifacts/tiny2-34/`. Any small prediction demo writes to a temporary directory, never to `data/`, `scores/`, `models/`, `artifacts/`, or the committed `answer.csv`. Alternative: copy simplified functions into notebooks; rejected because the report would drift from the shipped code.

**4. One small shared helper, no logic duplication.**
Add optional `notebooks/_common.py` for repository-root path setup, loading splits, deterministic dialog fixtures, rendering a dialog with buyer/seller markers, formatting tables, and configuring Cyrillic-capable Matplotlib fonts (`DejaVu Sans`). Pipeline logic stays in the production modules. Each notebook still imports the helper only for presentation plumbing.

**5. Fixed showcase fixtures chosen from train and test.**
Each notebook uses deterministic `chat_id` values and fixed seeds where sampling is needed. Labeled examples come from train so validation targets are never drawn into the report. Prediction examples come from test rows without targets. Implementation selects examples that visibly demonstrate the point, such as a multi-candidate negotiation, a Services trap dialog, an offer-frame case, and a dialog where tiny2 and ModernBERT scores differ.

**6. Dual-encoder policy.**
`00_overview`, `04_bert_models`, and `06_experiments` present two configurations side by side. tiny2 keeps its documented OOF 0.8236 and frozen val 0.8169. ModernBERT shows OOF 0.8419 and the prepared checkpoint/val table as pending, with no val metric computed. The notebooks do not declare a final configuration. Alternative: declare ModernBERT the winner; rejected because the user chose to decide later.

**7. Lightweight execution with no refitting.**
Heavy work stays out of notebook cells. The report reads saved OOF score tables and the existing bundle instead of rerunning 5-fold GBM or TF-IDF fitting. `02_candidates` and label-free feature extraction run on selected dialogs. `05_pipeline` may load the saved tiny2 bundle and score a few test dialogs on CPU only, then display the precomputed 3,349-row `answer.csv`. Reproduction commands for full reruns appear as markdown. Alternative: execute `classifier.py --train-only` or encoder training in a cell; rejected for runtime and GPU contention.

**8. Metric provenance is explicit.**
All comparisons use the official Stepik `2*C/(P+T)` metric on OOF train unless a cell explicitly labels a historical proxy number. The data notebook explains why the label-average metric was replaced. Validation numbers are quoted only as existing frozen records, never recomputed. Each headline table names its source file or run.

**9. Feature display uses the block registry contract.**
`03_features` derives the 11 block descriptions and 34 column names from `features.py` / the bundle manifest rather than hardcoding a parallel list. A selected dialog is displayed through `build_label_free_features`, with fitted columns (`context_score`, `dialog_prior`, `encoder_score`) explained and shown from saved sources. This keeps the report aligned with the registry.

**10. No changes to docs that contradict the report.**
`architecture.md` still contains older tiny2 figures and says ModernBERT is unmeasured. It is left untouched and not cited as a source in the notebooks. The notebooks rely on `HANDOFF.md`, `openspec/changes/*/measurements.md`, and live computation.

## Risks / Trade-offs

- **Gitignored inputs missing on a fresh clone** → state required paths in each notebook and fail with a clear message naming the regeneration command; the report is guaranteed on the prepared presentation machine.
- **Stale outputs if numbers or tables change** → re-execute all notebooks top-to-bottom and verify headline numbers against source files before handoff.
- **Rounding or duplication of headline numbers** → keep one source of truth per table and record the path to that source in the notebook.
- **Notebook accidentally spends validation** → forbid reading `val.csv` targets for scoring/evaluation; only quote the frozen tiny2 record and show `val.csv` statistics in `01_data` as descriptive EDA without model evaluation.
- **Long CPU runtime or GPU contention with llama.cpp** → no training cells, no full classifier reruns, CPU-only small prediction slice, most cells read CSVs.
- **Cyrillic glyph warnings in Matplotlib** → set `DejaVu Sans` in the shared helper and verify every plot renders without missing-glyph warnings.
- **The data notebook exposes placeholder digits as candidates** → document it as an observation of the current raw-text candidate generator; do not change pipeline behavior in this change.
- **User expects a finalized encoder story** → keep both scoreboards and a clear "decision pending single validation run" line so the report stays accurate under either later choice.

## Open Questions

None blocking. Exact showcase `chat_id` values are chosen during implementation from train/test so the examples demonstrate the stated point deterministically.
