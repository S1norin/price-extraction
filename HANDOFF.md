# HANDOFF — Avito price classifier: TF-IDF + stage-2 increment

## Original task & constraints
Improve the classic-stack price classifier in `/home/sinorin/jupyter/Avito`. User chose the
"stronger classic increment" direction (TF-IDF context + stage-2 dialog features), NOT the
quick-win tiebreak and NOT Colab BERT. Hard constraints: scikit-learn/pandas/numpy/scipy only
(no lightgbm/xgboost/catboost, no GPU); CPU only; single root-level file convention; `data/`
read-only; validation evaluated exactly once with a frozen global threshold; every mined
statistic from train targets only; internship take-home — no code/features/regexes copied from
the three public solutions reviewed (architecture only). User prefers action over ceremony
("bro can you just start"); do not stop to ask for confirmation on direction.

## Completed this session
1. **Previous change `classifier-classic-stack` finished: 8/8 tasks, `openspec` reports
   `all_done`.** `classifier.py` (new, repo root) + position-aware export in
   `candidate_recall.py`. Baseline result: **val macro-F1 0.7638** (Goods 0.8167,
   Transport 0.8069, Realty 0.7692, Services 0.6626), frozen threshold **0.019063**,
   OOF train macro-F1 0.7209. Baseline floor 0.383; public non-BERT reference 0.817.
   NOT archived, NOT committed. HEAD = `2cd4e9a`.
2. **Error autopsy of the 770 val misses** (3621 dialogs, 65.1% NONE; 1084 NONE dialogs
   have candidates):
   - `false_price` **605** (NONE dialogs priced; 56% FP over candidate-bearing NONE) — the wall.
   - `wrong_span` 135: 54 same-normalized-value surface noise (trailing-dot variants; train
     targets prefer non-dotted form 43:2), 81 different-value mis-ranks.
   - `recall_miss` 28 (ceiling), `no_candidate` 2. Oracle fix of wrong_span alone → 0.9397.
3. **New OpenSpec change `classifier-tfidf-stage2` created; all 4 artifacts done and
   `openspec validate` passes**: proposal.md, specs/candidate-classification/spec.md (ADDED
   requirements: context-aware scoring, stage-2 dialog price prior), design.md, tasks.md.
   Hindsight initiative captured: page `kp-627a7ea6d6ee4db6ab337465fdcd9157`.

## Key design decisions (in openspec/changes/classifier-tfidf-stage2/design.md)
- Two new **feature columns** (`context_score`, `dialog_prior`) into the existing GBM — NOT a
  hard gate/second threshold (spec forbids it). Answer selection + single global threshold stay.
- Context = ±120-char window around span inside its buyer message.
- Dialog text = concatenation of ALL messages (buyer+seller); prior label = `target != NONE`.
- `TfidfVectorizer` word (1,2)-grams, `sublinear_tf`, `min_df=3`, `max_features=30000`,
  `token_pattern=r"(?u)\b\w+\b"`; `LogisticRegression(lbfgs, max_iter=1000, random_state=42)`;
  dialog model adds `class_weight="balanced"`.
- OOF: context model GroupKFold(5) by `chat_id`; dialog model KFold(5) over dialogs; val from
  full-train fits. GBM's existing GroupKFold threshold loop untouched, runs on augmented matrix.
- `build_contexts(df, wp, tp)` must stay row-aligned with `build_dataset` (same itertuples +
  `dialog_candidates_pos` order); dialog prior broadcast over contiguous candidate blocks.

## Remaining work (tasks.md order — NONE started yet)
1.1 `candidate_context` + `build_contexts` in classifier.py (alignment assertions).
2.1 context scorer (OOF on train, full-fit on val). 2.2 dialog prior (KFold OOF, balanced).
3.1 append 2 columns to feature matrix (X_train.shape[1] == len(FEATURES)+2).
3.2 extend selfcheck; GBM trains on augmented matrix.
4.1 run pipeline; OOF train macro-F1 must beat 0.7209 (develop on OOF ONLY, not val).
4.2 evaluate val exactly once; compare vs 0.7638 / 0.817.
5.1 keep no-lightgbm assertion; CPU-only run.
Then: check off tasks.md boxes, report results. Do NOT evaluate val more than once.

## Gotchas
- `openspec` CLI: use `openspec status --change <id>` / `openspec instructions apply --change
  "<id>" --json`. Delta specs against a capability not yet in `openspec/specs/` validate fine
  (previous change did the same); no need to archive first.
- `classifier.py` structure: `build_dataset` → (X, y, chats, spans) rows contiguous per dialog;
  `group_runs`, `pick_answers`, `threshold_search` (descending sweep), `macro_f1_by_vertical`,
  `selfcheck`, `main`. FEATURES list currently 22 entries.
- Known deviation already accepted: design of previous change expected Realty median "in the
  millions"; verified train medians are Realty 23k (bimodal), Goods 2k; selfcheck asserts the
  verified profile.
- Working tree uncommitted: modified `candidate_recall.py`, `openspec/changes/classifier-classic-stack/*`;
  new `classifier.py`, `openspec/changes/classifier-tfidf-stage2/*`, `HANDOFF.md`.
- Hindsight: search pages before bugs/tests/new work; credit hits with the exact blockquote
  format; pages were mostly "Generating content..." — retry reads if grounding needed.