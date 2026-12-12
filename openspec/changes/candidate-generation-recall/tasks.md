# Tasks

## 1. Scaffolding

- [x] 1.1 Create `candidate_recall.py` at repo root with a data loader that reads `data/train.csv` and `data/val.csv` (chat_id as str, payload parsed into a message list); verify by running the script and confirming it prints row counts 19876 (train) and 3621 (val)

## 2. Candidate grammar

- [x] 2.1 Implement digit-run candidate generation with separator variants and subsequence splits of adjacent digit groups (e.g. "400000 или 500000" yields both; "2 700" yields whole and parts, capped and deduplicated); verify with spot checks on those two inputs plus "12,5" and "1.430.000"
- [x] 2.2 Implement word-number candidates: mine the vocabulary from train targets only, with a fixed fallback list (миллион, лям, сотка/сотку, полтинник, пол цены, ...); verify the mined vocabulary covers all 77 word-only train targets
- [x] 2.3 Implement right-boundary unit enumeration: up to 3 following tokens from {к, тыс, тысяч, тыщ, т, р, руб, руб., млн, млрд, ₽, т.р., тыс.р.} emitted with and without trailing dot as separate candidates; verify "1000 руб." produces variants that include and exclude the unit and the dot

## 3. Recall measurement

- [x] 3.1 Implement exact-match join: candidate equals target after stripping only leading/trailing whitespace; compute recall per split (train, val) overall and per vertical over priced dialogs; verify by hand-rechecking a random sample of 20 priced train dialogs against the printed table
- [x] 3.2 Write `misses.csv` with columns chat_id, vertical, split, target, candidate count, dialog excerpt for every non-recalled priced dialog; verify the file exists, has the exact columns, and every row's target is absent from that dialog's candidate list

## 4. Verdict

- [x] 4.1 Print the verdict line per the declared thresholds (>= 0.98 proceeds, < 0.97 generator bottleneck, 0.97-0.98 requires miss-list inspection), compare against the ~99.2% public reference figure, and record the outcome in the run output; verify by running the full script end to end on CPU and confirming the verdict appears alongside the per-vertical recall table