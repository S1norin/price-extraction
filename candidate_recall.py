"""Candidate generation and recall measurement for the Avito price task.

Stage 1 of the extraction pipeline: enumerate verbatim price-span candidates
from buyer messages and measure exact-match recall against labeled targets.
See openspec/changes/candidate-generation-recall/ for the contract.
"""

import json
import re

import pandas as pd

DATA_DIR = "data"
SPLITS = ("train", "val")

# A digit run starts and ends with a digit; spaces/commas/dots inside are
# kept so "12,5" and "1.430.000" stay single spans.
RUN = re.compile(r"\d[\d\s.,]*\d|\d")
SEP = re.compile(r"\s+")
MAX_SUBSEQUENCES = 3

DIGIT = re.compile(r"\d")

# Fixed fallback word-numbers (design.md decision 2); the mined vocabulary
# from train targets is added on top at runtime.
WORD_FALLBACK = [
    "миллион", "лям", "сотка", "сотку", "полтинник", "пол цены",
    "тысяча", "тысячу", "тысяч", "полмиллиона", "полтора",
    "единичку", "десятку", "пятёрку", "пару т",
]


def mine_word_vocab(train_df: pd.DataFrame) -> list[str]:
    """Mine word-number vocabulary from train word-only targets ONLY.

    Collects the full target phrases (verbatim, including typos and case
    variants) plus their individual tokens, unioned with the fixed fallback
    list. Val labels are never consulted (design constraint).
    """
    priced = train_df.loc[train_df.target != "NONE", "target"]
    word_targets = [t for t in priced if not DIGIT.search(t)]
    vocab: set[str] = set(word_targets)
    for t in word_targets:
        vocab.update(t.split())
    vocab.update(WORD_FALLBACK)
    # longest first so combined-alternation matching prefers phrases
    return sorted(vocab, key=len, reverse=True)


def build_word_pattern(vocab: list[str]) -> re.Pattern:
    """One case-insensitive alternation over the vocabulary, longest first.

    Single-character terms (e.g. the 'т' mined from 'пару т') are wrapped in
    word boundaries so they match a standalone token, not a letter inside a
    word like 'полтинник'.
    """
    parts = []
    for t in vocab:
        esc = re.escape(t)
        if len(t) == 1:
            esc = rf"\b{esc}\b"
        parts.append(esc)
    return re.compile("|".join(parts), re.IGNORECASE)


def _word_candidates_pos(text: str, pattern: re.Pattern) -> list[tuple[str, int, int]]:
    """Word-number candidates as (span, start, end) triples, deduplicated."""
    seen: set[str] = set()
    out: list[tuple[str, int, int]] = []
    for m in pattern.finditer(text):
        span = m.group(0)
        if span not in seen:
            seen.add(span)
            out.append((span, m.start(), m.end()))
    return out


def word_candidates(text: str, pattern: re.Pattern) -> list[str]:
    """Verbatim word-number spans found in a message, deduplicated."""
    return [c for c, _, _ in _word_candidates_pos(text, pattern)]


# Unit tokens recognised to the right of a digit run. Widened from the
# design's base set to cover the inflected/abbreviated/currency forms the
# recall measurement exposed (рублей, тр, тысч, мил, рэ, дирхам, ...).
UNITS = {
    "к", "тыс", "тысяч", "тысящ", "тыщ", "тысч", "тр", "т", "р",
    "руб", "рубл", "рублей", "рубля",
    "млн", "мил", "мл", "млрд",
    "₽", "рэ", "дирхам", "доллар", "долларов", "евро",
    "$", "€", "£", "¥",
    "т.р", "тыс.р",
}
# Multi-word and inflected tail forms: rent / per-unit suffixes (Realty rent
# uses 'в месяц', 'руб/мес'; Services/Realty use 'за квадрат', 'в сутки') plus
# inflected million-words that only appear next to digits ('6 миллионов').
EXTRA_TAILS = {
    "в месяц", "за месяц", "в сутки", "за сутки", "за квадрат", "за метр",
    "руб/мес", "/мес", "в год", "за год",
    "миллионов", "миллиона", "миллиардов", "миллиарда",
}
MAX_UNIT_TOKENS = 3
# Magnitude scale tokens (million/thousand families) that let a digit run be
# joined with ANOTHER digit run in a mixed-scale composite ('2м 400',
# '1 млн 200', 'миллион 100'). Currency units (руб/р/₽) are deliberately NOT
# here, so '100 руб 200' stays two separate candidates instead of merging.
_SCALE_TOKENS = {
    "м", "мл", "мил", "млн", "млрд",
    "тыс", "тысящ", "тыщ", "тысч", "тр",
    "миллион", "миллиона", "миллионов", "милион", "милиона",
    "тысяч", "тысячи", "тысяча",
}
# A composite may span at most this many parts (digit runs + scale tokens +
# trailing units); '1 млн 100 тыс. рублей' is 5 parts.
MAX_COMPOSITE_PARTS = 6
# Separators allowed between a run and a unit token, or between unit tokens:
# none (glued, e.g. '200т'), a space, or a non-breaking space.
_TAIL_SEP = re.compile(r"[ \t\xa0]*")


def build_tail_pattern(word_vocab: list[str]) -> re.Pattern:
    """Alternation of unit literals + mined single-word terms, longest first.

    Each literal allows an optional trailing dot and must end on a token
    boundary ((?!\\w)) so '5 раз' does not yield a spurious '5 р'.
    """
    terms: set[str] = set(UNITS) | EXTRA_TAILS
    for t in word_vocab:
        for w in t.split():
            terms.add(w)
    lits = sorted(terms, key=len, reverse=True)
    parts = [re.escape(l) + r"\.?" for l in lits]
    return re.compile(r"(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


def build_scale_pattern() -> re.Pattern:
    """Alternation of magnitude scale tokens, longest first.

    Static (no mined vocabulary needed): these are the million/thousand
    abbreviations and inflected words that signal a mixed-scale composite.
    """
    lits = sorted(_SCALE_TOKENS, key=len, reverse=True)
    parts = [re.escape(l) + r"\.?" for l in lits]
    return re.compile(r"(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


_SCALE_PATTERN = build_scale_pattern()


def _boundary_candidates_pos(text: str, tail_pattern: re.Pattern) -> list[tuple[str, int, int]]:
    """Verbatim digit-run + right-boundary unit/word spans as triples.

    For each digit run, consume up to MAX_UNIT_TOKENS following tail tokens
    (units or mined word-numbers), allowing glued / space / nbsp separators,
    and emit the verbatim substring text[run_start:token_end] after each
    token. Capturing the original substring (rather than rejoining with a
    space) preserves glued forms like '200т' and nbsp like '200\\xa0000\\xa0₽'.
    """
    out: list[tuple[str, int, int]] = []
    seen: set[str] = set()

    def add(span: str, start: int, end: int) -> None:
        if span and span not in seen:
            seen.add(span)
            out.append((span, start, end))

    for m in RUN.finditer(text):
        run_start = m.start()
        pos = m.end()
        consumed = 0
        while pos < len(text) and consumed < MAX_UNIT_TOKENS:
            sep = _TAIL_SEP.match(text, pos)
            tok = tail_pattern.match(text, sep.end())
            if not tok:
                break
            consumed += 1
            add(text[run_start:tok.end()], run_start, tok.end())
            # annotators often drop a trailing dot ('1000 руб.' -> '1000 руб')
            if text[tok.end() - 1] == ".":
                add(text[run_start:tok.end() - 1], run_start, tok.end() - 1)
            pos = tok.end()
    return out


def boundary_candidates(text: str, tail_pattern: re.Pattern) -> list[str]:
    """String-only API: verbatim spans from _boundary_candidates_pos."""
    return [c for c, _, _ in _boundary_candidates_pos(text, tail_pattern)]


def _composite_candidates_pos(text: str, tail_pattern: re.Pattern) -> list[tuple[str, int, int]]:
    """Mixed-scale composites as (span, start, end) triples: '<number>
    <scale> <number>...' and '<scale-word> <number>'.

    Realty sale/rent prices are often written across a scale: '2м 400' (2.4M),
    '1 млн 200', '4млн 900 т', 'миллион 100'. A digit run chains with following
    digit runs ONLY while at least one magnitude scale token has been consumed,
    so adjacent unrelated numbers ('100 руб 200') are never merged. Trailing
    unit tokens are consumed via tail_pattern. Verbatim substring emitted.
    """
    out: list[tuple[str, int, int]] = []
    seen: set[str] = set()

    def add(start: int, end: int) -> None:
        c = text[start:end]
        if c and c not in seen:
            seen.add(c)
            out.append((c, start, end))

    # Forward: start at a digit run, chain scale tokens / digit runs / units.
    for m in RUN.finditer(text):
        run_start = m.start()
        pos = m.end()
        has_scale = False
        parts = 1
        while pos < len(text) and parts < MAX_COMPOSITE_PARTS:
            sep = _TAIL_SEP.match(text, pos)
            sm = _SCALE_PATTERN.match(text, sep.end())
            if sm:
                has_scale = True
                pos = sm.end()
                parts += 1
                add(run_start, pos)
                continue
            if has_scale:
                dm = RUN.match(text, sep.end())
                if dm and dm.end() > sep.end():
                    pos = dm.end()
                    parts += 1
                    add(run_start, pos)
                    continue
                tm = tail_pattern.match(text, sep.end())
                if tm:
                    pos = tm.end()
                    parts += 1
                    add(run_start, pos)
                    continue
            break
    # Reverse: scale word/abbrev immediately followed by a digit run.
    for sm in _SCALE_PATTERN.finditer(text):
        sep = _TAIL_SEP.match(text, sm.end())
        dm = RUN.match(text, sep.end())
        if dm and dm.end() > sep.end():
            add(sm.start(), dm.end())
    return out


def composite_candidates(text: str, tail_pattern: re.Pattern) -> list[str]:
    """String-only API: verbatim spans from _composite_candidates_pos."""
    return [c for c, _, _ in _composite_candidates_pos(text, tail_pattern)]


def _digit_candidates_pos(text: str) -> list[tuple[str, int, int]]:
    """Digit-run candidates as (span, start, end) triples.

    Same grammar and output order as digit_candidates; offsets point at the
    verbatim substring text[start:end]. For adjacent-pair joins the span text
    is the single-space join (as in the string API) while the offsets cover
    the verbatim run region.
    """
    out: list[tuple[str, int, int]] = []
    for m in RUN.finditer(text):
        run = m.group(0)
        stripped = run.strip()
        if not stripped:
            continue
        start = m.start() + (len(run) - len(run.lstrip()))
        end = start + len(stripped)
        out.append((stripped, start, end))
        # token positions inside the run: scan left to right
        toks: list[tuple[str, int]] = []
        off = start
        for part in stripped.split():
            s = text.find(part, off)
            toks.append((part, s))
            off = s + len(part)
        if len(toks) > 1:
            subs: list[tuple[str, int, int]] = []

            def push(c: str, s: int, e: int) -> None:
                if len(subs) < MAX_SUBSEQUENCES and c not in {x[0] for x in subs}:
                    subs.append((c, s, e))

            for t, ts in toks:  # single tokens, comma-stripped variant first
                st = t.rstrip(",")  # list comma: '450, 500' -> '450'
                if st:
                    push(st, ts, ts + len(st))
                push(t, ts, ts + len(t))
            for i in range(len(toks) - 1):  # then adjacent pairs
                (t1, s1), (t2, s2) = toks[i], toks[i + 1]
                push(t1 + " " + t2, s1, s2 + len(t2))
            for s in subs:
                if s[0] != stripped:
                    out.append(s)
    seen: set[str] = set()
    res: list[tuple[str, int, int]] = []
    for c in out:
        if c[0] not in seen:
            seen.add(c[0])
            res.append(c)
    return res


def digit_candidates(text: str) -> list[str]:
    """Digit-run candidates: whole runs plus capped subsequence splits.

    "400000 или 500000" yields both numbers (the word breaks the
    run); "2 700" yields the whole run and its parts; "12,5" and
    "1.430.000" stay single spans with separators preserved.
    """
    return [c for c, _, _ in _digit_candidates_pos(text)]


def load_split(split: str) -> pd.DataFrame:
    """Load one split with chat_id as str and payload parsed into msgs."""
    df = pd.read_csv(f"{DATA_DIR}/{split}.csv", dtype={"chat_id": str})
    df["msgs"] = df["payload"].map(json.loads)
    return df


def dialog_candidates(
    msgs: list[dict], word_pattern: re.Pattern, tail_pattern: re.Pattern
) -> list[str]:
    """All candidates for a dialog, from BUYER messages only (side is False).

    Union of the grammar families, deduplicated, order preserved.
    Seller-side messages are excluded by design (design.md decision 3).
    """
    return [c[0] for c in dialog_candidates_pos(msgs, word_pattern, tail_pattern)]


def dialog_candidates_pos(
    msgs: list[dict], word_pattern: re.Pattern, tail_pattern: re.Pattern
) -> list[tuple[str, int, int, int]]:
    """Position-aware candidates: (span, msg_index, span_start, span_end)
    over buyer messages, deduplicated by span text, order preserved.

    Additive export for the classifier stage (classifier-classic-stack
    design decision 1): the message index locates context windows and
    dialog position; the offsets locate the span inside the message.
    """
    seen: set[str] = set()
    out: list[tuple[str, int, int, int]] = []
    for mi, m in enumerate(msgs):
        if m.get("side") is not False:  # buyer only; skip seller/other
            continue
        text = m.get("text", "") or ""
        found: list[tuple[str, int, int]] = []
        for fam in (_digit_candidates_pos(text),
                    _word_candidates_pos(text, word_pattern),
                    _boundary_candidates_pos(text, tail_pattern),
                    _composite_candidates_pos(text, tail_pattern)):
            found.extend(fam)
        for span, s, e in found:
            if span not in seen:
                seen.add(span)
                out.append((span, mi, s, e))
    return out


def position_records(
    df: pd.DataFrame,
    word_pattern: re.Pattern,
    tail_pattern: re.Pattern,
    split: str,
) -> list[dict]:
    """Flat candidate records (chat_id, vertical, split, msg_index, span,
    span_start, span_end) for one split, buyer messages only.
    """
    recs: list[dict] = []
    for row in df.itertuples():
        for span, mi, s, e in dialog_candidates_pos(row.msgs, word_pattern, tail_pattern):
            recs.append({
                "chat_id": row.chat_id,
                "vertical": row.vertical,
                "split": split,
                "msg_index": mi,
                "span": span,
                "span_start": s,
                "span_end": e,
            })
    return recs


EXCERPT_LEN = 300
MISS_COLUMNS = ["chat_id", "vertical", "split", "target", "n_candidates", "excerpt"]


def recall_rows(
    df: pd.DataFrame,
    word_pattern: re.Pattern,
    tail_pattern: re.Pattern,
    split: str,
) -> list[dict]:
    """Per-dialog recall records for priced dialogs (target != NONE)."""
    rows: list[dict] = []
    priced = df[df.target != "NONE"]
    for row in priced.itertuples():
        cands = dialog_candidates(row.msgs, word_pattern, tail_pattern)
        target = str(row.target).strip()
        hit = any(c.strip() == target for c in cands)
        buyer_text = " ".join(
            (m.get("text", "") or "") for m in row.msgs if m.get("side") is False
        )
        rows.append({
            "chat_id": row.chat_id,
            "vertical": row.vertical,
            "split": split,
            "target": target,
            "n_candidates": len(cands),
            "recalled": hit,
            "excerpt": buyer_text[:EXCERPT_LEN],
        })
    return rows


def write_misses_csv(rows: list[dict], path: str) -> int:
    """Write non-recalled dialogs to misses.csv; return the row count."""
    miss = [r for r in rows if not r["recalled"]]
    pd.DataFrame(miss, columns=MISS_COLUMNS).to_csv(path, index=False, encoding="utf-8")
    return len(miss)


def print_recall_table(rows: list[dict], split_name: str) -> None:
    """Print recall overall and per vertical for one split."""
    def rate(sub: list[dict]) -> str:
        if not sub:
            return "n/a"
        hit = sum(r["recalled"] for r in sub)
        return f"{hit}/{len(sub)} = {hit / len(sub):.4f}"

    print(f"\n[{split_name}] recall over priced dialogs")
    print(f"  overall : {rate(rows)}")
    for v in ("Goods", "Transport", "Realty", "Services"):
        sub = [r for r in rows if r["vertical"] == v]
        print(f"  {v:<9}: {rate(sub)}")


def print_verdict(train_rows: list[dict]) -> None:
    """Print the pre-declared proceed/inspect/bottleneck verdict (design.md)."""
    if not train_rows:
        return
    recall = sum(r["recalled"] for r in train_rows) / len(train_rows)
    counts = sorted(r["n_candidates"] for r in train_rows)
    median_cand = counts[len(counts) // 2] if counts else 0
    if recall >= 0.98:
        verdict = "PROCEED to the classifier stage"
    elif recall >= 0.97:
        verdict = "INSPECT misses.csv, then decide (miss-list band 0.97-0.98)"
    else:
        verdict = "GENERATOR IS THE BOTTLENECK - fix grammar before the classifier"
    print(f"\nVERDICT: train candidate recall = {recall:.4f} -> {verdict}")
    print("  thresholds: >=0.98 proceed | 0.97-0.98 inspect misses | <0.97 generator bottleneck")
    print("  public reference candidate recall ~0.992")
    print(f"  median candidates/priced dialog = {median_cand} (design flags >~15)")


def selfcheck() -> None:
    for split in SPLITS:
        df = load_split(split)
        print(f"{split}: rows={len(df)} cols={list(df.columns)}")
        row = df.iloc[0]
        msgs = row["msgs"]
        assert isinstance(msgs, list) and all(
            set(m) >= {"side", "text"} for m in msgs
        ), f"payload parse failed for {row['chat_id']}"
        print(f"  spot-check chat_id={row['chat_id']!r} ({type(row['chat_id']).__name__}), "
              f"{len(msgs)} messages, first keys={sorted(msgs[0])}")

    # spot checks for the digit-run grammar (task 2.1 ACs)
    checks = {
        "400000 \u0438\u043b\u0438 500000": ["400000", "500000"],
        "2 700": ["2 700", "2", "700"],
        "12,5": ["12,5"],
        "1.430.000": ["1.430.000"],
    }
    for text, expected in checks.items():
        got = digit_candidates(text)
        ok = all(e in got for e in expected)
        print(f"  digit_candidates({text!r}) -> {got}  {'OK' if ok else 'FAIL'}")
        assert ok, f"grammar spot check failed for {text!r}"

    # word-number vocabulary coverage check (task 2.2 AC)
    train = load_split("train")
    vocab = mine_word_vocab(train)
    pattern = build_word_pattern(vocab)
    priced = train.loc[train.target != "NONE", "target"]
    word_targets = [t for t in priced if not DIGIT.search(t)]
    covered = sum(1 for t in word_targets if t in set(vocab))
    print(f"  word vocab: {len(vocab)} terms; covers {covered}/{len(word_targets)} "
          f"word-only train targets")
    assert covered == len(word_targets), "vocab does not cover all word-only targets"
    spot = word_candidates("Отдам за полтинник, или maybe миллион", pattern)
    print(f"  word_candidates spot check -> {spot}")
    assert "полтинник" in spot and "миллион" in spot

    # right-boundary unit spot checks (tasks 2.3 + 2.4 ACs)
    tail = build_tail_pattern(vocab)
    b1 = boundary_candidates("Отдам за 1000 руб. сегодня", tail)
    print(f"  boundary_candidates('...1000 руб. ...') -> {b1}")
    assert "1000 руб." in b1
    # glued unit: verbatim, no inserted space (task 2.4)
    bg = boundary_candidates("отдам за 200т отдам", tail)
    print(f"  boundary_candidates glued -> {bg}")
    assert "200т" in bg, "glued unit must be captured verbatim"
    # nbsp target captured verbatim (task 2.4)
    bn = boundary_candidates("цена 200\xa0000\xa0₽ итого", tail)
    print(f"  boundary_candidates nbsp -> {bn}")
    assert "200\xa0000\xa0₽" in bn, "nbsp span must be captured verbatim"
    # cap: 4 trailing unit tokens must stop after 3
    b3 = boundary_candidates("500 к тыс руб р extra", tail)
    print(f"  boundary_candidates cap -> {b3}")
    assert "500 к тыс руб" in b3, "3-token prefix should be emitted"
    assert "500 к тыс руб р" not in b3, "cap must stop before the 4th token"
    # boundary guard: '5 раз' must NOT yield a spurious '5 р'
    bb = boundary_candidates("5 раз", tail)
    print(f"  boundary guard '5 раз' -> {bb}")
    assert not any(c.strip() == "5 р" for c in bb), "no spurious glued unit"

    # mixed-scale composite spot checks
    c1 = composite_candidates("отдам за 2м 400", tail)
    print(f"  composite '2м 400' -> {c1}")
    assert "2м 400" in c1, "glued-scale composite must be captured"
    c2 = composite_candidates("можно 1 млн 200 тыс", tail)
    print(f"  composite '1 млн 200 тыс' -> {c2}")
    assert "1 млн 200" in c2, "spaced-scale composite must be captured"
    c3 = composite_candidates("за миллион 100 договоримся", tail)
    print(f"  composite word-before-digit -> {c3}")
    assert "миллион 100" in c3, "scale-word + number must be captured"
    # guard: adjacent numbers with only a currency unit must NOT merge
    c4 = composite_candidates("100 руб 200", tail)
    print(f"  composite guard '100 руб 200' -> {c4}")
    assert "100 руб 200" not in c4, "currency unit must not join two numbers"


def main() -> None:
    selfcheck()
    train = load_split("train")
    val = load_split("val")
    vocab = mine_word_vocab(train)
    pattern = build_word_pattern(vocab)
    tail = build_tail_pattern(vocab)

    train_rows = recall_rows(train, pattern, tail, "train")
    val_rows = recall_rows(val, pattern, tail, "val")
    print_recall_table(train_rows, "train")
    print_recall_table(val_rows, "val")

    n_miss = write_misses_csv(train_rows + val_rows, "misses.csv")
    print(f"\nwrote misses.csv with {n_miss} non-recalled dialogs "
          f"(train {sum(1 for r in train_rows if not r['recalled'])}, "
          f"val {sum(1 for r in val_rows if not r['recalled'])})")

    # hand-recheck sample: 20 random priced train dialogs (task 3.1 AC)
    sample = train_rows[:: max(1, len(train_rows) // 20)][:20]
    print("\n[train] hand-recheck sample (20 priced dialogs):")
    for r in sample:
        print(f"  {r['chat_id']}  {r['vertical']:<9} target={r['target']!r} "
              f"n_cand={r['n_candidates']} recalled={r['recalled']}")

    print_verdict(train_rows)


if __name__ == "__main__":
    main()