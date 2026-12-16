"""Transformer span scorer for the Avito buyer-price task.

Scores every verbatim candidate produced by `candidate_recall.py` with a
fine-tuned Russian encoder over the whole dialog, and exports one score per
candidate keyed by candidate location, so `classifier.py` can join it as one
extra feature column (classifier-bert-span-scorer, design decisions 1-5).

This module currently covers workstream 1 of the change: the data side.
Dialog assembly, head-plus-tail truncation with offset remapping, and the
dialog-level fold map. The encoder, the training loop and the score-table
writer are workstream 2 and load `transformers` lazily, so everything here
runs without torch.

Constraints honored (design.md): the candidate grammar is untouched, spans stay
verbatim, fold assignment is dialog-grouped so no dialog is scored by a model
that trained on it, and `data/` is read-only.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

import candidate_recall as cr

MAX_TOKENS = 384          # design decision 2: covers past p97 of dialog length
HEAD_TOKENS = 256         # first chunk kept from the head of the dialog
TAIL_TOKENS = 128         # last chunk kept; the dialog ending carries the
                          # hesitation signal the deal-closure features use
_WS = re.compile(r"\s+")  # span text is a whitespace-normalized join of the region
MSG_SEP = "\n"            # joins messages inside one assembled dialog
ROLE_BUYER = "Покупатель: "  # speaker-role prefix for side false messages
ROLE_SELLER = "Продавец: "   # speaker-role prefix for side true messages
TRUNC_MARK = "[SEP]"      # separator written between the kept head and tail
FOLDS = 5                 # dialog-grouped folds, matching the classifier's GBM


# ------------------------------------------------------------- data loading

def load_patterns(split_for_vocab: str = "train"):
    """Train split plus the word/tail patterns mined from it.

    The vocabulary is mined from train targets only, so it is always mined from
    `split_for_vocab` (train by default) even when candidates for another split
    are being generated.
    """
    df = cr.load_split(split_for_vocab)
    vocab = cr.mine_word_vocab(df)
    return df, cr.build_word_pattern(vocab), cr.build_tail_pattern(vocab)


def candidate_counts(df, word_pattern, tail_pattern) -> tuple[int, int]:
    """(dialogs, candidates) for one split, counted through the position-aware
    export so the numbers match what the classifier will see."""
    dialogs = len(df)
    total = sum(len(cr.dialog_candidates_pos(row.msgs, word_pattern, tail_pattern))
                for row in df.itertuples())
    return dialogs, total


# --------------------------------------------------------- dialog assembly

def assemble_dialog(msgs: list[dict],
                    role_markers: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """One dialog as a single text plus each message's char range inside it.

    When `role_markers` is true, every message is prefixed with its
    speaker-role marker: `Покупатель: ` for messages with `side` false and
    `Продавец: ` for messages with `side` true. Returns (text, msg_spans),
    where msg_spans[i] is the (start, end) of message i's own text after its
    prefix in `text`. Messages are joined with MSG_SEP and no message text is
    altered, so a span located inside a message keeps its offsets once
    shifted by that message's text start.
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in msgs:
        text = m.get("text", "") or ""
        prefix = ((ROLE_SELLER if m.get("side") else ROLE_BUYER)
                  if role_markers else "")
        parts.append(prefix + text)
        start = cursor + len(prefix)
        spans.append((start, start + len(text)))
        cursor += len(prefix) + len(text) + len(MSG_SEP)
    return MSG_SEP.join(parts), spans


def dialog_records(msgs: list[dict], word_pattern, tail_pattern,
                   role_markers: bool = False) -> list[dict]:
    """Per-candidate records for one dialog, with offsets global to the
    assembled dialog text.

    Each record carries the verbatim span, the buyer message index, that
    message's text char range after its optional role prefix, the span's
    start/end inside the assembled text, and `local_start`/`local_end`, the
    offsets inside the buyer message. The local pair is the join key the
    classifier uses: it comes straight from `dialog_candidates_pos` and
    truncation never changes it, while the global pair shifts when a dialog is
    reduced for the encoder.
    """
    text, msg_spans = assemble_dialog(msgs, role_markers=role_markers)
    out: list[dict] = []
    for span, mi, s, e in cr.dialog_candidates_pos(msgs, word_pattern, tail_pattern):
        msg_start, _ = msg_spans[mi]
        out.append({"span": span, "msg_index": mi,
                    "msg_start": msg_start, "msg_end": msg_start + len(msgs[mi].get("text", "") or ""),
                    "start": msg_start + s, "end": msg_start + e,
                    "local_start": s, "local_end": e})
    return out


# -------------------------------------------------------------- truncation

def char_offsets(text: str) -> list[tuple[int, int]]:
    """Word-boundary char offsets, used as the tokenizer stand-in for the
    local selfcheck. Real subword offsets come from `tokenizer_offsets`."""
    out: list[tuple[int, int]] = []
    start = None
    for i, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                out.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        out.append((start, len(text)))
    return out


def tokenizer_offsets(tokenizer, text: str) -> list[tuple[int, int]]:
    """True character offsets per token from a Hugging Face fast tokenizer.

    `transformers` is imported lazily here and nowhere else at module level, so
    this module imports cleanly on a machine without torch.
    """
    from transformers import AutoTokenizer  # noqa: F401  (only for type clarity)

    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(s, e) for s, e in enc["offset_mapping"] if e > s]


class Truncation:
    """Result of head-plus-tail truncation for one dialog."""

    def __init__(self, text: str, kept: list[tuple[int, int]], dropped: bool,
                 n_tokens: int, shift: int):
        self.text = text                # text as the encoder will see it
        self.kept = kept                # char ranges kept, in ORIGINAL coords
        self.dropped = dropped          # True when the middle was cut out
        self.n_tokens = n_tokens        # tokens before truncation
        self.shift = shift              # offset delta for chars in the tail chunk


def truncate_head_tail(text: str, offsets: list[tuple[int, int]],
                       max_tokens: int = MAX_TOKENS,
                       head: int = HEAD_TOKENS,
                       tail: int = TAIL_TOKENS) -> Truncation:
    """Keep the first `head` tokens and the last `tail` tokens of a dialog.

    Short dialogs are returned untouched, with the original offsets valid. For
    a long dialog the kept head and tail are joined by TRUNC_MARK, and the
    returned `shift` converts an original char offset in the tail chunk into
    the truncated text. Chars between the two chunks are dropped, so a span
    crossing that gap cannot be scored (see `remap_record`).
    """
    n = len(offsets)
    if n <= max_tokens:
        return Truncation(text, [(0, len(text))], False, n, 0)
    if head + tail > max_tokens:
        raise ValueError("head + tail must not exceed max_tokens")

    cut_head = offsets[head - 1][1]              # end of last kept head token
    cut_tail = offsets[n - tail][0]              # start of first kept tail token
    if cut_head > cut_tail:
        raise ValueError("token offsets are not monotonically ordered")

    truncated = text[:cut_head] + TRUNC_MARK + text[cut_tail:]
    tail_start_new = cut_head + len(TRUNC_MARK)
    shift = tail_start_new - cut_tail
    kept = [(0, cut_head), (cut_tail, len(text))]
    return Truncation(truncated, kept, True, n, shift)


def remap_record(rec: dict, trunc: Truncation) -> dict | None:
    """Move one candidate record into the truncated text, or None when the
    span is no longer intact.

    A span is scoreable only when it lies wholly inside one kept chunk. A span
    crossing the dropped middle, or reaching past the last kept token, returns
    None so the caller can report it as unscoreable rather than silently
    scoring the wrong characters.
    """
    s, e = rec["start"], rec["end"]
    for kept_s, kept_e in trunc.kept:
        if kept_s <= s and e <= kept_e:
            delta = trunc.shift if kept_s > 0 else 0
            out = dict(rec)
            out["start"] = s + delta
            out["end"] = e + delta
            return out
    return None


# ----------------------------------------------------------------- encoders

# design decision 1: the two measured encoders, each with its own ceiling from
# design decision 2. RuModernBERT runs at the patched-tokenizer revision its
# authors recommend for tokenization-granularity-sensitive tasks.
ENCODERS = {
    "tiny2": {"model": "cointegrated/rubert-tiny2", "revision": None, "max_len": 2048},
    "modernbert": {"model": "deepvk/RuModernBERT-base",
                   "revision": "patched-tokenizer", "max_len": 8192},
}

NONE = "NONE"


def encode_dialogs(df, word_pattern, tail_pattern, encoder_name: str,
                   stats: dict | None = None,
                   max_width: int | None = None,
                   role_markers: bool = False) -> list[dict]:
    """Tokenize every dialog of a split once, with its candidates and labels.

    Returns one dict per dialog holding the token ids, the token character
    offsets, and a list of (candidate record, overlapping token indices, label)
    triples. Overlapping means the token's character range intersects the
    candidate's range: 47.71% of train candidates have no token fully contained
    in theirs under RuModernBERT and 9.96% under tiny2, so containment would
    drop them (design decision 3).
    """
    from transformers import AutoTokenizer

    cfg = ENCODERS[encoder_name]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    examples: list[dict] = []
    if stats is not None:
        stats.update(truncated=0, hard_trim=0, cls_fallback=0)
    for row in df.itertuples():
        text, _ = assemble_dialog(row.msgs, role_markers=role_markers)
        raw_target = getattr(row, "target", NONE)
        if raw_target is None or (isinstance(raw_target, float) and raw_target != raw_target):
            target = NONE
        else:
            target = str(raw_target).strip()
        records = dialog_records(row.msgs, word_pattern, tail_pattern,
                                 role_markers=role_markers)

        ids, offsets = _token_pairs(tokenizer, text)
        row_cap = min(cfg["max_len"], max_width) if max_width else cfg["max_len"]
        if len(ids) > row_cap:
            trunc = truncate_head_tail(text, offsets, max_tokens=row_cap,
                                       head=row_cap - TAIL_TOKENS - 16,
                                       tail=TAIL_TOKENS)
            text = trunc.text
            ids, offsets = _token_pairs(tokenizer, text)
            if stats is not None:
                stats["truncated"] += 1
            # a span that fell into the dropped middle must still emit a row so
            # the classifier's join count matches its candidate count; it scores
            # from [CLS] pooling (design decision 3) rather than failing the run.
            # The fallback row keeps the original record's location (chat id,
            # message index, message-local offsets) because that is the join key;
            # only its token index is empty, so pooling falls back to [CLS]
            mapped = [remap_record(rec, trunc) for rec in records]
            records = [(rec if m is None else m, m is not None)
                       for rec, m in zip(records, mapped)]
        if len(ids) > cfg["max_len"]:
            # the separator re-tokenizes into more than one token, so the head
            # and tail chunks can still overrun; trim to the ceiling and let the
            # candidates that lost their tokens fall back to [CLS] pooling
            ids, offsets = ids[:cfg["max_len"]], offsets[:cfg["max_len"]]
            if stats is not None:
                stats["hard_trim"] = stats.get("hard_trim", 0) + 1
            _last = offsets[-1][1] if offsets else 0
            normalized = []
            for item in records:
                rec, intact = item if isinstance(item, tuple) else (item, True)
                normalized.append((rec, intact and rec["end"] <= _last))
            records = normalized

        spans = []
        for item in records:
            rec, intact = item if isinstance(item, tuple) else (item, True)
            if rec is None:
                # a span whose characters fell in the dropped middle must still
                # emit a row with the candidate's join location kept (chat id,
                # message index, message-local offsets); only its token index is
                # empty, so pooling falls back to [CLS] (design decision 3)
                spans.append(({"span": "", "msg_index": 0, "start": 0, "end": 0,
                              "msg_start": 0, "local_start": 0, "local_end": 0}, [], 0))
                continue
            idx = [i for i, (ts, te) in enumerate(offsets)
                   if te > rec["start"] and ts < rec["end"]]
            if not idx or not intact:
                # token-overlap pooling has nothing to pool; [CLS] carries it
                if stats is not None:
                    stats["cls_fallback"] += 1
            label = int(rec["span"].strip() == target) if target != NONE else 0
            spans.append((rec, idx if intact else [], label))
        assert len(ids) <= cfg["max_len"], "dialog must fit the encoder ceiling"

        examples.append({"chat_id": str(row.chat_id), "ids": ids,
                         "offsets": offsets, "spans": spans})
    return examples


def _token_pairs(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids and their character offsets, filtered together.

    Both lists drop the same tokens, so their lengths always agree. Filtering
    only the offsets let one empty-offset token slip past the ceiling check and
    hand the model a 2049-wide sequence against 2048 position embeddings.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    pairs = [(i, (s, e)) for i, (s, e)
             in zip(enc["input_ids"], enc["offset_mapping"]) if e > s]
    return [i for i, _ in pairs], [(s, e) for _, (s, e) in pairs]


class SpanScorer:
    """Encoder plus the span readout head of design decision 3.

    A plain wrapper rather than an `nn.Module` subclass so the module stays
    importable without torch at the top level; it forwards the handful of
    `nn.Module` methods the training loop uses.

    Wraps the backbone and pools, per candidate, the mean of the final-layer
    states of the tokens overlapping that candidate's character range, falling
    back to the [CLS] vector when no token overlaps. The head is a small MLP
    over the concatenation of that pooled vector and [CLS], ending in one logit.
    """

    def __init__(self, encoder_name: str, head_hidden: int = 256, dropout: float = 0.1):
        import torch.nn as nn
        from transformers import AutoModel

        cfg = ENCODERS[encoder_name]
        self.encoder_name = encoder_name
        self.backbone = AutoModel.from_pretrained(
            cfg["model"], revision=cfg["revision"], attn_implementation="eager")
        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, head_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, 1))
        self._nn = nn

    def to(self, device):
        self.backbone.to(device)
        self.head.to(device)
        return self

    def train(self):
        self.backbone.train()
        self.head.train()
        return self

    def eval(self):
        self.backbone.eval()
        self.head.eval()
        return self

    def state_dict(self) -> dict:
        sd = {f"backbone.{k}": v for k, v in self.backbone.state_dict().items()}
        sd.update({f"head.{k}": v for k, v in self.head.state_dict().items()})
        return sd

    def load_state_dict(self, state: dict) -> None:
        self.backbone.load_state_dict({k[len("backbone."):]: v for k, v in state.items()
                                       if k.startswith("backbone.")})
        self.head.load_state_dict({k[len("head."):]: v for k, v in state.items()
                                   if k.startswith("head.")})

    def parameters(self):
        return list(self.backbone.parameters()) + list(self.head.parameters())

    def score(self, batch: list[dict], device) -> list[float]:
        """One logit per candidate of every dialog in the batch, in order."""
        import torch

        ids, mask, offsets = _collate(batch, device)
        with torch.no_grad():
            hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
            out = []
            for b, example in enumerate(batch):
                cls = hidden[b, 0]
                for _, idx, _ in example["spans"]:
                    pooled = hidden[b, idx].mean(0) if idx else cls
                    out.append(self.head(torch.cat([pooled, cls])).view(-1))
            return torch.sigmoid(torch.cat(out)).tolist() if out else []

    def logits(self, batch: list[dict], labels: list[int], device):
        """Training-step logits for one batch, flattened across its candidates."""
        import torch

        ids, mask, offsets = _collate(batch, device)
        hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        inputs = []
        for b, example in enumerate(batch):
            cls = hidden[b, 0]
            for _, idx, _ in example["spans"]:
                pooled = hidden[b, idx].mean(0) if idx else cls
                inputs.append(torch.cat([pooled, cls]))
        if not inputs:
            empty = torch.zeros(0, device=device)
            return empty, torch.zeros(0, device=device)
        logits = self.head(torch.stack(inputs)).view(-1)
        target = torch.tensor(labels, dtype=torch.float32, device=device)
        return logits, target


def _collate(batch: list[dict], device, max_tokens: int | None = None):
    import torch

    width = max(len(b["ids"]) for b in batch)
    if max_tokens and width > max_tokens:
        # a single dialog wider than the budget must not pad its whole batch to
        # that width; each row's tensor is sliced to the cap at copy time, so
        # the shared example dicts are never mutated for the next epoch
        width = max_tokens
    ids = torch.zeros(len(batch), width, dtype=torch.long)
    mask = torch.zeros(len(batch), width, dtype=torch.long)
    offsets = torch.zeros(len(batch), width, 2, dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(len(b["ids"]), width)
        ids[i, :n] = torch.tensor(b["ids"][:n], dtype=torch.long)
        mask[i, :n] = 1
        if b["offsets"]:
            offsets[i, :n] = torch.tensor(b["offsets"][:n], dtype=torch.long)
    return ids.to(device), mask.to(device), offsets.to(device)


def _batches(examples: list[dict], size: int, shuffle: bool, seed: int,
             max_tokens: int = 8192):
    """Yield dialog batches, length-sorted and capped by a token budget.

    Length sorting keeps a long dialog away from a batch of other long dialogs:
    one 2048-token dialog beside seven others asked for 1.1 GiB of attention
    memory on a GPU shared with the local inference server, and the same mix
    wastes the same padding on CPU.
    """
    import random

    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["ids"]))
    if shuffle:
        batches, cur, total = [], [], 0
        for i in order:
            n = len(examples[i]["ids"])
            if cur and (len(cur) >= size or (max_tokens and total + n > max_tokens)):
                batches.append(cur)
                cur, total = [], 0
            cur.append(i)
            total += n
        if cur:
            batches.append(cur)
        random.Random(seed).shuffle(batches)
        for b in batches:
            yield [examples[j] for j in b]
        return
    for i in range(0, len(order), size):
        yield [examples[j] for j in order[i:i + size]]


def train_on_dialogs(model, train_examples: list[dict], stop_examples: list[dict],
                     device, epochs: int = 3, lr: float = 3e-5, batch_size: int = 8,
                     max_width: int | None = None,
                     seed: int = 20261213, log=print) -> int:
    """Fine-tune one encoder, early-stopping on a dialog-disjoint slice.

    Returns the number of epochs run. The early-stopping slice never overlaps
    the evaluation fold and is never the out-of-fold table, so neither the fold
    being scored nor the ship-decision signal is tuned against (design
    decision 6).
    """
    import torch

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    stop_chat_ids = {ex["chat_id"] for ex in stop_examples}
    overlap = stop_chat_ids & {ex["chat_id"] for ex in train_examples}
    assert not overlap, "early-stopping slice must be dialog-disjoint from training"
    log(f"[train] {len(train_examples)} training dialogs, "
        f"{len(stop_examples)} early-stopping dialogs, disjoint: {not overlap}")

    best = {"loss": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for batch in _batches(train_examples, batch_size, True, seed + epoch,
                          max_tokens=max_width if device == "cuda" else None):
            labels = [lab for _, _, lab in
                      (s for ex in batch for s in ex["spans"])]
            if not labels:
                continue
            logits, target = model.logits(batch, labels, device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(labels)
            seen += len(labels)
        train_loss = total / max(seen, 1)

        stop_loss = evaluate_loss(model, stop_examples, device)
        log(f"[train] epoch {epoch}/{epochs} train BCE {train_loss:.4f} "
            f"stop BCE {stop_loss:.4f}")
        if stop_loss < best["loss"]:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best = {"loss": stop_loss, "epoch": epoch, "state": state}
    if best["state"]:
        model.load_state_dict(best["state"])
    return best["epoch"]


def evaluate_loss(model, examples: list[dict], device,
                    max_width: int | None = None) -> float:
    """Mean BCE over one set of dialogs, in evaluation mode."""
    import torch

    model.eval()
    total, seen = 0.0, 0
    for batch in _batches(examples, 8, False, 0,
                        max_tokens=max_width if device == "cuda" else None):
        labels = [lab for _, _, lab in (s for ex in batch for s in ex["spans"])]
        if not labels:
            continue
        with torch.no_grad():
            logits, target = model.logits(batch, labels, device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        total += loss.item() * len(labels)
        seen += len(labels)
    return total / max(seen, 1)


# -------------------------------------------------------------- fold map

def dialog_fold_map(chat_ids, n_splits: int = FOLDS) -> dict:
    """chat_id -> fold index, over the unique ids in the order they appear.

    Grouped by chat_id so no dialog can straddle a fold boundary, and the same
    function over the same id order reproduces the same map inside the
    classifier process (design decision 5).
    """
    uniq = list(dict.fromkeys(chat_ids))
    idx = np.arange(len(uniq))
    splitter = GroupKFold(n_splits=min(n_splits, len(uniq)))
    out: dict = {}
    for fold, (_, test) in enumerate(splitter.split(idx, groups=np.array(uniq))):
        for i in test:
            out[uniq[i]] = fold
    return out


# ------------------------------------------------------------ score tables

TABLE_COLUMNS = ["chat_id", "msg_index", "span_start", "span_end", "span",
                 "score", "fold", "encoder", "n_span_tokens"]


def score_examples(model, examples: list[dict], device, fold: int,
                   encoder_name: str, max_width: int | None = None) -> list[dict]:
    """Score every candidate of every dialog, keyed by candidate location.

    A span whose tokens fell in the dropped middle of a truncated dialog is
    emitted with an empty token index and scores from [CLS] pooling (design
    decision 3), so the row count always equals the candidate count the
    classifier generates.
    """
    # scoring must never apply dropout: the same weights have to give the same
    # table on every run, and a freshly loaded model starts in training mode
    model.eval()
    rows: list[dict] = []
    for batch in _batches(examples, 8, False, 0,
                        max_tokens=max_width if device == "cuda" else None):
        result = model.score(batch, device)
        scores = result[0] if isinstance(result, tuple) else result
        if not isinstance(scores, list):
            scores = scores.tolist() if hasattr(scores, "tolist") else list(scores)
        i = 0
        for example in batch:
            for rec, idx, _ in example["spans"]:
                # offsets are inside the buyer message, not inside the assembled
                # dialog, because that is the frame the classifier's candidates
                # use and the one the join key is defined over
                rows.append({"chat_id": str(example["chat_id"]),
                             "msg_index": rec["msg_index"],
                             "span_start": rec["local_start"],
                             "span_end": rec["local_end"],
                             "span": rec["span"], "score": float(scores[i]),
                             "fold": fold, "encoder": encoder_name,
                             "n_span_tokens": len(idx)})
                i += 1
    return rows


def write_table(rows: list[dict], path: str) -> None:
    """Write the plain table the sklearn-only classifier joins.

    Locations are unique because `dialog_candidates_pos` deduplicates span text
    within a dialog, so (chat_id, msg_index, span_start, span_end) identifies a
    candidate exactly once.
    """
    import csv
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        # one row per candidate location: ten train chat_ids carry two rows with
        # identical messages, which would otherwise write duplicate join keys
        seen = set()
        for row in rows:
            key = (str(row["chat_id"]), int(row["msg_index"]),
                   int(row["span_start"]), int(row["span_end"]))
            if key in seen:
                continue
            seen.add(key)
            writer.writerow({k: row[k] for k in TABLE_COLUMNS})


def run_oof(encoder: str, out_path: str, epochs: int = 3, lr: float = 3e-5,
            batch_size: int | None = None, seed: int = 20261213,
            limit: int | None = None, device: str | None = None,
            max_width: int = 2048, role_markers: bool = False,
            log=print) -> list[dict]:
    """Out-of-fold train-side scores for one encoder (design decision 5).

    Each dialog is scored by the model of the fold it does not belong to, so no
    dialog is scored by a model that trained on it.

    `max_width` caps each dialog's token width (and the batch padding width),
    on the shared GPU a 2,048-token dialog beside seven others asked for 1.1
    GiB of attention memory, and that is what killed the first run.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train, wp, tp = load_patterns()
    if limit:
        train = train.head(limit)
    stats: dict = {}
    examples = encode_dialogs(train, wp, tp, encoder, stats,
                              max_width=max_width if device == 'cuda' else None,
                              role_markers=role_markers)
    folds = dialog_fold_map(train.chat_id)
    log(f"[oof] encoder={encoder} device={device} dialogs={len(examples)} "
        f"role_markers={role_markers} truncated={stats['truncated']} "
        f"cls_fallback={stats['cls_fallback']}")

    rows: list[dict] = []
    for fold in range(FOLDS):
        eval_ex = [ex for ex in examples if folds[ex["chat_id"]] == fold]
        pool = [ex for ex in examples if folds[ex["chat_id"]] != fold]
        pool_ids = list(dict.fromkeys(ex["chat_id"] for ex in pool))
        stop_ids = set(pool_ids[:max(1, len(pool_ids) // 10)])
        stop_ex = [ex for ex in pool if ex["chat_id"] in stop_ids]
        train_ex = [ex for ex in pool if ex["chat_id"] not in stop_ids]
        assert not ({ex["chat_id"] for ex in stop_ex}
                    & {ex["chat_id"] for ex in eval_ex}), "slice must not touch the fold"
        log(f"[oof] fold {fold}: {len(train_ex)} train, {len(stop_ex)} stop, "
            f"{len(eval_ex)} scored")
        model = SpanScorer(encoder).to(device)
        train_on_dialogs(model, train_ex, stop_ex, device, epochs=epochs, lr=lr,
                         batch_size=batch_size or 8,
                         max_width=max_width if device == "cuda" else None,
                         seed=seed, log=log)
        rows.extend(score_examples(model, eval_ex, device, fold, encoder,
                                   max_width if device == "cuda" else None))
    write_table(rows, out_path)
    log(f"[oof] wrote {len(rows)} rows to {out_path}")
    return rows


# ------------------------------------------------------- model persistence

# A trained encoder is reused twice: the val table (task 4.3) and the eventual
# test.csv answer path. Retraining for either would cost the same GPU minutes
# again and, worse, would score the two splits with two different models.

def save_model(model, path: str) -> None:
    """Persist one trained encoder plus its span head to a single file."""
    import os

    import torch

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"encoder": model.encoder_name, "state": model.state_dict()}, path)


def load_model(encoder: str, path: str, device):
    """Rebuild one `SpanScorer` from a file written by `save_model`.

    The encoder name is checked against the file so a tiny2 table can never be
    scored with modernbert weights: the two share the table format but nothing
    about their tokenization, so a mismatch would be silently wrong.
    """
    import os

    import torch

    assert os.path.exists(path), f"no saved model at {path}"
    payload = torch.load(path, map_location=device, weights_only=False)
    assert payload["encoder"] == encoder, (
        f"{path} holds {payload['encoder']} weights, not {encoder}")
    model = SpanScorer(encoder).to(device)
    model.load_state_dict(payload["state"])
    # a freshly built module defaults to training mode, which would score with
    # dropout active and make the same weights produce different numbers
    model.eval()
    return model


def resolve_device(device: str | None = None) -> str:
    """Resolve auto/cpu/cuda to a usable torch device string."""
    import torch

    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unknown device {device!r}; expected auto, cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return device


def score_dialogs(df, word_pattern, tail_pattern, encoder: str,
                  model_path: str | None = None, device: str | None = None,
                  max_width: int = 2048, fold: int = -1,
                  log=print, split_label: str | None = None,
                  model=None, role_markers: bool = False) -> list[dict]:
    """Score one in-memory dialog DataFrame without writing a score table.

    The checkpoint is loaded once (or a pre-loaded model is reused), the
    selected device is resolved (CUDA when available or CPU otherwise), and
    each dialog is encoded in one pass. The returned rows keep the score-table
    column names so callers can join them by candidate location.
    """
    resolved = resolve_device(device)
    stats: dict = {}
    examples = encode_dialogs(df, word_pattern, tail_pattern, encoder, stats,
                              max_width=max_width if resolved == "cuda" else None,
                              role_markers=role_markers)
    if log:
        label = split_label if split_label is not None else "memory"
        log(f"[score] encoder={encoder} split={label} device={resolved} "
            f"dialogs={len(examples)} candidates={sum(len(e['spans']) for e in examples)} "
            f"truncated={stats['truncated']} cls_fallback={stats['cls_fallback']}")
    if model is None:
        if not model_path:
            raise ValueError("score_dialogs needs model_path or a loaded model")
        model = load_model(encoder, model_path, resolved)
    return score_examples(model, examples, resolved, fold, encoder,
                          max_width if resolved == "cuda" else None)


def score_split(encoder: str, split: str, out_path: str, model_path: str,
                device: str | None = None, max_width: int = 2048,
                fold: int = -1, role_markers: bool = False,
                log=print) -> list[dict]:
    """Score one already-labeled split with a saved encoder, no training.

    Used for the val table and for the test split. No target from the scored
    split reaches the encoder, which was fitted before this call.
    """
    _, wp, tp = load_patterns()
    df = cr.load_split(split)
    rows = score_dialogs(df, wp, tp, encoder, model_path, device=device,
                         max_width=max_width, fold=fold, log=log,
                         split_label=split, role_markers=role_markers)
    write_table(rows, out_path)
    log(f"[score] wrote {len(rows)} rows to {out_path}")
    return rows


PARITY_SAMPLE = 10
PARITY_TOLERANCE = 1e-4


def parity_check(encoder: str = "tiny2",
                 model_path: str = "models/tiny2_fulltrain.pt",
                 table_path: str = "scores/tiny2_val.csv",
                 sample: int = PARITY_SAMPLE,
                 device: str | None = None,
                 tolerance: float = PARITY_TOLERANCE,
                 role_markers: bool = False,
                 log=print) -> float:
    """Compare live encoder scoring against the existing offline val table.

    Loads only the unlabeled columns of the validation sample, scores a small
    fixed set of dialogs live, and compares each candidate against its table
    row. No target, threshold, or metric evaluation is involved.
    """
    import pandas as pd

    _, wp, tp = load_patterns()
    raw = pd.read_csv("data/val.csv", dtype={"chat_id": str},
                      usecols=["chat_id", "vertical", "payload"])
    raw["msgs"] = raw["payload"].map(json.loads)
    sample_df = raw.head(sample)
    rows = score_dialogs(sample_df, wp, tp, encoder, model_path,
                         device=device, fold=-1, log=log,
                         split_label=f"parity-val-head{sample}",
                         role_markers=role_markers)
    table = pd.read_csv(table_path, dtype={"chat_id": str})
    sample_ids = {str(c) for c in sample_df.chat_id}
    table = table[table.chat_id.astype(str).isin(sample_ids)]
    lookup = {
        (str(r.chat_id), int(r.msg_index), int(r.span_start), int(r.span_end)): float(r.score)
        for r in table.itertuples()
    }
    live_keys = set()
    diffs = []
    for r in rows:
        key = (str(r["chat_id"]), int(r["msg_index"]),
               int(r["span_start"]), int(r["span_end"]))
        live_keys.add(key)
        if key not in lookup:
            raise AssertionError(f"parity live row missing from {table_path}: {key}")
        diffs.append(abs(float(r["score"]) - lookup[key]))
    extra = sorted(set(lookup) - live_keys)
    if extra:
        raise AssertionError(
            f"offline table {table_path} has {len(extra)} extra row(s) not scored live: "
            f"{extra[:3]}")
    max_diff = max(diffs) if diffs else 0.0
    print(f"[parity] encoder={encoder} role_markers={role_markers} "
          f"dialogs={len(sample_df)} rows={len(rows)} "
          f"max_abs_diff={max_diff:.8f} tolerance={tolerance:g} -> "
          f"{'OK' if max_diff <= tolerance else 'FAIL'}")
    assert diffs, "parity sample produced no candidate rows"
    assert max_diff <= tolerance, (
        f"live encoder scores differ from {table_path} by {max_diff:.8f} > {tolerance:g}")
    return max_diff


def score_val(encoder: str, out_path: str, epochs: int = 3, lr: float = 3e-5,
            batch_size: int | None = None, seed: int = 20261213,
            limit: int | None = None, device: str | None = None,
            max_width: int = 2048, save_to: str | None = None,
            role_markers: bool = False, log=print) -> list[dict]:
    """Score the validation split with one encoder trained on all of train.

    Early stopping still uses a dialog-disjoint 10% slice from inside train, so
    the validation targets influence no weight and no stopping decision.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train, wp, tp = load_patterns()
    if limit:
        train = train.head(limit)
    val = cr.load_split("val")
    stats: dict = {}
    train_ex = encode_dialogs(train, wp, tp, encoder, stats,
                              max_width=max_width if device == 'cuda' else None,
                              role_markers=role_markers)
    val_ex = encode_dialogs(val, wp, tp, encoder,
                            max_width=max_width if device == 'cuda' else None,
                            role_markers=role_markers)
    pool_ids = list(dict.fromkeys(ex["chat_id"] for ex in train_ex))
    stop_ids = set(pool_ids[:max(1, len(pool_ids) // 10)])
    stop_ex = [ex for ex in train_ex if ex["chat_id"] in stop_ids]
    fit_ex = [ex for ex in train_ex if ex["chat_id"] not in stop_ids]
    log(f"[val] encoder={encoder} device={device} fit={len(fit_ex)} "
        f"stop={len(stop_ex)} val_dialogs={len(val_ex)} "
        f"truncated={stats['truncated']} cls_fallback={stats['cls_fallback']}")
    model = SpanScorer(encoder).to(device)
    train_on_dialogs(model, fit_ex, stop_ex, device, epochs=epochs, lr=lr,
                     batch_size=batch_size or 8,
                     max_width=max_width if device == "cuda" else None,
                     seed=seed, log=log)
    if save_to:
        # one trained full-train encoder, reused by score_split for test.csv
        save_model(model, save_to)
        log(f"[val] saved the full-train encoder to {save_to}")
    rows = score_examples(model, val_ex, device, -1, encoder,
                          max_width if device == "cuda" else None)
    write_table(rows, out_path)
    log(f"[val] wrote {len(rows)} rows to {out_path}")
    return rows


# ------------------------------------------------------------- selfcheck

def _fixtures() -> list[list[dict]]:
    """Three hand-picked dialogs for the assembly and truncation checks: a
    short priced dialog, a buyer-only dialog, and a long dialog with numbers
    in both its head and its tail."""
    return [
        [{"side": False, "text": "За 12 тысяч заберу."},
         {"side": True, "text": "Могу за 14."},
         {"side": False, "text": "Ну максимум 13 тысяч."}],
        [{"side": False, "text": "Сколько стоит?"},
         {"side": True, "text": "1000 руб."}],
        [{"side": True, "text": "Здравствуйте, да, актуально, цена 4 500 000."},
         {"side": False, "text": "Дорого, максимум 3 800 000."},
         {"side": True, "text": "Могу уступить до 4 200 000."},
         {"side": False, "text": "Посмотрю и напишу, maybe позже."},
         {"side": True, "text": "Хорошо, жду вашего решения по объявлению."},
         {"side": False, "text": "За 3 900 тыс заберу сегодня вечером."}],
    ]


def selfcheck() -> None:
    """Workstream 1 checks: assembly, offset remapping, and the fold map."""
    _, wp, tp = load_patterns()

    # 1.2 assembly: messages reproduced in order with and without role
    # prefixes, spans resolve verbatim, and local join keys match candidate_recall
    roles_seen = set()
    for role_markers in (False, True):
        for fx, msgs in enumerate(_fixtures()):
            text, spans = assemble_dialog(msgs, role_markers=role_markers)
            assert len(spans) == len(msgs)
            expected = MSG_SEP.join(
                ((ROLE_SELLER if m.get("side") else ROLE_BUYER)
                 if role_markers else "") + (m.get("text", "") or "")
                for m in msgs)
            assert text == expected, (
                f"fixture {fx} assembly differs (role_markers={role_markers})")
            for i, m in enumerate(msgs):
                body = m.get("text", "") or ""
                s, e = spans[i]
                assert text[s:e] == body, f"fixture {fx} msg {i} does not resolve"
                if role_markers:
                    marker = ROLE_SELLER if m.get("side") else ROLE_BUYER
                    roles_seen.add(marker)
                    assert text[s - len(marker):s] == marker, \
                        f"fixture {fx} msg {i} lacks its role marker before the text"
            records = dialog_records(msgs, wp, tp, role_markers=role_markers)
            positions = cr.dialog_candidates_pos(msgs, wp, tp)
            assert len(records) == len(positions)
            for rec, (_, mi, ls, le) in zip(records, positions):
                assert rec["msg_index"] == mi, f"fixture {fx} message index changed"
                assert (rec["local_start"], rec["local_end"]) == (ls, le), \
                    f"fixture {fx} local offsets differ from candidate_recall"
                assert rec["start"] == rec["msg_start"] + ls
                assert rec["end"] == rec["msg_start"] + le
                # 39,317 of the 39,412 train candidates resolve verbatim; the
                # other 95 join a multi-token run with single spaces while the
                # offsets cover the verbatim region, so those compare equal
                # only after the same whitespace normalization on both sides
                slice_text = text[rec["start"]:rec["end"]]
                assert (_WS.sub(" ", slice_text).strip()
                        == _WS.sub(" ", rec["span"]).strip()), \
                    f"fixture {fx} span does not resolve at its offsets: " \
                    f"{slice_text!r} != {rec['span']!r}"
    assert roles_seen == {ROLE_BUYER, ROLE_SELLER}, roles_seen
    print("[selfcheck 1.2] assembly reproduces messages in order with and "
          "without speaker-role prefixes, and every candidate span resolves "
          "at its offsets with unchanged local join keys")

    # 1.3 truncation: short dialog untouched, head/tail kept, gap unscoreable
    short = "За 12 тысяч заберу."
    t = truncate_head_tail(short, char_offsets(short), max_tokens=8)
    assert t.text == short and not t.dropped and t.shift == 0 and t.kept == [(0, len(short))]
    print("[selfcheck 1.3] a dialog under max_tokens is returned untruncated "
          "with its offsets unchanged")

    # filler in the head and the tail, with the price inside the last 32 tokens
    long_text = " ".join(f"слово{i}" for i in range(400))
    long_text += " " + " ".join(f"хвост{i}" for i in range(300)) + " за 3 800 тыс сейчас"
    offs = char_offsets(long_text)
    t = truncate_head_tail(long_text, offs, max_tokens=64, head=32, tail=32)
    assert t.dropped and t.n_tokens == len(offs)
    assert t.text.count(TRUNC_MARK) == 1
    head_rec = {"span": "слово0", "msg_index": 0, "msg_start": 0, "msg_end": 0,
                "start": 0, "end": len("слово0")}
    kept_head = remap_record(head_rec, t)
    assert kept_head is not None and kept_head["start"] == 0 and kept_head["end"] == head_rec["end"]

    tail_at = long_text.index("3 800")
    tail_rec = {"span": "3 800", "msg_index": 0, "msg_start": 0, "msg_end": 0,
                "start": tail_at, "end": tail_at + len("3 800")}
    kept_tail = remap_record(tail_rec, t)
    assert kept_tail is not None, "tail span should be scoreable"
    assert t.text[kept_tail["start"]:kept_tail["end"]] == "3 800", \
        "remapped tail offsets must point at the same characters"

    gap_rec = {"span": "gap", "msg_index": 0, "msg_start": 0, "msg_end": 0,
               "start": t.kept[0][1] - 2, "end": t.kept[1][0] + 2}
    assert remap_record(gap_rec, t) is None, \
        "a span crossing the dropped middle must be refused"
    print("[selfcheck 1.3] head and tail chunks survive truncation with "
          "offsets that resolve, and a span across the dropped middle is "
          "refused instead of mis-scored")

    # 1.3a prefixed dialog truncation: role markers shift global offsets only,
    # and a kept tail candidate still remaps to its own characters
    long_msgs = [
        {"side": True, "text": "Здравствуйте, актуально, цена 4 500 000."},
        {"side": False, "text": " ".join(f"слово{i}" for i in range(400))},
        {"side": False, "text": " ".join(f"хвост{i}" for i in range(300))
                                + " за 3 800 000 тыс сейчас"},
        {"side": True, "text": "Хорошо, жду вашего решения."},
    ]
    ptext, pspans = assemble_dialog(long_msgs, role_markers=True)
    assert ptext.startswith(ROLE_SELLER) and f"{MSG_SEP}{ROLE_BUYER}" in ptext
    poffs = char_offsets(ptext)
    pt = truncate_head_tail(ptext, poffs, max_tokens=64, head=32, tail=32)
    assert pt.dropped
    precs = dialog_records(long_msgs, wp, tp, role_markers=True)
    p_tail = next(r for r in precs if r["span"] == "3 800 000")
    p_kept = remap_record(p_tail, pt)
    assert p_kept is not None, "prefixed tail candidate should be scoreable"
    assert pt.text[p_kept["start"]:p_kept["end"]] == "3 800 000", \
        "remapped prefixed tail offsets must point at the same characters"
    assert (p_kept["msg_index"], p_kept["local_start"], p_kept["local_end"]) == \
        (p_tail["msg_index"], p_tail["local_start"], p_tail["local_end"]), \
        "truncation must not change the message-local join key"
    print("[selfcheck 1.3a] prefixed dialogs remap a kept tail candidate to "
          "its original text and keep the message-local join key")

    # 1.3b encode_dialogs with truncation: kept spans keep token indices, a
    # dropped-middle span falls back to [CLS], and hard trim does not crash.
    import types

    import pandas as pd

    class _FakeTok:
        sep_tokens = 1

        def __call__(self, text, add_special_tokens=False,
                     return_offsets_mapping=True):
            ids, offs = [], []
            pos = 0
            for chunk in re.split(r"(\[SEP\])", text):
                if not chunk:
                    continue
                if chunk == TRUNC_MARK:
                    start = text.index(chunk, pos)
                    for _ in range(self.sep_tokens):
                        ids.append(1)
                        offs.append((start, start + len(chunk)))
                    pos = start + len(chunk)
                else:
                    for m in re.finditer(r"\S+", chunk):
                        ids.append(2)
                        offs.append((pos + m.start(), pos + m.end()))
                    pos += len(chunk)
            return {"input_ids": ids, "offset_mapping": offs}

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return _FakeTok()

    msgs = [{"side": False, "text": "x"} for _ in range(3000)]
    msgs[0]["text"] = "1000"
    msgs[2200]["text"] = "2000"
    msgs[2999]["text"] = "3000"
    long_df = pd.DataFrame({"chat_id": ["1"], "vertical": ["Goods"],
                            "msgs": [msgs]})
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer
    saved_transformers = sys.modules.get("transformers")
    sys.modules["transformers"] = fake_transformers
    try:
        for role_markers in (False, True):
            stats = {}
            examples = encode_dialogs(long_df, wp, tp, "tiny2", stats,
                                      role_markers=role_markers)
            assert stats["truncated"] == 1 and stats["hard_trim"] == 0, stats
            by_span = {rec["span"]: len(idx) for rec, idx, _ in examples[0]["spans"]}
            assert by_span["1000"] > 0 and by_span["3000"] > 0, by_span
            assert by_span["2000"] == 0, by_span
            assert stats["cls_fallback"] == 1, stats

            _FakeTok.sep_tokens = 200
            stats_trim = {}
            trimmed = encode_dialogs(long_df, wp, tp, "tiny2", stats_trim,
                                     role_markers=role_markers)
            assert stats_trim["truncated"] == 1 and stats_trim["hard_trim"] == 1, stats_trim
            trimmed_by_span = {rec["span"]: len(idx)
                               for rec, idx, _ in trimmed[0]["spans"]}
            assert trimmed_by_span["1000"] > 0, trimmed_by_span
            _FakeTok.sep_tokens = 1
    finally:
        if saved_transformers is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = saved_transformers
    print("[selfcheck 1.3b] truncated dialogs keep head/tail token indices, "
          "dropped spans fall back to [CLS], and hard trim survives")

    # 1.4 fold map: disjoint, complete, and val never used for train scoring
    train = cr.load_split("train")
    val = cr.load_split("val")
    folds = dialog_fold_map(train.chat_id)
    uniq = list(dict.fromkeys(train.chat_id))
    assert set(folds) == set(uniq), "fold map must cover every train dialog"
    assert len(set(folds.values())) == FOLDS, "all folds must be used"
    per_fold = {f: sum(1 for v in folds.values() if v == f) for f in range(FOLDS)}
    assert sum(per_fold.values()) == len(uniq)
    again = dialog_fold_map(train.chat_id)
    assert again == folds, "the fold map must be reproducible from the id order"
    assert not (set(folds) & set(val.chat_id)), "no val dialog may carry a train fold"
    dup_ids = int(train.chat_id.duplicated().sum())
    print(f"[selfcheck 1.4] {len(train)} train rows map to {FOLDS} folds "
          f"{per_fold} over {len(uniq)} unique chat_ids ({dup_ids} repeated rows "
          f"stay in one fold), reproducible and disjoint from val")


def main() -> None:
    if "--selfcheck" in sys.argv:
        selfcheck()
        return

    if "--parity-check" in sys.argv:
        parity_check(
            encoder=_opt("--encoder", "tiny2", str),
            model_path=_opt("--model", "models/tiny2_fulltrain.pt", str),
            table_path=_opt("--parity-table", "scores/tiny2_val.csv", str),
            sample=_opt("--sample", PARITY_SAMPLE, int),
            device=_opt("--device", None, str) or None,
            tolerance=_opt("--tolerance", PARITY_TOLERANCE, float),
            role_markers="--role-markers" in sys.argv)
        return

    train, wp, tp = load_patterns()
    val = cr.load_split("val")
    # the word and tail patterns above are mined from train targets only, and
    # the same pair scores val, so no val target reaches the candidate grammar
    print(f"[counts] train dialogs={len(train)} "
          f"candidates={candidate_counts(train, wp, tp)[1]}")
    print(f"[counts] val dialogs={len(val)} candidates={candidate_counts(val, wp, tp)[1]}")

    folds = dialog_fold_map(train.chat_id)
    print(f"[folds] {len(set(folds.values()))} dialog-grouped folds over "
          f"{len(set(folds))} unique train chat_ids")

    if "--tokenizer" in sys.argv:
        name = sys.argv[sys.argv.index("--tokenizer") + 1]
        report_truncation(train, name,
                          role_markers="--role-markers" in sys.argv)
    else:
        print("[truncation] skipped: pass --tokenizer <hf name> to report the "
              "truncated-dialog count under real subword tokenization")

    if "--oof" in sys.argv:
        name = sys.argv[sys.argv.index("--oof") + 1]
        assert name in ENCODERS, f"unknown encoder {name}; pick one of {sorted(ENCODERS)}"
        out = _opt("--out", f"scores/{name}_oof_train.csv", str)
        mt = _opt("--max-width", 2048, int); bt = _opt("--batch-tokens", 4096, int)
        run_oof(name, out,
                epochs=_opt("--epochs", 3, int),
                lr=_opt("--lr", 3e-5, float),
                batch_size=_opt("--batch", None, int),
                                max_width=min(mt, bt),
                limit=(_opt("--limit", None, int) or None),
                device=_opt("--device", None, str) or None,
                role_markers="--role-markers" in sys.argv)

    if "--val" in sys.argv:
        name = sys.argv[sys.argv.index("--val") + 1]
        assert name in ENCODERS, f"unknown encoder {name}; pick one of {sorted(ENCODERS)}"
        mt = _opt("--max-width", 2048, int); bt = _opt("--batch-tokens", 4096, int)
        score_val(name, _opt("--out", f"scores/{name}_val.csv", str),
                epochs=_opt("--epochs", 3, int), lr=_opt("--lr", 3e-5, float),
                batch_size=_opt("--batch", None, int),
                                max_width=min(mt, bt),
                save_to=_opt("--save-model", f"models/{name}_fulltrain.pt", str),
                device=_opt("--device", None, str) or None,
                role_markers="--role-markers" in sys.argv)

    if "--score-split" in sys.argv:
        # score val or test with an encoder already saved by --val; no training,
        # so the same weights produce the val table and the submission table
        split = sys.argv[sys.argv.index("--score-split") + 1]
        name = _opt("--encoder", "tiny2", str)
        assert name in ENCODERS, f"unknown encoder {name}; pick one of {sorted(ENCODERS)}"
        mt = _opt("--max-width", 2048, int); bt = _opt("--batch-tokens", 4096, int)
        score_split(name, split,
                    _opt("--out", f"scores/{name}_{split}.csv", str),
                    _opt("--model", f"models/{name}_fulltrain.pt", str),
                    max_width=min(mt, bt),
                    device=_opt("--device", None, str) or None,
                    role_markers="--role-markers" in sys.argv)

    if "--smoke" in sys.argv:
        nxt = (sys.argv[sys.argv.index("--smoke") + 1]
               if len(sys.argv) > sys.argv.index("--smoke") + 1 else "")
        smoke(nxt if nxt in ENCODERS else "tiny2")


def _opt(name: str, default, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def smoke(encoder: str, dialogs: int = 24) -> None:
    """End-to-end check of the encoder, the readout, and the table writer on a
    handful of dialogs: one logit per candidate, in [0, 1], with the table's
    locations unique and its row count equal to the candidate count."""
    import candidate_recall as cr

    train, wp, tp = load_patterns()
    priced = train[train.target != NONE].head(dialogs)
    first = priced.iloc[0]
    first_text, first_spans = assemble_dialog(first.msgs)
    expected = MSG_SEP.join(m.get("text", "") or "" for m in first.msgs)
    assert first_text == expected, "default smoke dialog must stay unprefixed"
    for i, m in enumerate(first.msgs):
        s, e = first_spans[i]
        assert first_text[s:e] == (m.get("text", "") or "")
    prefixed_text, prefixed_spans = assemble_dialog(first.msgs, role_markers=True)
    prefixed_expected = MSG_SEP.join(
        (ROLE_SELLER if m.get("side") else ROLE_BUYER)
        + (m.get("text", "") or "") for m in first.msgs)
    assert prefixed_text == prefixed_expected, "role-marker smoke dialog is not prefixed"
    for i, m in enumerate(first.msgs):
        s, e = prefixed_spans[i]
        assert prefixed_text[s:e] == (m.get("text", "") or "")
    stats: dict = {}
    examples = encode_dialogs(priced, wp, tp, encoder, stats)
    n_candidates = sum(len(ex["spans"]) for ex in examples)
    print(f"[smoke:{encoder}] dialogs={len(examples)} candidates={n_candidates} "
          f"truncated={stats['truncated']} cls_fallback={stats['cls_fallback']}")

    import torch

    device = _opt("--device", None, str) or "cpu"
    model = SpanScorer(encoder).to(device)
    batch = examples[:2]
    result = model.score(batch, device)
    scores = result[0] if isinstance(result, tuple) else result
    if not isinstance(scores, list):
        scores = scores.tolist() if hasattr(scores, "tolist") else list(scores)
    n_batch = sum(len(ex["spans"]) for ex in batch)
    assert len(scores) == n_batch, "one logit per candidate"
    assert all(0.0 <= s <= 1.0 for s in scores), "scores must lie in [0, 1]"
    print(f"[smoke:{encoder}] forward pass returned {len(scores)} logits in "
          f"[{min(scores):.4f}, {max(scores):.4f}] on {device}")

    fold = 0
    rows = score_examples(model, examples, device, fold, encoder,
                          2048 if device == "cuda" else None)
    assert len(rows) == n_candidates
    keys = [(r["chat_id"], r["msg_index"], r["span_start"], r["span_end"]) for r in rows]
    assert len(set(keys)) == len(keys), "locations must be unique"
    assert all(0.0 <= r["score"] <= 1.0 for r in rows)

    # the join key must resolve to the same characters the classifier sees
    by_id = {row.chat_id: row.msgs for row in priced.itertuples()}
    norm = lambda s: _WS.sub(" ", s).strip()
    for r in rows:
        text = by_id[r["chat_id"]][r["msg_index"]].get("text", "") or ""
        assert norm(text[r["span_start"]:r["span_end"]]) == norm(r["span"]), \
            "table offsets must resolve to the candidate span inside the message"

    # a prefixed dialog past the encoder ceiling is truncated by head-plus-tail
    # and still yields joinable rows for its kept tail candidate
    import pandas as pd

    long_msgs = [
        {"side": True, "text": "Здравствуйте, актуально, цена 5 000 000."},
        {"side": False, "text": " ".join("слово" for _ in range(2400))
                             + " за 3 800 000 заберу."},
        {"side": True, "text": "Хорошо."},
    ]
    long_df = pd.DataFrame({"chat_id": [f"{first.chat_id}-long"],
                            "vertical": [first.vertical],
                            "msgs": [long_msgs]})
    long_stats: dict = {}
    long_examples = encode_dialogs(long_df, wp, tp, encoder, long_stats,
                                   role_markers=True)
    assert long_stats["truncated"] == 1, long_stats
    long_rows = score_examples(model, long_examples, device, fold, encoder,
                               2048 if device == "cuda" else None)
    assert long_rows, "truncated dialog produced no candidate rows"
    for r in long_rows:
        text = long_msgs[r["msg_index"]].get("text", "") or ""
        assert norm(text[r["span_start"]:r["span_end"]]) == norm(r["span"]), \
            "truncated table offsets must resolve inside the message text"
    print(f"[smoke:{encoder}] truncated prefixed dialog kept "
          f"{len(long_rows)} joinable row(s), "
          f"cls_fallback={long_stats['cls_fallback']}")
    write_table(rows, f"scores/smoke_{encoder}.csv")
    print(f"[smoke:{encoder}] wrote {len(rows)} unique rows to "
          f"scores/smoke_{encoder}.csv")


def report_truncation(df, tokenizer_name: str,
                      role_markers: bool = False) -> None:
    """How many dialogs lose characters to head-plus-tail truncation, and how
    many candidates fall in the dropped middle and become unscoreable."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    _, wp, tp = load_patterns()
    n_truncated = 0
    n_unscoreable = 0
    n_candidates = 0
    longest = 0
    for row in df.itertuples():
        records = dialog_records(row.msgs, wp, tp, role_markers=role_markers)
        text, _ = assemble_dialog(row.msgs, role_markers=role_markers)
        longest = max(longest, len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        trunc = truncate_head_tail(text, tokenizer_offsets(tokenizer, text))
        if trunc.dropped:
            n_truncated += 1
        for rec in records:
            n_candidates += 1
            if remap_record(rec, trunc) is None:
                n_unscoreable += 1
    print(f"[truncation] {tokenizer_name}: {n_truncated}/{len(df)} dialogs "
          f"truncated, {n_unscoreable}/{n_candidates} candidates unscoreable, "
          f"longest dialog {longest} tokens")


if __name__ == "__main__":
    main()