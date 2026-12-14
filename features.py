"""Staged feature builder for the Avito price classifier.

This module owns feature vocabularies, numeric normalization, vertical priors,
named text views, train-fitted feature providers, the block registry, and the
shared feature assembly used by training, validation, and prediction. It stays
torch-free and imports only pandas, numpy, scikit-learn, the standard library,
and `candidate_recall`.
"""

from __future__ import annotations

import math
import pickle
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

import candidate_recall as cr

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
CONTEXT_CHARS = 60          # +/- chars around the span for frame features
CONTEXT_WINDOW = 120        # +/- chars around the span for the TF-IDF context window
NEXT_TURN_MSGS = 2          # seller messages after the buyer's turn to scan
FOLDS = 5

# ---------------------------------------------------------------- vocabularies

# Offer frame: verbs and price prepositions signalling the buyer's own offer
# (motivated by the 41.7% NONE-with-digits trap rate and task exclusion rules).
OFFER_WORDS = [
    "отдам", "отдаю", "отдад", "готов", "готова", "могу", "можем",
    "предложу", "заберу", "возьму", "максимум", "не более", "бюджет",
    "итого", "с меня", "последняя цена", "уступлю", "реально могу",
]
OFFER_PREP = re.compile(r"(?<![\w])за(?![\w])|(?<![\w])до(?![\w])")

# Quantity-trap frame: units that mark a number as NOT a price
# (quantity traps like '1000 шт.', rent-per-unit like 'за квадрат').
QUANTITY_WORDS = [
    "шт", "штук", "штука", "штуки", "метр", "метра", "метров", "км",
    "километр", "год", "года", "лет", "комната", "комнат", "квадрат",
    "м2", "м²", "час", "часа", "суток", "сутки", "литр", "литра",
    "кг", "грамм", "дюйм", "мест", "человек",
]

# Exclusion frames: what the task rules exclude as an answer.
EXCL_DISCOUNT = ["скидк", "уступк", "сбавк", "дисконт"]
EXCL_DELIVERY = ["доставк", "сдэк", "пересыл", "отправк", "курьер"]
EXCL_TRADEIN = ["обмен", "обменя", "доплат", "трейд", "подмен"]

# Seller reaction vocabulary (features, not hard filters: the task counts a
# buyer offer even when the seller refused).
REJECT_WORDS = ["дорого", "дороговато", "нет", "не отдам", "снизь", "мало"]
ACCEPT_WORDS = ["давай", "ок", "окей", "соглас", "договор", "уговор",
                "по рукам", "беру", "иду на"]

# Deal-closure / negotiation-outcome vocabulary (classifier-deal-closure design
# decision 2: hand-written from this project's own autopsy of the Services false
# prices, never taken from the public reference solutions).
# Hesitation markers that end a price-shopping dialog without a deal.
HESITATION_WORDS = ["подумаю", "подумаем", "передумаю", "посмотрю",
                    "подосмотрю", "извините", "спасибо"]
# Retelling markers: the number belongs to somebody else's deal.
RETOLD_WORDS = ["нашёл", "нашел", "у другого", "один написал",
                "говорили", "по объявлениям"]
# Dimension flanks ('120х90') and glued measure units ('35 кг', '10см').
DIM_SEPARATOR = re.compile(r"\d\s*[хx×]\s*\d")
MEASURE_UNITS = ("мм", "см", "кг", "мл", "м", "л")   # longest first
# Clock-like span: '17:30', '17.30', '17 30' (validated by _is_clock_like).
TIME_SPAN = re.compile(r"^(\d{1,2})([:.\s])(\d{2})$")
COLON_TIME = re.compile(r":\d{2}")
# A Latin letter glued to the span ('a315') or one word before it ('acer a315').
LATIN_PRECEDES = re.compile(r"[A-Za-z]\s?$")

# Unit multipliers (design decision 2 / task 2.1): thousand family = 1e3,
# million family = 1e6. 'млрд' is kept in the million family per the task
# spec grouping ('млн/млрд = 1e6'); Russian billion-scale prices are rare
# enough in this data that the distinction does not matter.
UNIT_MULT = {
    "к": 1e3, "тыс": 1e3, "тысяч": 1e3, "тысящ": 1e3, "тыщ": 1e3,
    "тысч": 1e3, "тр": 1e3, "т": 1e3, "тысячи": 1e3, "тысяча": 1e3,
    "млн": 1e6, "мил": 1e6, "мл": 1e6,
    "миллион": 1e6, "миллиона": 1e6, "миллионов": 1e6,
    "милион": 1e6, "милиона": 1e6, "милионов": 1e6,
    "млрд": 1e6, "миллиард": 1e6, "миллиарда": 1e6, "миллиардов": 1e6,
}
CURRENCY = {
    "р": 0, "руб": 0, "рубл": 0, "рублей": 0, "рубля": 0, "руб": 0,
    "рэ": 0, "доллар": 0, "долларов": 0, "евро": 0, "дирхам": 0,
    "т.р": 0, "тыс.р": 0, "usd": 0, "eur": 0,
}
CURRENCY_SYMBOLS = "₽$€£¥"

BASE_FEATURES = [
    "value_log10", "log_gap_prior", "in_prior_range", "is_phone",
    "is_word_only", "has_mult", "roundness", "n_digits",
    "offer_frame", "quantity_trap", "excl_discount", "excl_delivery",
    "excl_tradein", "interrogative", "seller_echo", "seller_reject",
    "seller_accept", "seller_counter", "value_rank_frac", "is_dialog_max",
    "log_scale_gap", "msg_pos_frac",
]

# stage-2 (classifier-tfidf-stage2) appended columns, design decisions 1-2
STAGE2_FEATURES = ["context_score", "dialog_prior"]

# deal-closure (classifier-deal-closure) appended columns, design decision 1
DEAL_FEATURES = ["value_in_question", "dimension_adjacent", "time_slot",
                 "model_number", "no_buyer_ack", "ends_in_hesitation",
                 "third_party_quote"]

# cross-candidate (classifier-cross-candidate-features) appended columns:
# the buyer's last numeric turn and the verbatim span length. Both are
# label-free and computed from the candidate list and the span text.
CROSS_CANDIDATE_FEATURES = ["is_last_price_turn", "surface_len"]

# The deal-closure and cross-candidate columns are part of the hand-crafted
# matrix built by the staged blocks (22 base names -> 29 -> 31).
FEATURES = BASE_FEATURES + DEAL_FEATURES + CROSS_CANDIDATE_FEATURES
SCORE_COLUMN = "encoder_score"

# Which turn's question mark counts for value_in_question. The change's open
# question (candidate's own turn only vs. also the preceding seller turn) is
# settled by the OOF train run; "own" is the shipped default.
QUESTION_SCOPE = "own"

KNOWN_RESOURCES = ("vocab", "priors")


# ---------------------------------------------------------- numeric semantics

def _looks_like_phone(compact: str) -> bool:
    """7+ digit runs starting with 8/7/+ are phone numbers, not prices."""
    digits = re.sub(r"\D", "", compact)
    if len(digits) < 7:
        return False
    return compact.startswith("+") or digits[0] in "78"


def normalize_value(span: str, after: str = "") -> tuple:
    """(normalized value or None, is_phone, is_word_only, has_multiplier).

    Handles decimal commas ('12,5'), grouping dots ('1.430.000', '700.000'),
    glued units ('200т', '20к'), trailing currency ('1000 руб.') and units
    written just after the span ('300 тыс'). Word-only spans get value None.
    """
    s = span.replace("\xa0", " ").strip()
    if not s:
        return None, False, False, False
    compact = re.sub(r"[\s\-()]", "", s)
    if _looks_like_phone(compact):
        return None, True, False, False
    if not re.search(r"\d", s):
        return None, False, True, False

    tokens = [tok for tok in s.split() if tok]
    mult = 1.0
    has_mult = False

    def unit_of(word: str):
        return UNIT_MULT.get(word), CURRENCY.get(word)

    # trailing unit scan over the span tail
    while tokens:
        tok = tokens[-1]
        glued = re.fullmatch(r"(\d[\d.,]*)([а-яёА-ЯЁ]+)(\.?)", tok)
        if glued:
            m, cur = unit_of(glued.group(2).lower())
            if m:
                mult *= m
                has_mult = True
            if m is not None or cur is not None:
                # keep the digit part, drop the glued suffix
                tokens[-1] = glued.group(1)
                if m is not None:
                    break
                continue
            break
        # digits + dotted abbreviations ('50т.р', '6т.р.')
        dotted = re.fullmatch(r"(\d[\d.,]*)([а-яёА-ЯЁ.]+)", tok)
        if dotted:
            hit = False
            for w in re.split(r"[.\s]+", dotted.group(2).lower()):
                if w in UNIT_MULT:
                    mult *= UNIT_MULT[w]
                    has_mult = True
                    hit = True
                elif w in CURRENCY:
                    hit = True
            if hit:
                tokens[-1] = dotted.group(1)
                break
            break
        low = tok.lower().rstrip(".")
        m, cur = unit_of(low)
        if m:
            mult *= m
            has_mult = True
            tokens.pop()
            continue
        if cur is not None:
            tokens.pop()
            continue
        break
    # embedded currency symbols carry no magnitude; clean the token list
    cleaned: list = []
    for tok in tokens:
        for sym in CURRENCY_SYMBOLS:
            tok = tok.replace(sym, " ")
        cleaned.extend(tok.split())
    tokens = cleaned

    # unit written just after the span ('300 тыс', '5 млн')
    if after:
        m = re.match(r"\s*([а-яёА-ЯЁ]+)", after)
        if m:
            w = m.group(1).lower().rstrip(".")
            if w in UNIT_MULT:
                mult *= UNIT_MULT[w]
                has_mult = True

    num = "".join(tokens).replace(" ", "")
    if "," in num:  # decimal comma when 1-2 digits follow it
        head, _, tail = num.rpartition(",")
        if tail.isdigit() and len(tail) <= 2 and "," not in tail:
            num = head + "." + tail
        else:
            num = num.replace(",", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", num):  # grouping dots
        num = num.replace(".", "")
    try:
        value = float(num) * mult
    except ValueError:
        return None, False, False, has_mult
    if value <= 0:
        return None, False, False, has_mult
    return value, False, False, has_mult


def roundness(value) -> float:
    """Trailing-zero count of the integer part (capped), a price-likeness cue."""
    if value is None or not math.isfinite(value):
        return 0.0
    iv = int(value)
    if iv <= 0:
        return 0.0
    z = 0
    while iv % 10 == 0 and z < 6:
        iv //= 10
        z += 1
    return float(z)


def mine_vertical_priors(train_df: pd.DataFrame) -> dict:
    """Median normalized price magnitude per vertical, from TRAIN targets
    only (task 2.3 leak constraint). Word-only / unparseable targets skipped.
    """
    by_vert: dict[str, list] = {v: [] for v in VERTICALS}
    for row in train_df.itertuples():
        if row.target == NONE:
            continue
        val, _, _, _ = normalize_value(str(row.target).strip())
        if val is not None and val > 0:
            by_vert[row.vertical].append(val)
    priors = {}
    for v, vals in by_vert.items():
        priors[v] = float(np.median(vals)) if vals else None
    return priors


# ------------------------------------------------- TF-IDF helper models

def _tfidf_vectorizer() -> TfidfVectorizer:
    """Word (1,2)-grams, sublinear TF, min_df=3, 30k cap (design decision 4)."""
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                           min_df=3, max_features=30000,
                           token_pattern=r"(?u)\b\w+\b")


def _logreg(balanced: bool) -> LogisticRegression:
    """lbfgs logistic regression; the dialog model adds class_weight balanced."""
    return LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42,
                              class_weight="balanced" if balanced else None)


def candidate_context(text: str, s: int, e: int) -> str:
    """The +/- CONTEXT_WINDOW-char window around the span inside its buyer
    message (design decision 2); the span stays inside the window."""
    return text[max(0, s - CONTEXT_WINDOW): e + CONTEXT_WINDOW]


def dialog_text(msgs: list) -> str:
    """Concatenation of ALL message texts, buyer and seller (design decision 3)."""
    return " ".join((m.get("text", "") or "") for m in msgs)


def context_score_oof(contexts: list, y: np.ndarray, splits: list) -> np.ndarray:
    """Out-of-fold per-candidate context scores via the given GroupKFold splits
    (task 2.1). Splits are shared with the GBM loop so no chat straddles."""
    scores = np.zeros(len(contexts))
    for tr, te in splits:
        vec = _tfidf_vectorizer()
        Xt = vec.fit_transform([contexts[i] for i in tr])
        clf = _logreg(False).fit(Xt, y[tr])
        scores[te] = clf.predict_proba(vec.transform([contexts[i] for i in te]))[:, 1]
    return scores


def fit_context_fullfit(train_contexts: list, y_train: np.ndarray) -> dict:
    """Fit the saveable full-train context model (vectorizer + classifier)."""
    vec = _tfidf_vectorizer().fit(train_contexts)
    clf = _logreg(False).fit(vec.transform(train_contexts), y_train)
    return {"vectorizer": vec, "classifier": clf}


def apply_context_fullfit(model: dict, contexts: list) -> np.ndarray:
    """Score new contexts with a fitted full-train context model."""
    return model["classifier"].predict_proba(
        model["vectorizer"].transform(contexts))[:, 1]


def context_score_fullfit(train_contexts: list, y_train: np.ndarray,
                          contexts: list) -> np.ndarray:
    """Scores for new contexts from a vectorizer+classifier fit on all train
    contexts only (val labels never enter)."""
    return apply_context_fullfit(fit_context_fullfit(train_contexts, y_train), contexts)


def dialog_prior_oof(dialog_texts: list, y_dialog: np.ndarray) -> np.ndarray:
    """Out-of-fold per-dialog P(target != NONE) priors via KFold(5) over
    dialogs (task 2.2); one row per dialog, no within-dialog nesting."""
    scores = np.zeros(len(dialog_texts))
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    for tr, te in kf.split(dialog_texts):
        vec = _tfidf_vectorizer()
        Xt = vec.fit_transform([dialog_texts[i] for i in tr])
        clf = _logreg(True).fit(Xt, y_dialog[tr])
        scores[te] = clf.predict_proba(vec.transform([dialog_texts[i] for i in te]))[:, 1]
    return scores


def fit_dialog_prior_fullfit(train_texts: list, y_dialog: np.ndarray) -> dict:
    """Fit the saveable full-train dialog prior model (vectorizer + classifier)."""
    vec = _tfidf_vectorizer().fit(train_texts)
    clf = _logreg(True).fit(vec.transform(train_texts), y_dialog)
    return {"vectorizer": vec, "classifier": clf}


def apply_dialog_prior_fullfit(model: dict, texts: list) -> np.ndarray:
    """Score new dialog texts with a fitted full-train dialog prior model."""
    return model["classifier"].predict_proba(
        model["vectorizer"].transform(texts))[:, 1]


def dialog_prior_fullfit(train_texts: list, y_dialog: np.ndarray,
                         texts: list) -> np.ndarray:
    """Priors for new dialogs from a model fit on all train dialogs only."""
    return apply_dialog_prior_fullfit(
        fit_dialog_prior_fullfit(train_texts, y_dialog), texts)


def add_stage2(X: pd.DataFrame, ctx_scores: np.ndarray,
               dialog_priors: np.ndarray, dialog_sizes: list) -> pd.DataFrame:
    """Append context_score and dialog_prior to the feature matrix (task 3.1).
    The dialog prior repeats across each dialog's contiguous candidate block,
    keeping rows aligned with y, chats, and spans (design decision 6)."""
    return pd.concat([
        X.reset_index(drop=True),
        pd.DataFrame({"context_score": np.asarray(ctx_scores, dtype=float),
                      "dialog_prior": np.repeat(dialog_priors, dialog_sizes)}),
    ], axis=1)


# ------------------------------------------------------------ lexical frames

def _any_word(window: str, words: list) -> int:
    return int(any(w in window for w in words))


def frame_features(msg_text: str, s: int, e: int) -> dict:
    """Local lexical-frame flags over a +/- CONTEXT_CHARS window (task 2.2)."""
    lo = max(0, s - CONTEXT_CHARS)
    hi = min(len(msg_text), e + CONTEXT_CHARS)
    left = msg_text[lo:s].lower()
    right = msg_text[e:hi].lower()
    window = (left + " " + right).strip()
    return {
        "offer_frame": int(_any_word(window, OFFER_WORDS) or bool(OFFER_PREP.search(window))),
        "quantity_trap": _any_word(window, QUANTITY_WORDS),
        "excl_discount": _any_word(window, EXCL_DISCOUNT),
        "excl_delivery": _any_word(window, EXCL_DELIVERY),
        "excl_tradein": _any_word(window, EXCL_TRADEIN),
        "interrogative": int("?" in msg_text or "؟" in msg_text),
    }


# ---------------------------------------------------- deal-closure signals

def _is_terminator(text: str, i: int) -> bool:
    """A newline, or . ! ? that is not a decimal point: a dot only separates
    clauses when it is followed by a space, an uppercase-free gap or the end of
    the message, so '380.000' and '17.30' stay inside one clause."""
    c = text[i]
    if c == "\n":
        return True
    if c in ".!?":
        nxt = text[i + 1] if i + 1 < len(text) else ""
        return not (c == "." and nxt.isdigit())
    return False


def _clause(text: str, s: int, e: int) -> str:
    """The clause holding the span: the text from the previous sentence
    terminator up to and including the next one, so the span keeps its own
    question mark."""
    lo = 0
    for i in range(s - 1, -1, -1):
        if _is_terminator(text, i):
            lo = i + 1
            break
    hi = len(text)
    for i in range(e, len(text)):
        if _is_terminator(text, i):
            hi = i + 1
            break
    return text[lo:hi]


def _preceding_seller_text(msgs: list, texts: list, mi: int) -> str:
    """Text of the nearest seller message before msg index mi ('' if none)."""
    for j in range(mi - 1, -1, -1):
        if msgs[j].get("side") is True:
            return texts[j]
    return ""


def value_in_question(msgs: list, texts: list, mi: int, s: int, e: int) -> int:
    """1 when the candidate value sits in a question-framed clause (the
    price-shopping signature); QUESTION_SCOPE decides whose turn counts."""
    clause = _clause(texts[mi], s, e).lower()
    own = int("?" in clause or "\uff1f" in clause)
    if QUESTION_SCOPE == "own":
        return own
    seller = int("?" in _preceding_seller_text(msgs, texts, mi).lower())
    return seller if QUESTION_SCOPE == "seller" else own | seller


def dimension_adjacent(text: str, s: int, e: int) -> int:
    """1 when the span is flanked by a dimension pattern ('120х90') inside a
    +/-6-char window or by a measure unit glued right after it ('35 кг')."""
    if DIM_SEPARATOR.search(text[max(0, s - 6): min(len(text), e + 6)]):
        return 1
    right = text[e:e + 4].lower()
    for unit in MEASURE_UNITS:
        if right.startswith(unit):
            rest = right[len(unit):]
            if not rest or not rest[0].isalpha():
                return 1
    return 0


def _is_clock_like(span: str) -> bool:
    """True for 'H:MM'/'H.MM'/'HH MM' with a plausible hour and minutes; this
    keeps plain prices like '2 700' out of the time-slot family."""
    m = TIME_SPAN.match(span.strip())
    if not m:
        return False
    return int(m.group(1)) <= 24 and int(m.group(3)) <= 59


def time_slot(text: str, s: int, e: int) -> int:
    """1 when the span is itself a clock pattern ('17:30', '17 30') or is a
    1-2 digit number immediately followed by ':MM'."""
    span = text[s:e]
    if _is_clock_like(span):
        return 1
    colon_adjacent = bool(COLON_TIME.match(text[e:e + 3])) and \
        bool(re.fullmatch(r"\d{1,2}", span.strip()))
    return int(colon_adjacent)


def model_number(text: str, s: int, e: int) -> int:
    """1 when a Latin letter is glued to the span ('a315') or ends the word
    just before it ('acer a315'): device-model fragments, not prices."""
    return int(bool(LATIN_PRECEDES.search(text[max(0, s - 12):s])))


def _seller_numeric_values(text: str) -> set:
    """Normalized values of every digit run in a seller message."""
    vals = set()
    for m in cr.RUN.finditer(text):
        v, is_phone, _, _ = normalize_value(m.group(0).strip())
        if v is not None and not is_phone:
            vals.add(v)
    return vals


def _value_matches(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1.0)


ACCEPT_PATTERNS = tuple(
    re.compile(r"(?<![\w])" + re.escape(w) + (r"(?![\w])" if len(w) <= 3 else ""))
    for w in ACCEPT_WORDS)


def _has_accept(text_low: str) -> bool:
    """True when a message carries an acceptance word (word-aware match:
    bare substring matching would read the 'ок' inside 'покупала' as
    agreement)."""
    return any(p.search(text_low) for p in ACCEPT_PATTERNS)


def _accept_after(msgs: list, texts: list, i: int) -> int:
    """1 when any later message carries an acceptance word (a deal-closure
    signal: the seller's quote was acknowledged)."""
    for j in range(i + 1, len(msgs)):
        if _has_accept(texts[j].lower()):
            return 1
    return 0


def dialog_deal_structure(msgs: list, texts: list) -> tuple:
    """Dialog-level negotiation state shared by one dialog's candidates.

    Returns (no_buyer_ack, hesitation_at_end, accept_suffix): no_buyer_ack is 1
    when the last seller message carrying a number was never acknowledged by a
    later buyer message; hesitation_at_end is 1 when the last buyer message
    carries a hesitation marker; accept_suffix[i] is 1 when some message after
    msg index i carries an acceptance word.
    """
    buyer_idx = [j for j, m in enumerate(msgs) if m.get("side") is not True]
    last_buyer = texts[buyer_idx[-1]].lower() if buyer_idx else ""
    hesitation = int(any(w in last_buyer for w in HESITATION_WORDS))
    # (hesitation markers are long enough that a plain substring test is safe)

    last_quote = -1
    for j, m in enumerate(msgs):
        if m.get("side") is True and _seller_numeric_values(texts[j]):
            last_quote = j
    no_ack = int(last_quote >= 0 and not _accept_after(msgs, texts, last_quote))
    accept_suffix = [_accept_after(msgs, texts, i) for i in range(len(msgs))]

    return no_ack, hesitation, accept_suffix


def _buyer_digit_values(text: str) -> list:
    vals = []
    for m in cr.RUN.finditer(text):
        v, is_phone, _, _ = normalize_value(m.group(0).strip())
        if v is not None and not is_phone:
            vals.append(v)
    return vals


# --------------------------------------------------------------- dialog batch

def patterns_from_vocabulary(vocabulary: list):
    """Compile the word and tail patterns from one ordered vocabulary."""
    return cr.build_word_pattern(list(vocabulary)), cr.build_tail_pattern(list(vocabulary))


@dataclass(frozen=True)
class FeatureResources:
    """Train-mined resources shared by feature blocks and providers."""
    vocab: list
    priors: dict


@dataclass(frozen=True)
class DialogBatch:
    """Label-free dialog and candidate rows in exact model row order."""
    chats: tuple
    verticals: tuple
    msgs: tuple
    texts: tuple
    dialog_sizes: tuple
    row_offsets: tuple
    candidates: tuple
    candidate_dialog_idx: tuple

    @property
    def n_dialogs(self) -> int:
        return len(self.chats)

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    @property
    def candidate_chats(self) -> list:
        return [self.chats[d] for d in self.candidate_dialog_idx]

    @property
    def candidate_spans(self) -> list:
        return [c[0] for c in self.candidates]

    @property
    def candidate_keys(self) -> list:
        return [(self.chats[d], int(mi), int(s), int(e))
                for d, (_span, mi, s, e) in zip(self.candidate_dialog_idx,
                                                self.candidates)]


def prepare_dialogs(df: pd.DataFrame, vocabulary: list) -> DialogBatch:
    """Parse one split into dialog rows and candidate rows, once per dialog.

    No target column is read or carried. Dialog order and candidate order match
    the original classifier loops, so row offsets stay aligned with labels,
    chats, and spans.
    """
    wp, tp = patterns_from_vocabulary(vocabulary)
    chats, verticals, msgs_all, texts_all = [], [], [], []
    sizes, offsets = [], [0]
    candidates, candidate_dialog_idx = [], []
    for row in df.itertuples():
        msgs = row.msgs
        texts = tuple((m.get("text", "") or "") for m in msgs)
        cands = tuple(cr.dialog_candidates_pos(msgs, wp, tp))
        d = len(chats)
        chats.append(str(row.chat_id))
        verticals.append(row.vertical)
        msgs_all.append(msgs)
        texts_all.append(texts)
        sizes.append(len(cands))
        for cand in cands:
            candidates.append(cand)
            candidate_dialog_idx.append(d)
        offsets.append(offsets[-1] + len(cands))
    assert offsets[-1] == len(candidates)
    return DialogBatch(
        chats=tuple(chats),
        verticals=tuple(verticals),
        msgs=tuple(msgs_all),
        texts=tuple(texts_all),
        dialog_sizes=tuple(sizes),
        row_offsets=tuple(offsets),
        candidates=tuple(candidates),
        candidate_dialog_idx=tuple(candidate_dialog_idx),
    )


# ------------------------------------------------------------------- views

@dataclass(frozen=True)
class ViewSpec:
    id: str
    scope: str
    producer: Callable[[DialogBatch], list]


def _candidate_context_view(batch: DialogBatch) -> list:
    out = []
    for d, (span, mi, s, e) in zip(batch.candidate_dialog_idx, batch.candidates):
        text = batch.texts[d][mi] if mi < len(batch.texts[d]) else ""
        out.append(candidate_context(text, s, e))
    return out


def _dialog_text_view(batch: DialogBatch) -> list:
    return [dialog_text(msgs) for msgs in batch.msgs]


VIEW_SPECS = {
    "candidate_context": ViewSpec("candidate_context", "candidate", _candidate_context_view),
    "dialog_text": ViewSpec("dialog_text", "dialog", _dialog_text_view),
}


def build_views(batch: DialogBatch, views=None) -> dict:
    """Compute every registered label-free text view for one batch."""
    specs = VIEW_SPECS if views is None else views
    return {vid: list(spec.producer(batch)) for vid, spec in specs.items()}


# ----------------------------------------------------------------- registry

class FeatureConfigError(ValueError):
    """Invalid feature block declaration or dependency resolution."""


@dataclass(frozen=True)
class BlockSpec:
    id: str
    version: int
    stage: int
    provenance: str
    scope: str
    produces: tuple
    requires_columns: tuple = ()
    requires_views: tuple = ()
    requires_resources: tuple = ()
    requires_blocks: tuple = ()
    builder: Callable | None = None
    provider: object | None = None
    split_policy: str | None = None
    label_scope: str | None = None
    artifact_key: str | None = None


def validate_registry(blocks, views=None, resources=KNOWN_RESOURCES) -> None:
    """Reject duplicate columns, unknown dependencies, cycles, and bad stages."""
    blocks = list(blocks)
    views = VIEW_SPECS if views is None else views
    seen_ids = set()
    producers = {}
    for spec in blocks:
        if not spec.id or spec.id in seen_ids:
            raise FeatureConfigError(f"duplicate block id: {spec.id!r}")
        seen_ids.add(spec.id)
        if spec.stage not in (1, 2, 3, 4):
            raise FeatureConfigError(f"block {spec.id!r} has invalid stage {spec.stage!r}")
        if spec.scope not in ("candidate", "dialog"):
            raise FeatureConfigError(f"block {spec.id!r} has invalid scope {spec.scope!r}")
        if not spec.produces:
            raise FeatureConfigError(f"block {spec.id!r} produces no columns")
        for col in spec.produces:
            if col in producers:
                raise FeatureConfigError(
                    f"duplicate column {col!r} produced by {producers[col].id!r} and {spec.id!r}")
            producers[col] = spec
            if col in ("", None):
                raise FeatureConfigError(f"block {spec.id!r} has an invalid column name")
        if spec.provider is not None and spec.artifact_key is None:
            raise FeatureConfigError(f"fitted block {spec.id!r} needs an artifact_key")
    for spec in blocks:
        for col in spec.requires_columns:
            if col not in producers:
                raise FeatureConfigError(
                    f"block {spec.id!r} requires unknown column {col!r}")
        for view_id in spec.requires_views:
            if view_id not in views:
                raise FeatureConfigError(
                    f"block {spec.id!r} requires unknown view {view_id!r}")
        for res in spec.requires_resources:
            if res not in resources:
                raise FeatureConfigError(
                    f"block {spec.id!r} requires unknown resource {res!r}")
        for bid in spec.requires_blocks:
            if bid not in seen_ids:
                raise FeatureConfigError(
                    f"block {spec.id!r} requires unknown block {bid!r}")
    ids = {spec.id: spec for spec in blocks}
    deps = {spec.id: set(spec.requires_blocks) |
            {producers[c].id for c in spec.requires_columns}
            for spec in blocks}
    visiting, visited = set(), set()

    def _visit(bid, trail):
        if bid in visited:
            return
        if bid in visiting:
            cycle = trail[trail.index(bid):] + [bid]
            raise FeatureConfigError("dependency cycle: " + " -> ".join(cycle))
        visiting.add(bid)
        for nxt in sorted(deps[bid]):
            _visit(nxt, trail + [bid])
        visiting.remove(bid)
        visited.add(bid)

    for spec in blocks:
        _visit(spec.id, [])
    for spec in blocks:
        for col in spec.requires_columns:
            producer = producers[col]
            if producer.stage > spec.stage:
                raise FeatureConfigError(
                    f"stage violation: block {spec.id!r} (stage {spec.stage}) "
                    f"requires column {col!r} from later stage {producer.stage}")
        for bid in spec.requires_blocks:
            producer = ids[bid]
            if producer.stage > spec.stage:
                raise FeatureConfigError(
                    f"stage violation: block {spec.id!r} (stage {spec.stage}) "
                    f"requires block {producer.id!r} from later stage {producer.stage}")
    order = {spec.id: i for i, spec in enumerate(blocks)}
    for spec in blocks:
        for col in spec.requires_columns:
            producer = producers[col]
            if producer.stage == spec.stage and order[producer.id] >= order[spec.id]:
                raise FeatureConfigError(
                    f"block {spec.id!r} requires column {col!r} produced later in the same stage")


def resolve_blocks(blocks=None, *, encoder_available: bool = True,
                   available_resources=KNOWN_RESOURCES):
    """Return (active ordered blocks, skipped blocks) for the current run."""
    blocks = list(DEFAULT_BLOCKS if blocks is None else blocks)
    validate_registry(blocks)
    ordered = sorted(enumerate(blocks), key=lambda pair: (pair[1].stage, pair[0]))
    active, skipped = [], []
    active_cols, active_ids = set(), set()
    available_resources = set(available_resources)
    for _idx, spec in ordered:
        if spec.provenance == "external" and not encoder_available:
            skipped.append(spec)
            continue
        if not set(spec.requires_resources) <= available_resources:
            skipped.append(spec)
            continue
        if any(col not in active_cols for col in spec.requires_columns) or \
                any(bid not in active_ids for bid in spec.requires_blocks):
            skipped.append(spec)
            continue
        # label-free and derived blocks must have a builder; providers/external
        # are handled by the assembly based on their kind.
        if spec.provider is None and spec.provenance != "external" and spec.builder is None:
            raise FeatureConfigError(f"block {spec.id!r} has no builder or provider")
        active.append(spec)
        active_cols.update(spec.produces)
        active_ids.add(spec.id)
    return active, skipped


def active_columns(active_blocks) -> list:
    return [col for spec in active_blocks for col in spec.produces]


def expected_features(encoder_available: bool = True, blocks=None) -> list:
    active, _ = resolve_blocks(blocks, encoder_available=encoder_available)
    return active_columns(active)


def block_manifest(active_blocks) -> list:
    return [{"id": spec.id, "version": spec.version, "stage": spec.stage,
             "columns": list(spec.produces)} for spec in active_blocks]


def fitted_blocks(active_blocks) -> list:
    return [spec for spec in active_blocks if spec.provider is not None]


def provider_artifact_keys(active_blocks) -> set:
    return {spec.artifact_key or spec.id for spec in fitted_blocks(active_blocks)}


def validate_provider_states(active_blocks, providers) -> None:
    """Validate block-keyed provider state mapping against active blocks."""
    if not isinstance(providers, dict):
        raise FeatureConfigError("providers must be a mapping keyed by block id")
    expected = provider_artifact_keys(active_blocks)
    actual = set(providers)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing:
            raise FeatureConfigError(f"missing provider state for block(s) {missing}")
        raise FeatureConfigError(f"unexpected provider state key(s) {extra}")
    for spec in fitted_blocks(active_blocks):
        key = spec.artifact_key or spec.id
        validator = getattr(spec.provider, "validate_state", None)
        if validator is not None:
            try:
                validator(providers[key])
            except Exception as exc:
                raise FeatureConfigError(
                    f"invalid provider state for block {spec.id!r}: {exc}") from exc


# ------------------------------------------------------------ block builders

@dataclass
class _DialogState:
    msgs: list
    texts: list
    cands: list
    prior: float | None
    cand_vals: list
    cand_meta: list
    dialog_max: float | None
    no_buyer_ack: int
    hesitation: int
    accept_suffix: list


class _BuildContext:
    def __init__(self, batch: DialogBatch, resources: FeatureResources, views=None):
        self.batch = batch
        self.resources = resources
        self.views = views if views is not None else build_views(batch)
        self.columns = {}
        self._states = {}

    def state(self, d: int) -> _DialogState:
        if d in self._states:
            return self._states[d]
        start = self.batch.row_offsets[d]
        end = self.batch.row_offsets[d + 1]
        cands = list(self.batch.candidates[start:end])
        texts = list(self.batch.texts[d])
        n_msgs = len(list(self.batch.msgs[d]))
        prior = self.resources.priors.get(self.batch.verticals[d])
        cand_vals, cand_meta = [], []
        for span, mi, s, e in cands:
            after = texts[mi][e:e + 12] if mi < n_msgs else ""
            v, is_phone, is_word, has_mult = normalize_value(span, after)
            cand_vals.append(None if is_phone else v)
            cand_meta.append({
                "span": span, "mi": mi, "s": s, "e": e,
                "text": texts[mi] if mi < len(texts) else "",
                "after": after, "v": v, "is_phone": is_phone,
                "is_word": is_word, "has_mult": has_mult,
            })
        numeric_vals = [v for v in cand_vals if v is not None]
        dialog_max = max(numeric_vals) if numeric_vals else None
        no_ack, hesitation, accept_suffix = dialog_deal_structure(
            list(self.batch.msgs[d]), texts)
        st = _DialogState(msgs=list(self.batch.msgs[d]), texts=texts,
                          cands=cands, prior=prior, cand_vals=cand_vals,
                          cand_meta=cand_meta, dialog_max=dialog_max,
                          no_buyer_ack=no_ack, hesitation=hesitation,
                          accept_suffix=accept_suffix)
        self._states[d] = st
        return st


def _each_candidate(ctx: _BuildContext):
    for d in range(ctx.batch.n_dialogs):
        st = ctx.state(d)
        for idx, meta in enumerate(st.cand_meta):
            yield d, st, idx, meta


def _prior_gap(v, prior):
    if v is None or not prior or prior <= 0:
        return np.nan
    return math.log10(v) - math.log10(prior)


def _build_numeric_shape(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_NUMERIC_SHAPE.produces}
    for _d, st, _idx, meta in _each_candidate(ctx):
        v, prior = meta["v"], st.prior
        out["value_log10"].append(math.log10(v) if v else np.nan)
        out["log_gap_prior"].append(_prior_gap(v, prior))
        out["in_prior_range"].append(int(
            v is not None and prior and prior > 0 and 0.1 * prior <= v <= 10 * prior))
        out["is_phone"].append(int(meta["is_phone"]))
        out["is_word_only"].append(int(meta["is_word"]))
        out["has_mult"].append(int(meta["has_mult"]))
        out["roundness"].append(roundness(v))
        out["n_digits"].append(len(re.sub(r"\D", "", meta["span"])))
    return out


def _build_lexical_frames(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_LEXICAL_FRAMES.produces}
    for _d, _st, _idx, meta in _each_candidate(ctx):
        got = frame_features(meta["text"], meta["s"], meta["e"])
        for name in _BLOCK_LEXICAL_FRAMES.produces:
            out[name].append(got[name])
    return out


def _build_seller_reaction(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_SELLER_REACTION.produces}
    for _d, st, _idx, meta in _each_candidate(ctx):
        msgs, texts = st.msgs, st.texts
        n_msgs = len(msgs)
        span, mi = meta["span"], meta["mi"]
        v = meta["v"]
        # seller echo: verbatim span or normalized value in an EARLIER
        # seller message (Services third-party-retelling failure mode)
        echo = 0
        span_low = span.strip().lower()
        for j in range(mi):
            if msgs[j].get("side") is not True:
                continue
            stext = texts[j]
            if span_low and span_low in stext.lower():
                echo = 1
                break
            if v is not None and any(
                _value_matches(v, sv) for sv in _seller_numeric_values(stext)
            ):
                echo = 1
                break
        # seller reaction in the next turn(s) after this buyer message
        reject = accept = counter = 0
        seen = 0
        buyer_vals = _buyer_digit_values(texts[mi])
        for j in range(mi + 1, min(n_msgs, mi + 1 + NEXT_TURN_MSGS)):
            if msgs[j].get("side") is not True:
                continue
            stext = (texts[j] or "").lower()
            if any(w in stext for w in REJECT_WORDS):
                reject = 1
            if any(w in stext for w in ACCEPT_WORDS):
                accept = 1
            for sv in _seller_numeric_values(texts[j]):
                if not any(_value_matches(sv, bv) for bv in buyer_vals):
                    counter = 1
            seen += 1
            if seen >= NEXT_TURN_MSGS:
                break
        out["seller_echo"].append(echo)
        out["seller_reject"].append(reject)
        out["seller_accept"].append(accept)
        out["seller_counter"].append(counter)
    return out


def _build_dialog_rank(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_DIALOG_RANK.produces}
    for d in range(ctx.batch.n_dialogs):
        st = ctx.state(d)
        n_msgs = len(st.msgs)
        for idx, meta in enumerate(st.cand_meta):
            v = meta["v"]
            if v is None:
                rank_frac = 0.5
                is_max = 0
            else:
                others = [x for k, x in enumerate(st.cand_vals)
                          if k != idx and x is not None]
                below = sum(1 for x in others if x < v)
                rank_frac = below / len(others) if others else 0.5
                is_max = int(st.dialog_max is not None
                             and _value_matches(v, st.dialog_max))
            if v is None or st.dialog_max is None or st.dialog_max <= 0 or v <= 0:
                scale_gap = np.nan
            else:
                scale_gap = math.log10(v) - math.log10(st.dialog_max)
            mi = meta["mi"]
            out["value_rank_frac"].append(rank_frac)
            out["is_dialog_max"].append(is_max)
            out["log_scale_gap"].append(scale_gap)
            out["msg_pos_frac"].append(mi / (n_msgs - 1) if n_msgs > 1 else 0.0)
    return out


def _build_deal_span(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_DEAL_SPAN.produces}
    for _d, st, _idx, meta in _each_candidate(ctx):
        text, s, e = meta["text"], meta["s"], meta["e"]
        mi, msgs, texts = meta["mi"], st.msgs, st.texts
        out["value_in_question"].append(value_in_question(msgs, texts, mi, s, e))
        out["dimension_adjacent"].append(dimension_adjacent(text, s, e))
        out["time_slot"].append(time_slot(text, s, e))
        out["model_number"].append(model_number(text, s, e))
    return out


def _build_dialog_deal_state(ctx: _BuildContext) -> dict:
    out = {"no_buyer_ack": []}
    for d in range(ctx.batch.n_dialogs):
        out["no_buyer_ack"].append(ctx.state(d).no_buyer_ack)
    return out


def _build_deal_candidate_flags(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_DEAL_CANDIDATE.produces}
    for _d, st, _idx, meta in _each_candidate(ctx):
        mi = meta["mi"]
        accept = st.accept_suffix[mi] if mi < len(st.accept_suffix) else 0
        out["ends_in_hesitation"].append(int(st.hesitation and not accept))
        out["third_party_quote"].append(
            int(any(w in meta["text"].lower() for w in RETOLD_WORDS)))
    return out


def _build_cross_candidate_flags(ctx: _BuildContext) -> dict:
    out = {name: [] for name in _BLOCK_CROSS_CANDIDATE.produces}
    for _d, st, idx, meta in _each_candidate(ctx):
        out["is_last_price_turn"].append(
            int(not any(x is not None for x in st.cand_vals[idx + 1:])))
        out["surface_len"].append(len(meta["span"]))
    return out


# ---------------------------------------------------------- fitted providers

class ContextScoreProvider:
    def fit_oof(self, ctx, y, splits):
        return context_score_oof(ctx.views["candidate_context"], np.asarray(y), splits)

    def fit_full(self, ctx, y):
        return fit_context_fullfit(ctx.views["candidate_context"], np.asarray(y))

    def apply(self, state, ctx):
        return apply_context_fullfit(state, ctx.views["candidate_context"])

    def validate_state(self, state):
        _validate_tfidf_state(state, "context_score")


class DialogPriorProvider:
    def fit_oof(self, ctx, y, splits):
        return dialog_prior_oof(ctx.views["dialog_text"], np.asarray(y))

    def fit_full(self, ctx, y):
        return fit_dialog_prior_fullfit(ctx.views["dialog_text"], np.asarray(y))

    def apply(self, state, ctx):
        return apply_dialog_prior_fullfit(state, ctx.views["dialog_text"])

    def validate_state(self, state):
        _validate_tfidf_state(state, "dialog_prior")


def _validate_tfidf_state(state, name):
    if (not isinstance(state, dict)
            or "vectorizer" not in state or "classifier" not in state):
        raise FeatureConfigError(
            f"{name} state must be a mapping with vectorizer and classifier")


# --------------------------------------------------------------- block specs

_BLOCK_NUMERIC_SHAPE = BlockSpec(
    id="numeric_shape", version=1, stage=1, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[:8]),
    requires_resources=("priors",), builder=_build_numeric_shape)
_BLOCK_LEXICAL_FRAMES = BlockSpec(
    id="lexical_frames", version=1, stage=1, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[8:14]),
    builder=_build_lexical_frames)
_BLOCK_SELLER_REACTION = BlockSpec(
    id="seller_reaction", version=1, stage=1, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[14:18]),
    builder=_build_seller_reaction)
_BLOCK_DIALOG_RANK = BlockSpec(
    id="dialog_rank", version=1, stage=1, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[18:22]),
    builder=_build_dialog_rank)
_BLOCK_DEAL_SPAN = BlockSpec(
    id="deal_span", version=1, stage=1, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[22:26]),
    builder=_build_deal_span)
_BLOCK_DIALOG_DEAL_STATE = BlockSpec(
    id="dialog_deal_state", version=1, stage=2, provenance="label_free",
    scope="dialog", produces=(FEATURES[26],),
    builder=_build_dialog_deal_state)
_BLOCK_DEAL_CANDIDATE = BlockSpec(
    id="deal_candidate_flags", version=1, stage=2, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[27:29]),
    builder=_build_deal_candidate_flags)
_BLOCK_CROSS_CANDIDATE = BlockSpec(
    id="cross_candidate_flags", version=1, stage=2, provenance="label_free",
    scope="candidate", produces=tuple(FEATURES[29:31]),
    builder=_build_cross_candidate_flags)
_BLOCK_CONTEXT_SCORE = BlockSpec(
    id="context_score", version=1, stage=3, provenance="fitted_oof",
    scope="candidate", produces=("context_score",),
    requires_views=("candidate_context",),
    provider=ContextScoreProvider(), split_policy="shared_candidate_splits",
    label_scope="candidate", artifact_key="context_score")
_BLOCK_DIALOG_PRIOR = BlockSpec(
    id="dialog_prior", version=1, stage=3, provenance="fitted_oof",
    scope="dialog", produces=("dialog_prior",),
    requires_views=("dialog_text",),
    provider=DialogPriorProvider(), split_policy="dialog_kfold",
    label_scope="dialog", artifact_key="dialog_prior")
_BLOCK_ENCODER_SCORE = BlockSpec(
    id="encoder_score", version=1, stage=3, provenance="external",
    scope="candidate", produces=(SCORE_COLUMN,))

DEFAULT_BLOCKS = (
    _BLOCK_NUMERIC_SHAPE,
    _BLOCK_LEXICAL_FRAMES,
    _BLOCK_SELLER_REACTION,
    _BLOCK_DIALOG_RANK,
    _BLOCK_DEAL_SPAN,
    _BLOCK_DIALOG_DEAL_STATE,
    _BLOCK_DEAL_CANDIDATE,
    _BLOCK_CROSS_CANDIDATE,
    _BLOCK_CONTEXT_SCORE,
    _BLOCK_DIALOG_PRIOR,
    _BLOCK_ENCODER_SCORE,
)


# --------------------------------------------------------------- assembly

def _broadcast(values, batch: DialogBatch, scope: str, block_id: str, col: str):
    seq = list(values) if not isinstance(values, np.ndarray) else values
    if scope == "dialog":
        if len(seq) != batch.n_dialogs:
            raise FeatureConfigError(
                f"block {block_id!r} column {col!r} expected {batch.n_dialogs} "
                f"dialog values, got {len(seq)}")
        if isinstance(seq, np.ndarray):
            return np.repeat(seq, batch.dialog_sizes)
        return np.repeat(np.asarray(seq), batch.dialog_sizes)
    if len(seq) != batch.n_candidates:
        raise FeatureConfigError(
            f"block {block_id!r} column {col!r} expected {batch.n_candidates} "
            f"candidate values, got {len(seq)}")
    return values


def _store_block_output(spec: BlockSpec, result, ctx: _BuildContext,
                        emitted: list, ctx_cols: dict) -> None:
    if isinstance(result, np.ndarray) and len(spec.produces) == 1:
        result = {spec.produces[0]: result}
    if not isinstance(result, dict):
        raise FeatureConfigError(
            f"block {spec.id!r} builder/provider must return a column mapping")
    missing = [c for c in spec.produces if c not in result]
    extra = [c for c in result if c not in spec.produces]
    if missing or extra:
        raise FeatureConfigError(
            f"block {spec.id!r} columns mismatch: missing={missing} extra={extra}")
    for col in spec.produces:
        values = _broadcast(result[col], ctx.batch, spec.scope, spec.id, col)
        if col in ctx_cols:
            raise FeatureConfigError(f"duplicate column produced at assembly: {col!r}")
        ctx_cols[col] = values
        ctx.columns[col] = values
        emitted.append(col)


def _labels_for_scope(labels, scope: str, batch: DialogBatch):
    if labels is None or scope not in labels:
        raise FeatureConfigError(f"missing {scope!r} labels for fitted provider")
    arr = np.asarray(labels[scope])
    expected = batch.n_candidates if scope == "candidate" else batch.n_dialogs
    if len(arr) != expected:
        raise FeatureConfigError(
            f"{scope} labels expected {expected} rows, got {len(arr)}")
    return arr


def _frame_from_columns(ctx_cols: dict, columns: list) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()
    data = {col: ctx_cols[col] for col in columns}
    if ctx_cols and all(len(v) == 0 for v in ctx_cols.values()):
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(data, columns=columns)


def build_oof_matrix(batch: DialogBatch, resources: FeatureResources,
                     labels: dict, splits: list, *,
                     encoder_available: bool = True,
                     external_scores: dict | None = None,
                     blocks=None):
    """Assemble the OOF training matrix through every active block."""
    active, skipped = resolve_blocks(blocks, encoder_available=encoder_available)
    ctx = _BuildContext(batch, resources)
    ctx_cols, emitted = {}, []
    for spec in active:
        if spec.provider is not None:
            if spec.split_policy == "shared_candidate_splits" and splits is None:
                raise FeatureConfigError(f"block {spec.id!r} needs shared splits")
            y = _labels_for_scope(labels, spec.label_scope, batch)
            if batch.n_candidates == 0 and spec.scope == "candidate":
                result = {col: [] for col in spec.produces}
            elif batch.n_dialogs == 0 and spec.scope == "dialog":
                result = {col: [] for col in spec.produces}
            else:
                result = spec.provider.fit_oof(ctx, y, splits)
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
        elif spec.provenance == "external":
            if not isinstance(external_scores, dict):
                raise FeatureConfigError(
                    f"missing external scores for block {spec.id!r}")
            result = {}
            for col in spec.produces:
                if col not in external_scores:
                    raise FeatureConfigError(f"missing external score column {col!r}")
                result[col] = external_scores[col]
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
        else:
            result = spec.builder(ctx)
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
    columns = active_columns(active)
    assert emitted == columns
    return _frame_from_columns(ctx_cols, columns), active, skipped


def build_eval_matrix(batch: DialogBatch, resources: FeatureResources,
                      provider_states: dict, *,
                      encoder_available: bool = True,
                      external_scores: dict | None = None,
                      blocks=None):
    """Assemble a validation or prediction matrix from full-fit providers."""
    active, skipped = resolve_blocks(blocks, encoder_available=encoder_available)
    if providers_expected := fitted_blocks(active):
        if not isinstance(provider_states, dict):
            raise FeatureConfigError("provider_states must be a mapping")
        for spec in providers_expected:
            key = spec.artifact_key or spec.id
            if key not in provider_states:
                raise FeatureConfigError(
                    f"missing provider state for block {spec.id!r} (key {key!r})")
    ctx = _BuildContext(batch, resources)
    ctx_cols, emitted = {}, []
    for spec in active:
        if spec.provider is not None:
            state = provider_states[spec.artifact_key or spec.id]
            if batch.n_candidates == 0 and spec.scope == "candidate":
                result = {col: [] for col in spec.produces}
            elif batch.n_dialogs == 0 and spec.scope == "dialog":
                result = {col: [] for col in spec.produces}
            else:
                result = spec.provider.apply(state, ctx)
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
        elif spec.provenance == "external":
            if not isinstance(external_scores, dict):
                raise FeatureConfigError(
                    f"missing external scores for block {spec.id!r}")
            result = {}
            for col in spec.produces:
                if col not in external_scores:
                    raise FeatureConfigError(f"missing external score column {col!r}")
                result[col] = external_scores[col]
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
        else:
            result = spec.builder(ctx)
            _store_block_output(spec, result, ctx, emitted, ctx_cols)
    columns = active_columns(active)
    assert emitted == columns
    return _frame_from_columns(ctx_cols, columns), active, skipped


def fit_full_providers(batch: DialogBatch, resources: FeatureResources,
                       labels: dict, *,
                       encoder_available: bool = True,
                       blocks=None):
    """Fit every active fitted provider on full train, target-free batch."""
    active, skipped = resolve_blocks(blocks, encoder_available=encoder_available)
    ctx = _BuildContext(batch, resources)
    states = {}
    for spec in fitted_blocks(active):
        y = _labels_for_scope(labels, spec.label_scope, batch)
        state = spec.provider.fit_full(ctx, y)
        validator = getattr(spec.provider, "validate_state", None)
        if validator is not None:
            validator(state)
        states[spec.artifact_key or spec.id] = state
    return states, active, skipped


def group_runs(chats: list, scores: list, spans: list) -> dict:
    """chat_id -> [(score, span), ...] exploiting the batch's contiguous
    per-dialog candidate row order."""
    out: dict = {}
    start = 0
    for i in range(1, len(chats) + 1):
        if i == len(chats) or chats[i] != chats[start]:
            out[chats[start]] = [(float(scores[j]), spans[j])
                                 for j in range(start, i)]
            start = i
    return out


def build_label_free_features(batch: DialogBatch, resources: FeatureResources,
                              *, blocks=None):
    """Assemble only Stage 1 and Stage 2 label-free blocks (for parity tests)."""
    active, skipped = resolve_blocks(blocks, encoder_available=False)
    label_free = [spec for spec in active if spec.stage in (1, 2)]
    ctx = _BuildContext(batch, resources)
    ctx_cols, emitted = {}, []
    for spec in label_free:
        if spec.provider is not None or spec.provenance == "external":
            continue
        result = spec.builder(ctx)
        _store_block_output(spec, result, ctx, emitted, ctx_cols)
    columns = active_columns(label_free)
    if emitted != columns:
        raise FeatureConfigError("label-free block order drifted")
    return _frame_from_columns(ctx_cols, columns), label_free


# ----------------------------------------------------- external score alignment

class MissingScoreError(RuntimeError):
    """A generated candidate has no record in an external score table."""


def _row_field(row, name):
    if isinstance(row, dict):
        return row[name]
    return getattr(row, name)


def align_external_scores(batch: DialogBatch, rows, column: str,
                          *, source: str = "live encoder") -> np.ndarray:
    """Align external score rows with batch candidates by candidate location.

    Rows are keyed by `(chat_id, msg_index, span_start, span_end)`. The first
    row per location wins, matching the score-table writer. Missing, extra, or
    out-of-range scores are refused instead of imputed.
    """
    lookup = {}
    for row in rows:
        key = (str(_row_field(row, "chat_id")),
               int(_row_field(row, "msg_index")),
               int(_row_field(row, "span_start")),
               int(_row_field(row, "span_end")))
        value = float(_row_field(row, "score"))
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{source} score out of [0, 1] at {key}: {value}")
        if key not in lookup:
            lookup[key] = value
    keys = [(str(batch.chats[d]), int(mi), int(s), int(e))
            for d, (_span, mi, s, e) in zip(batch.candidate_dialog_idx,
                                            batch.candidates)]
    missing = [k for k in keys if k not in lookup]
    if missing:
        raise MissingScoreError(
            f"missing {source} score for candidate at {missing[0]} "
            f"(total missing: {len(missing)}); refusing to impute a score")
    extra = sorted(set(lookup) - set(keys))
    if extra:
        if source == "live encoder":
            raise RuntimeError(
                f"live encoder returned {len(extra)} score row(s) not matching "
                f"candidates: {extra[:3]}")
        raise RuntimeError(
            f"{source} has {len(extra)} extra score row(s) not matching "
            f"candidates: {extra[:3]}")
    return np.asarray([lookup[k] for k in keys], dtype=float)


# ------------------------------------------------------------------- selfcheck

def selfcheck() -> None:
    """Feature parsing, registry, staged assembly, provider, and join checks."""
    print("== features selfcheck ==")
    # numeric normalization
    checks = [
        ("2 700", 2700.0, ""),
        ("12,5", 12.5, ""),
        ("1000 руб.", 1000.0, " сегодня"),
        ("20к", 20_000.0, ""),
        ("1.5 млн.", 1_500_000.0, ""),
        ("700.000", 700_000.0, ""),
        ("1.430.000", 1_430_000.0, ""),
        ("300 тыс", 300_000.0, " руб"),
        ("300тыс.", 300_000.0, ""),
        ("25000р", 25_000.0, ""),
        ("50т.р", 50_000.0, ""),
    ]
    for span, expected, after in checks:
        v, _phone, _, _ = normalize_value(span, after)
        ok = v is not None and abs(v - expected) < 1e-6
        print(f"  normalize_value({span!r}, {after!r}) -> {v}  {'OK' if ok else 'FAIL'}")
        assert ok, f"numeric spot check failed for {span!r}"
    v, phone, _, _ = normalize_value("89261234567")
    print(f"  normalize_value('89261234567') -> phone={phone}  "
          f"{'OK' if phone else 'FAIL'}")
    assert phone and v is None, "phone guard must flag 7+ digit 8/7/+ runs"
    v, _, word, _ = normalize_value("полтинник")
    assert v is None and word, "word-only spans must yield no numeric value"

    # lexical frames on misses.csv excerpts
    misses = pd.read_csv("misses.csv")
    frame_cases = [
        ("можете сделать скидку? отдам за 500", "excl_discount"),
        ("телефон за 7000₽ с доставкой", "excl_delivery"),
        ("1000 шт. не price", "quantity_trap"),
        ("готов отдать за 3000", "offer_frame"),
    ]
    for text, flag in frame_cases:
        m = re.search(r"\d[\d\s.,]*\d|\d", text)
        assert m, f"no digit run in frame case {text!r}"
        got = frame_features(text, m.start(), m.end())
        print(f"  frame {flag} on {text!r} -> {got[flag]}  "
              f"{'OK' if got[flag] else 'FAIL'}")
        assert got[flag], f"frame {flag} did not fire on {text!r}"
    miss_frame_cases = [
        ("скидк", "excl_discount"),
        ("доставк|сдэк|пересыл", "excl_delivery"),
        ("шт", "quantity_trap"),
        (r"\?", "interrogative"),
    ]
    for pat, flag in miss_frame_cases:
        hits = misses[misses.excerpt.str.contains(pat, na=False, regex=True)]
        checked = 0
        for ex in hits.excerpt:
            for m in re.finditer(r"\d[\d\s.,]*\d|\d", ex):
                if frame_features(ex, m.start(), m.end())[flag]:
                    checked += 1
                    break
        print(f"  misses.csv {flag} via {pat!r}: {checked}/{len(hits)} excerpts fire")
        assert checked > 0, f"no misses.csv excerpt fires {flag} for {pat!r}"

    train = cr.load_split("train")
    vocab = cr.mine_word_vocab(train)
    wp, tp = patterns_from_vocabulary(vocab)
    priors = mine_vertical_priors(train)
    resources = FeatureResources(vocab=vocab, priors=priors)
    print("  vertical priors (train-only medians): "
          + ", ".join(f"{v}={p:,.0f}" if p else f"{v}=n/a"
                      for v, p in priors.items()))
    assert priors["Realty"] and priors["Realty"] > priors["Goods"] >= 0
    assert priors["Realty"] >= 1e4 and priors["Goods"] < 1e5
    priced = train.loc[train.target != "NONE", "target"].astype(str).str.strip()
    numeric = [t for t in priced if re.search(r"\d", t)]
    parsed = sum(1 for t in numeric if normalize_value(t)[0] is not None)
    print(f"  priced numeric targets parseable: {parsed}/{len(numeric)}")
    assert parsed / len(numeric) > 0.9, "too many priced targets unparseable"

    # registry order and current baseline widths
    assert expected_features(True) == FEATURES + STAGE2_FEATURES + [SCORE_COLUMN]
    assert len(expected_features(True)) == 34
    assert expected_features(False) == FEATURES + STAGE2_FEATURES
    assert len(expected_features(False)) == 33
    print(f"  registry columns: {len(expected_features(True))} default, "
          f"{len(expected_features(False))} classic  OK")

    # registry validation fixtures
    def _bad_registry(blocks):
        try:
            validate_registry(blocks)
        except FeatureConfigError as exc:
            return str(exc)
        raise AssertionError("invalid registry was accepted")

    def _dummy_block(bid, produces, stage=1, requires_columns=(), requires_blocks=()):
        return BlockSpec(id=bid, version=1, stage=stage, provenance="label_free",
                         scope="candidate", produces=tuple(produces),
                         requires_columns=tuple(requires_columns),
                         requires_blocks=tuple(requires_blocks),
                         builder=lambda ctx: {c: [] for c in produces})

    msg = _bad_registry([_dummy_block("a", ["x"]), _dummy_block("b", ["x"])])
    assert "duplicate column" in msg, msg
    msg = _bad_registry([_dummy_block("a", ["x"], requires_columns=["missing"])])
    assert "unknown column" in msg, msg
    msg = _bad_registry([
        _dummy_block("a", ["x"], requires_columns=["y"]),
        _dummy_block("b", ["y"], requires_columns=["x"]),
    ])
    assert "cycle" in msg, msg
    msg = _bad_registry([
        _dummy_block("late", ["y"], stage=2),
        _dummy_block("early", ["x"], stage=1, requires_columns=["y"]),
    ])
    assert "stage violation" in msg, msg
    print("  registry rejects duplicate columns, unknown deps, cycles, stage violations  OK")

    # baseline matrix regression hash on the first 20 train dialogs
    sub = train.head(20)
    sub_batch = prepare_dialogs(sub, vocab)
    X_sub, label_free_blocks = build_label_free_features(sub_batch, resources)
    assert list(X_sub.columns) == FEATURES
    assert len(X_sub) == sub_batch.n_candidates
    assert "numeric_shape" in [b.id for b in label_free_blocks]
    assert "dialog_deal_state" in [b.id for b in label_free_blocks]
    import hashlib
    h = hashlib.sha256(X_sub.round(10).to_csv(index=False).encode()).hexdigest()
    print(f"  label-free matrix on first 20 dialogs: {len(X_sub)} rows x "
          f"{len(X_sub.columns)} cols hash={h[:12]}  "
          f"{'OK' if h == '4fabf112ee4f6af331ad6b816625398d0f634ddbba479e48eb9c59a38de8a592' else 'FAIL'}")
    assert h == "4fabf112ee4f6af331ad6b816625398d0f634ddbba479e48eb9c59a38de8a592", \
        f"label-free matrix drifted: {h}"
    views = build_views(sub_batch)
    ctx_hash = hashlib.sha256("\n".join(views["candidate_context"]).encode()).hexdigest()
    dt_hash = hashlib.sha256("\n".join(views["dialog_text"]).encode()).hexdigest()
    assert ctx_hash == "7f7f352d81507a6544bc4d2285dc70b60b72d7cd7a05cbdc457f0dedc2cc695d"
    assert dt_hash == "03c07f1b4085885aa0984f4b2c9b5c044f842bae9137fbd1f777c0f00d73b761"
    print("  candidate_context and dialog_text views match baseline hashes  OK")

    # Cross-candidate fixtures.
    last_dlg = [
        {"side": False, "text": "За 5000 заберу"},
        {"side": True, "text": "Хорошо"},
        {"side": False, "text": "А если 2 штуки?"},
    ]
    last_df = pd.DataFrame([{"chat_id": "last", "vertical": "Goods",
                             "msgs": last_dlg}])
    last_X, _ = build_label_free_features(prepare_dialogs(last_df, vocab), resources)
    flags = last_X["is_last_price_turn"].tolist()
    print(f"  cross-candidate last-turn {[c[0] for c in cr.dialog_candidates_pos(last_dlg, wp, tp)]} -> {flags}")
    assert len(flags) >= 2 and flags[0] == 0 and flags[-1] == 1

    surface_dlg = [{"side": False, "text": "За 12,5к заберу"}]
    surface_batch = prepare_dialogs(pd.DataFrame([
        {"chat_id": "surface", "vertical": "Goods", "msgs": surface_dlg}]), vocab)
    surface_X, _ = build_label_free_features(surface_batch, resources)
    assert all(surface_X["surface_len"].iloc[i] == len(surface_batch.candidates[i][0])
               for i in range(len(surface_X)))

    # target-stripped parity and label-free batch boundary
    freedom_dlg = [{"side": False, "text": "5000"}]
    freedom_with = pd.DataFrame([
        {"chat_id": "fixture-price", "vertical": "Goods", "msgs": freedom_dlg,
         "target": "5000"}])
    freedom_without = freedom_with.drop(columns=["target"])
    b_with = prepare_dialogs(freedom_with, vocab)
    b_without = prepare_dialogs(freedom_without, vocab)
    X_with, _ = build_label_free_features(b_with, resources)
    X_without, _ = build_label_free_features(b_without, resources)
    assert not hasattr(b_with, "target"), "DialogBatch must not carry a target"
    pd.testing.assert_frame_equal(X_with.reset_index(drop=True),
                                  X_without.reset_index(drop=True))
    print(f"  DialogBatch is label-free and carries no target on "
          f"{len(X_with)} candidate(s)  OK")

    # deal-closure extractors and dialog fixtures
    deal_cases = [
        ("Габариты 120х90 см подойдёт?", "dimension_adjacent"),
        ("Запишу вас на 17 30", "time_slot"),
        ("Записываю вас на 17:30", "time_slot"),
        ("У меня acer a315, сколько?", "model_number"),
        ("А за 2500 отдадите?", "value_in_question"),
    ]
    for text, flag in deal_cases:
        m = re.search(r"\d[\d\s.,]*\d|\d", text)
        assert m, f"no digit run in deal-closure case {text!r}"
        got = {"value_in_question": value_in_question([], [text], 0, m.start(), m.end()),
               "dimension_adjacent": dimension_adjacent(text, m.start(), m.end()),
               "time_slot": time_slot(text, m.start(), m.end()),
               "model_number": model_number(text, m.start(), m.end())}
        print(f"  deal-closure {flag} on {text!r} -> {got[flag]}  "
              f"{'OK' if got[flag] else 'FAIL'}")
        assert got[flag], f"{flag} did not fire on {text!r}"
    for text in ("Отдам за 5000, торг уместен", "Цена 5000. Скинете?"):
        m = re.search(r"\d[\d\s.,]*\d|\d", text)
        got = {"value_in_question": value_in_question([], [text], 0, m.start(), m.end()),
               "dimension_adjacent": dimension_adjacent(text, m.start(), m.end()),
               "time_slot": time_slot(text, m.start(), m.end()),
               "model_number": model_number(text, m.start(), m.end())}
        assert not any(got.values()), f"deal-closure fired on plain price turn {text!r}"

    dlg_quoted = [
        {"side": False, "text": "Сколько будет стоить выкопать яму под три кольца?"},
        {"side": True, "text": "Здравствуйте. Какой диаметр колец?"},
        {"side": False, "text": "Внутренний 1,5"},
        {"side": True, "text": "13000"},
        {"side": False, "text": "Хорошо я подумаю"},
    ]
    dlg_retold = [
        {"side": False, "text": "Здравствуйте! Вам не нужен пластик прозрачный pc?"},
        {"side": True, "text": "Фото посмотрел у вас в объявлений. НА Озоне 3 тыс руб новый"},
        {"side": False, "text": "Он новый, вскрыта упаковка. Покупала за 3800"},
        {"side": False, "text": "Отдам за 2500"},
        {"side": True, "text": "Я подумаю, завтра напомните. Спасибо"},
        {"side": False, "text": "Здравствуйте, извините, уже забрали, спасибо."},
    ]
    dlg_third = [
        {"side": True, "text": "Данную модель могу напечатать за 2500 своим пластиком"},
        {"side": False, "text": "Жесть, я за 900 нашёл уже"},
        {"side": True, "text": "Есть такой вариант например 650 рублей будет стоить"},
        {"side": False, "text": "Да не, там просто тип такую же продаёт"},
    ]
    dlg_closed = [
        {"side": True, "text": "Здравствуйте, цена 5000"},
        {"side": False, "text": "Хорошо, беру за 5000"},
    ]
    for name, dlg, expect in (
            ("quoted", dlg_quoted, {"no_buyer_ack": 1, "ends_in_hesitation": 1}),
            ("retold", dlg_retold, {"no_buyer_ack": 1, "ends_in_hesitation": 1}),
            ("third", dlg_third, {"no_buyer_ack": 1, "third_party_quote": 1})):
        df = pd.DataFrame([{"chat_id": name, "vertical": "Services", "msgs": dlg}])
        X, _ = build_label_free_features(prepare_dialogs(df, vocab), resources)
        assert len(X), f"deal fixture {name} produced no candidates"
        fired = {k: int(X[k].max()) for k in expect}
        print(f"  deal structure {expect} -> {fired} over {len(X)} candidates")
        assert fired == expect, f"deal-structure flags wrong for {name}: {fired}"
    closed_X, _ = build_label_free_features(
        prepare_dialogs(pd.DataFrame([
            {"chat_id": "closed", "vertical": "Goods", "msgs": dlg_closed}]), vocab),
        resources)
    assert len(closed_X) and not any(closed_X[f].max() for f in DEAL_FEATURES), \
        "deal-closure flags must stay 0 on a dialog where the buyer accepts"
    print("  deal-closure stays 0 on the accepted dialog  OK")

    # seller echo fixture
    echo_dlg = [
        {"side": True, "text": "продам за 13000, торга нет"},
        {"side": False, "text": "за 13000 отдадите? да ок"},
    ]
    echo_X, _ = build_label_free_features(
        prepare_dialogs(pd.DataFrame([
            {"chat_id": "echo", "vertical": "Goods", "msgs": echo_dlg}]), vocab),
        resources)
    assert int(echo_X["seller_echo"].max()) == 1
    print(f"  seller echo on synthetic dialog -> {int(echo_X['seller_echo'].sum())}/"
          f"{len(echo_X)} candidates  OK")

    # provider OOF/full-fit and state round-trip on a small fixture
    small = train.head(120)
    small_batch = prepare_dialogs(small, vocab)
    targets = [str(t).strip() for t in small["target"]]
    y_cand = np.asarray([
        int(span.strip() == target) if target != NONE else 0
        for target, spans_d in zip(targets, _dialog_span_lists(small_batch))
        for span in spans_d
    ])
    y_dial = np.asarray([int(t != NONE) for t in targets])
    groups = np.asarray(small_batch.candidate_chats)
    splits = list(GroupKFold(n_splits=min(FOLDS, len(set(groups)))).split(
        np.arange(len(y_cand)), y_cand, groups))
    labels = {"candidate": y_cand, "dialog": y_dial}
    provider_states, active, _ = fit_full_providers(
        small_batch, resources, labels, encoder_available=False)
    assert set(provider_states) == {"context_score", "dialog_prior"}
    for key, state in provider_states.items():
        restored = pickle.loads(pickle.dumps(state))
        if key == "context_score":
            assert np.allclose(
                apply_context_fullfit(state, build_views(small_batch)["candidate_context"]),
                apply_context_fullfit(restored, build_views(small_batch)["candidate_context"]))
        else:
            assert np.allclose(
                apply_dialog_prior_fullfit(state, build_views(small_batch)["dialog_text"]),
                apply_dialog_prior_fullfit(restored, build_views(small_batch)["dialog_text"]))
    ctx_oof = context_score_oof(build_views(small_batch)["candidate_context"],
                                y_cand, splits)
    dlg_oof = dialog_prior_oof(build_views(small_batch)["dialog_text"], y_dial)
    X_oof, _, _ = build_oof_matrix(
        small_batch, resources, labels, splits, encoder_available=False)
    assert np.allclose(X_oof["context_score"].to_numpy(), ctx_oof)
    assert np.allclose(X_oof["dialog_prior"].to_numpy(),
                       np.repeat(dlg_oof, small_batch.dialog_sizes))
    X_eval, _, _ = build_eval_matrix(
        small_batch, resources, provider_states, encoder_available=False)
    small_views = build_views(small_batch)
    assert np.allclose(
        X_eval["context_score"].to_numpy(),
        apply_context_fullfit(provider_states["context_score"],
                              small_views["candidate_context"]))
    assert np.allclose(
        X_eval["dialog_prior"].to_numpy(),
        np.repeat(apply_dialog_prior_fullfit(
            provider_states["dialog_prior"], small_views["dialog_text"]),
            small_batch.dialog_sizes))
    pd.testing.assert_frame_equal(
        X_oof[[c for c in FEATURES]].reset_index(drop=True),
        X_eval[[c for c in FEATURES]].reset_index(drop=True))
    print(f"  providers: OOF/full-fit arrays match helpers and round-trip on "
          f"{small_batch.n_dialogs} dialogs  OK")

    # derived listwise fixture block, no labels, stage ordering and skip
    listwise_spec = BlockSpec(
        id="listwise_fixture", version=1, stage=4, provenance="derived",
        scope="candidate", produces=("listwise_fixture",),
        requires_columns=("context_score",),
        builder=lambda ctx: {"listwise_fixture": [
            float(x) * 2.0 for x in ctx.columns["context_score"]]})
    enc_spec = BlockSpec(
        id="encoder_listwise_fixture", version=1, stage=4, provenance="derived",
        scope="candidate", produces=("encoder_listwise_fixture",),
        requires_columns=(SCORE_COLUMN,),
        builder=lambda ctx: {"encoder_listwise_fixture": [
            float(x) for x in ctx.columns[SCORE_COLUMN]]})
    blocks_plus = DEFAULT_BLOCKS + (listwise_spec, enc_spec)
    ext = np.full(small_batch.n_candidates, 0.25)
    X_lw, active_lw, skipped_lw = build_oof_matrix(
        small_batch, resources, labels, splits, encoder_available=True,
        external_scores={SCORE_COLUMN: ext}, blocks=blocks_plus)
    assert active_columns(active_lw)[-2:] == ["listwise_fixture", "encoder_listwise_fixture"]
    assert np.allclose(X_lw["listwise_fixture"].to_numpy(),
                       X_lw["context_score"].to_numpy() * 2.0)
    active_c, _ = resolve_blocks(blocks_plus, encoder_available=False)
    cols_c = active_columns(active_c)
    assert "listwise_fixture" in cols_c and "encoder_listwise_fixture" not in cols_c
    assert "encoder_score" not in cols_c and SCORE_COLUMN not in cols_c
    assert len(cols_c) == 34  # 31 base + 2 fitted + 1 derived listwise
    print("  derived listwise fixture runs after Stage 3 and classic skips "
          "encoder-dependent blocks  OK")

    # external score alignment: missing, duplicate first-wins, extra, range
    join_dialogs = train.head(2)
    join_batch = prepare_dialogs(join_dialogs, vocab)
    keys = [(str(cid), mi, s, e) for cid, mi, s, e in join_batch.candidate_keys]
    n_first = join_batch.row_offsets[1] - join_batch.row_offsets[0]
    rows_clean = []
    for i, (cid, mi, s, e) in enumerate(keys):
        rows_clean.append({"chat_id": cid, "msg_index": mi, "span_start": s,
                           "span_end": e, "score": 0.93 if i < n_first else 0.04})
    # duplicate location keeps the first row
    rows = list(rows_clean)
    rows.insert(1, dict(rows[0], score=0.11))
    joined = align_external_scores(join_batch, rows, SCORE_COLUMN)
    assert len(joined) == join_batch.n_candidates
    assert joined[:n_first].min() > 0.9 and joined[n_first:].max() < 0.1
    try:
        align_external_scores(join_batch, rows_clean[1:], SCORE_COLUMN)
    except MissingScoreError as exc:
        assert str(join_batch.chats[0]) in str(exc) and "0" in str(exc)
    else:
        raise AssertionError("a missing score location must be refused")
    try:
        align_external_scores(join_batch, rows_clean + [
            {"chat_id": "extra-chat", "msg_index": 0, "span_start": 0,
             "span_end": 1, "score": 0.5}], SCORE_COLUMN)
    except RuntimeError as exc:
        assert "extra" in str(exc)
    else:
        raise AssertionError("an extra score row must be refused")
    try:
        align_external_scores(
            join_batch,
            [dict(rows_clean[0], score=1.2)] + rows_clean[1:],
            SCORE_COLUMN)
    except ValueError as exc:
        assert "out of [0, 1]" in str(exc)
    else:
        raise AssertionError("an out-of-range score must be refused")
    print(f"  external score alignment: {len(joined)} rows over "
          f"{join_batch.n_dialogs} dialogs, first-row and refusal checks  OK")
    print("features selfcheck OK")


def _dialog_span_lists(batch: DialogBatch):
    out = []
    for d in range(batch.n_dialogs):
        start, end = batch.row_offsets[d], batch.row_offsets[d + 1]
        out.append([c[0] for c in batch.candidates[start:end]])
    return out
