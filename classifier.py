"""Per-candidate price classifier (classic stack) for the Avito price task.

Stage 2 of the extraction pipeline: score every verbatim candidate produced
by candidate_recall.py as "is this the buyer's acceptable price", select one
answer per dialog, and apply a single global NONE threshold tuned on
out-of-fold train scores. See openspec/changes/classifier-classic-stack/
for the contract. The classifier-tfidf-stage2 change appends two
leakage-free TF-IDF feature columns (context_score, dialog_prior) to the
hand-crafted matrix; see openspec/changes/classifier-tfidf-stage2/.

Constraints honored (design.md): scikit-learn only, CPU only, every mined
statistic comes from train targets only, validation is evaluated exactly
once with the frozen threshold. No code or feature tables from the public
reference solutions are used; all vocabularies are hand-written from this
project's own EDA taxonomy or mined from train.
"""

import math
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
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

FEATURES = [
    "value_log10", "log_gap_prior", "in_prior_range", "is_phone",
    "is_word_only", "has_mult", "roundness", "n_digits",
    "offer_frame", "quantity_trap", "excl_discount", "excl_delivery",
    "excl_tradein", "interrogative", "seller_echo", "seller_reject",
    "seller_accept", "seller_counter", "value_rank_frac", "is_dialog_max",
    "log_scale_gap", "msg_pos_frac",
]

# stage-2 (classifier-tfidf-stage2) appended columns, design decisions 1-2
STAGE2_FEATURES = ["context_score", "dialog_prior"]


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


def context_score_fullfit(train_contexts: list, y_train: np.ndarray,
                          contexts: list) -> np.ndarray:
    """Scores for new contexts from a vectorizer+classifier fit on all train
    contexts only (val labels never enter)."""
    vec = _tfidf_vectorizer().fit(train_contexts)
    clf = _logreg(False).fit(vec.transform(train_contexts), y_train)
    return clf.predict_proba(vec.transform(contexts))[:, 1]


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


def dialog_prior_fullfit(train_texts: list, y_dialog: np.ndarray,
                         texts: list) -> np.ndarray:
    """Priors for new dialogs from a model fit on all train dialogs only."""
    vec = _tfidf_vectorizer().fit(train_texts)
    clf = _logreg(True).fit(vec.transform(train_texts), y_dialog)
    return clf.predict_proba(vec.transform(texts))[:, 1]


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


# ------------------------------------------------------- dialog structure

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


def dialog_features(msgs: list, cands: list, prior: float) -> list:
    """Feature dicts for one dialog's candidates (tasks 2.3 + 2.4).

    cands: list of (span, msg_index, span_start, span_end) from
    cr.dialog_candidates_pos. Dialog-level structure (seller echo/reaction,
    within-dialog rank, scale context) is computed once and shared.
    """
    n_msgs = len(msgs)
    texts = [(m.get("text", "") or "") for m in msgs]

    # normalized values of all candidates (for rank / scale context)
    cand_vals = []
    for span, mi, s, e in cands:
        after = texts[mi][e:e + 12] if mi < n_msgs else ""
        v, is_phone, _, _ = normalize_value(span, after)
        cand_vals.append(None if is_phone else v)

    numeric_vals = [v for v in cand_vals if v is not None]
    dialog_max = max(numeric_vals) if numeric_vals else None

    # prior gap uses the vertical median (train-mined) when available
    def prior_gap(v):
        if v is None or not prior or prior <= 0:
            return np.nan
        return math.log10(v) - math.log10(prior)

    feats = []
    for idx, (span, mi, s, e) in enumerate(cands):
        text = texts[mi]
        after = text[e:e + 12]
        v, is_phone, is_word, has_mult = normalize_value(span, after)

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

        # within-dialog value rank (0 = smallest; NaN value -> 0.5 neutral)
        if v is None:
            rank_frac = 0.5
            is_max = 0
        else:
            others = [x for k, x in enumerate(cand_vals) if k != idx and x is not None]
            below = sum(1 for x in others if x < v)
            rank_frac = below / len(others) if others else 0.5
            is_max = int(dialog_max is not None and _value_matches(v, dialog_max))

        # scale context: gap to the dialog's largest candidate number, so a
        # bare '62' in a 60000-frame dialog is not dismissed
        if v is None or dialog_max is None or dialog_max <= 0 or v <= 0:
            scale_gap = np.nan
        else:
            scale_gap = math.log10(v) - math.log10(dialog_max)

        n_digits = len(re.sub(r"\D", "", span))
        feats.append({
            "value_log10": math.log10(v) if v else np.nan,
            "log_gap_prior": prior_gap(v),
            "in_prior_range": int(
                v is not None and prior and prior > 0 and 0.1 * prior <= v <= 10 * prior
            ),
            "is_phone": int(is_phone),
            "is_word_only": int(is_word),
            "has_mult": int(has_mult),
            "roundness": roundness(v),
            "n_digits": n_digits,
            **frame_features(text, s, e),
            "seller_echo": echo,
            "seller_reject": reject,
            "seller_accept": accept,
            "seller_counter": counter,
            "value_rank_frac": rank_frac,
            "is_dialog_max": is_max,
            "log_scale_gap": scale_gap,
            "msg_pos_frac": mi / (n_msgs - 1) if n_msgs > 1 else 0.0,
        })
    return feats


def _buyer_digit_values(text: str) -> list:
    vals = []
    for m in cr.RUN.finditer(text):
        v, is_phone, _, _ = normalize_value(m.group(0).strip())
        if v is not None and not is_phone:
            vals.append(v)
    return vals


# ------------------------------------------------------- dataset assembly

def build_dataset(df: pd.DataFrame, word_pattern, tail_pattern, priors: dict):
    """Rectangular per-candidate feature matrix + labels for one split.

    Label: candidate text equals the dialog target verbatim; every candidate
    of a NONE dialog is negative. Rows are contiguous per dialog, in dialog
    order. Returns (X DataFrame, y array, chat_ids, spans).
    """
    X, y, chats, spans = [], [], [], []
    for row in df.itertuples():
        target = str(row.target).strip()
        cands = cr.dialog_candidates_pos(row.msgs, word_pattern, tail_pattern)
        prior = priors.get(row.vertical)
        feats = dialog_features(row.msgs, cands, prior)
        for (span, _, _, _), f in zip(cands, feats):
            X.append(f)
            y.append(int(span.strip() == target) if target != NONE else 0)
            chats.append(row.chat_id)
            spans.append(span)
    return pd.DataFrame(X, columns=FEATURES), np.array(y), chats, spans


def build_contexts(df: pd.DataFrame, word_pattern, tail_pattern):
    """TF-IDF inputs for one split, row-aligned with build_dataset: a flat
    per-candidate context list in the same iteration order, one concatenated
    dialog text per dialog row, and the per-dialog candidate counts.
    Returns (contexts, dialog_texts, dialog_sizes)."""
    contexts, dialog_texts, dialog_sizes = [], [], []
    for row in df.itertuples():
        cands = cr.dialog_candidates_pos(row.msgs, word_pattern, tail_pattern)
        for span, mi, s, e in cands:
            text = row.msgs[mi].get("text", "") or ""
            contexts.append(candidate_context(text, s, e))
        dialog_texts.append(dialog_text(row.msgs))
        dialog_sizes.append(len(cands))
    return contexts, dialog_texts, dialog_sizes


def group_runs(chats: list, scores: list, spans: list) -> dict:
    """chat_id -> [(score, span), ...] exploiting build_dataset's
    contiguous-per-dialog row order."""
    out: dict = {}
    start = 0
    for i in range(1, len(chats) + 1):
        if i == len(chats) or chats[i] != chats[start]:
            out[chats[start]] = [(float(scores[j]), spans[j])
                                 for j in range(start, i)]
            start = i
    return out


# ------------------------------------------------------------ metric & loop

def macro_f1_by_vertical(rows: list) -> tuple:
    """Per-vertical F1 (exact string match, NONE as a class) + macro mean.

    rows: (vertical, gold, pred). Label set per vertical = {NONE} plus the
    gold targets seen there; a prediction outside the set counts as a miss
    for its gold dialog and raises no false positive.
    """
    f1s = {}
    for v in VERTICALS:
        sub = [(g, p) for vv, g, p in rows if vv == v]
        labels = {NONE} | {g for g, _ in sub if g != NONE}
        vals = []
        for lab in labels:
            tp = sum(1 for g, p in sub if g == lab and p == lab)
            fp = sum(1 for g, p in sub if g != lab and p == lab)
            fn = sum(1 for g, p in sub if g == lab and p != lab)
            denom = 2 * tp + fp + fn
            vals.append(2 * tp / denom if denom else 0.0)
        f1s[v] = float(np.mean(vals)) if vals else 0.0
    macro = float(np.mean([f1s[v] for v in VERTICALS]))
    return f1s, macro


def pick_answers(dialog_scores: dict, thr: float) -> dict:
    """dialog_scores: chat_id -> list of (score, span). Answer = verbatim
    span of the highest-scoring candidate when it exceeds thr, else NONE."""
    out = {}
    for chat, pairs in dialog_scores.items():
        if not pairs:
            out[chat] = NONE
            continue
        score, span = max(pairs)
        out[chat] = span if score > thr else NONE
    return out


def threshold_search(dialog_scores: dict, gold: dict, verticals: dict) -> tuple:
    """One global threshold on OOF train scores maximizing train macro-F1
    (task 3.2). Candidate thresholds are midpoints of observed per-dialog
    best scores plus the all-NONE and all-pass extremes.

    Implemented as a descending sweep: as the threshold drops, dialogs 'pass'
    one by one and only the passing counts of the affected label change, so
    each candidate threshold costs O(1) updates + O(labels) F1 evaluation.
    """
    best = {}
    for chat, pairs in dialog_scores.items():
        if pairs:
            s, span = max(pairs)
            best[chat] = (s, span)
    if not best:
        return 0.5, 0.0

    labels_by_v = {v: {NONE} | {gold[c] for c in gold
                              if verticals[c] == v and gold[c] != NONE}
                   for v in VERTICALS}
    total_gold: dict = {}
    total_none = {v: 0 for v in VERTICALS}
    dialogs_v = {v: 0 for v in VERTICALS}
    for c, g in gold.items():
        v = verticals[c]
        dialogs_v[v] += 1
        if g == NONE:
            total_none[v] += 1
        else:
            total_gold[(v, g)] = total_gold.get((v, g), 0) + 1

    events = sorted(best.items(), key=lambda kv: -kv[1][0])
    scores_sorted = [s for _, (s, _) in events]
    cands = [scores_sorted[0] + 1e-9]
    cands += [(a + b) / 2 for a, b in zip(scores_sorted, scores_sorted[1:])]
    cands.append(scores_sorted[-1] - 1e-9)

    pc: dict = {}          # (v, span): passed and correct
    pw: dict = {}          # (v, span): passed and wrong (span in label set)
    pn_pass = {v: 0 for v in VERTICALS}   # NONE-gold dialogs that passed
    pnw_pass = {v: 0 for v in VERTICALS}  # priced-gold dialogs that passed
    pos = 0
    n = len(events)
    best_thr, best_f1 = cands[0], -1.0

    for thr in cands:
        while pos < n and events[pos][1][0] > thr:
            chat, (_s, span) = events[pos]
            pos += 1
            v = verticals[chat]
            if gold[chat] == NONE:
                pn_pass[v] += 1
            else:
                pnw_pass[v] += 1
            if span in labels_by_v[v]:
                if gold[chat] == span:
                    pc[(v, span)] = pc.get((v, span), 0) + 1
                else:
                    pw[(v, span)] = pw.get((v, span), 0) + 1
        f1s = []
        for v in VERTICALS:
            vals = []
            for lab in labels_by_v[v]:
                if lab == NONE:
                    tp = total_none[v] - pn_pass[v]
                    fp = (dialogs_v[v] - total_none[v]) - pnw_pass[v]
                    fn = pn_pass[v]
                else:
                    tp = pc.get((v, lab), 0)
                    fp = pw.get((v, lab), 0)
                    fn = total_gold.get((v, lab), 0) - tp
                denom = 2 * tp + fp + fn
                vals.append(2 * tp / denom if denom else 0.0)
            f1s.append(float(np.mean(vals)) if vals else 0.0)
        macro = float(np.mean(f1s))
        if macro > best_f1:
            best_thr, best_f1 = thr, macro
    return best_thr, best_f1


# ------------------------------------------------------------------- entry

def selfcheck() -> None:
    """Spot checks for tasks 2.1, 2.2, 2.3 and 2.4."""
    print("== selfcheck ==")
    # task 2.1: numeric normalization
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
        v, phone, _, _ = normalize_value(span, after)
        ok = v is not None and abs(v - expected) < 1e-6
        print(f"  normalize_value({span!r}, {after!r}) -> {v}  {'OK' if ok else 'FAIL'}")
        assert ok, f"numeric spot check failed for {span!r}"
    v, phone, _, _ = normalize_value("89261234567")
    print(f"  normalize_value('89261234567') -> phone={phone}  {'OK' if phone else 'FAIL'}")
    assert phone and v is None, "phone guard must flag 7+ digit 8/7/+ runs"
    v, _, word, _ = normalize_value("полтинник")
    assert v is None and word, "word-only spans must yield no numeric value"

    # task 2.2: lexical frames on real misses.csv excerpts and priced targets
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
        print(f"  frame {flag} on {text!r} -> {got[flag]}  {'OK' if got[flag] else 'FAIL'}")
        assert got[flag], f"frame {flag} did not fire on {text!r}"
    # representative misses.csv excerpts: each taxonomy pattern must fire
    # its frame on at least one real miss excerpt's digit span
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

    # task 2.3: vertical priors mined from train only. design.md expected
    # 'Realty in the millions, Goods in the hundreds', but the verified train
    # medians are: Realty 23k (bimodal - rent band ~15-30k, sale band >= 1M
    # from p75 on) and Goods 2k. The assertions check the verified profile:
    # Realty clearly above Goods and Goods below the 1e5 magnitude band.
    train = cr.load_split("train")
    priors = mine_vertical_priors(train)
    print(f"  vertical priors (train-only medians): "
          + ", ".join(f"{v}={p:,.0f}" if p else f"{v}=n/a" for v, p in priors.items()))
    assert priors["Realty"] and priors["Realty"] > priors["Goods"] >= 0, \
        "Realty median must sit above the Goods median"
    assert priors["Realty"] >= 1e4, "Realty rent band must be at least tens of thousands"
    assert priors["Goods"] < 1e5, "Goods median must stay below the 1e5 band"

    # priced targets: the numeric ones must mostly normalize (frames were
    # spot-checked on misses.csv excerpts above; this covers priced targets)
    priced = train.loc[train.target != "NONE", "target"].astype(str).str.strip()
    numeric = [t for t in priced if re.search(r"\d", t)]
    parsed = sum(1 for t in numeric if normalize_value(t)[0] is not None)
    print(f"  priced numeric targets parseable: {parsed}/{len(numeric)}")
    assert parsed / len(numeric) > 0.9, "too many priced targets unparseable"

    # task 2.4: seller echo fires when the seller states the number first
    msgs = [
        {"side": True, "text": "продам за 13000, торга нет"},
        {"side": False, "text": "за 13000 отдадите? да ок"},
    ]
    wp = cr.build_word_pattern(cr.mine_word_vocab(train))
    tp = cr.build_tail_pattern(cr.mine_word_vocab(train))
    cands = cr.dialog_candidates_pos(msgs, wp, tp)
    feats = dialog_features(msgs, cands, priors["Goods"])
    echo_feats = [f for f in feats if f["seller_echo"] == 1]
    print(f"  seller echo on synthetic dialog -> {len(echo_feats)}/{len(cands)} candidates")
    assert echo_feats, "seller echo must fire when the seller states the number first"

    # task 3.2 (tfidf-stage2): context window slicing
    text = "аб" * 300
    ctx = candidate_context(text, 295, 300)
    assert ctx == text[295 - CONTEXT_WINDOW: 300 + CONTEXT_WINDOW], "window slicing"
    assert candidate_context("12345", 1, 3) == "12345", "window must clamp at edges"

    # task 3.2 (tfidf-stage2): build_contexts stays row-aligned with
    # build_dataset (same dialogs, same candidate order, same counts)
    sub = train.head(20)
    contexts_sub, dtexts_sub, sizes_sub = build_contexts(sub, wp, tp)
    X_sub, _, chats_sub, spans_sub = build_dataset(sub, wp, tp, priors)
    assert len(contexts_sub) == len(X_sub) == sum(sizes_sub)
    assert len(dtexts_sub) == len(sub)
    # dialog prior broadcast covers every candidate row
    priors_bcast = np.repeat(np.full(len(sub), 0.5), sizes_sub)
    assert len(priors_bcast) == len(X_sub)
    print(f"  build_contexts aligned on {len(sub)} dialogs / {len(X_sub)} candidates  OK")
    print("selfcheck OK")


def main(train_only: bool = False) -> None:
    for bad in ("lightgbm", "xgboost", "catboost"):
        assert bad not in sys.modules, f"{bad} must not be imported (task 4.1)"

    selfcheck()

    train = cr.load_split("train")
    val = cr.load_split("val")
    vocab = cr.mine_word_vocab(train)
    wp = cr.build_word_pattern(vocab)
    tp = cr.build_tail_pattern(vocab)

    # priors from train targets only; val labels never enter this step
    priors = mine_vertical_priors(train)

    X_train, y_train, train_chats, train_spans = build_dataset(train, wp, tp, priors)
    print(f"\n[train] candidates={len(X_train)} positives={int(y_train.sum())} "
          f"dialogs={train.chat_id.nunique()}")

    # stage-2 TF-IDF inputs, row-aligned with build_dataset (task 1.1)
    contexts_train, dialog_texts_train, dialog_sizes = build_contexts(train, wp, tp)
    assert len(contexts_train) == len(X_train) and sum(dialog_sizes) == len(contexts_train)
    assert len(dialog_texts_train) == len(train)

    # task 2.1: context scorer, OOF via GroupKFold(5) on chat_id (splits are
    # shared with the GBM loop below so no chat straddles a fold boundary)
    groups = np.array([c for c in train_chats])
    splits = list(GroupKFold(n_splits=FOLDS).split(np.arange(len(X_train)), y_train, groups))
    ctx_oof = context_score_oof(contexts_train, y_train, splits)
    assert ctx_oof.min() >= 0.0 and ctx_oof.max() <= 1.0
    for tr, te in splits:
        assert not (set(groups[tr]) & set(groups[te])), "chat leaked across folds"

    # task 2.2: dialog price prior, OOF via KFold(5) over dialogs
    y_dialog = np.array([int(str(row.target).strip() != NONE) for row in train.itertuples()])
    dlg_oof = dialog_prior_oof(dialog_texts_train, y_dialog)
    assert len(dlg_oof) == len(dialog_texts_train)
    assert dlg_oof.min() >= 0.0 and dlg_oof.max() <= 1.0

    # task 3.1: two extra columns on the feature matrix (OOF values)
    X_train = add_stage2(X_train, ctx_oof, dlg_oof, dialog_sizes)
    assert X_train.shape[1] == len(FEATURES) + len(STAGE2_FEATURES)

    # task 3.1: GroupKFold(5) by chat_id -> OOF scores on the augmented matrix
    oof = np.zeros(len(X_train))
    for k, (tr, te) in enumerate(splits):
        assert not (set(groups[tr]) & set(groups[te])), "chat leaked across folds"
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                               random_state=42)
        model.fit(X_train.iloc[tr], y_train[tr])
        oof[te] = model.predict_proba(X_train.iloc[te])[:, 1]
    assert oof.min() >= 0.0 and oof.max() <= 1.0, "OOF scores must lie in [0, 1]"
    print(f"[train] OOF scores in [{oof.min():.4f}, {oof.max():.4f}] "
          f"({len(set(groups))} groups, no fold overlap)")

    # group OOF candidate scores into per-dialog score lists
    dialog_scores = group_runs(train_chats, oof, train_spans)
    gold = {row.chat_id: str(row.target).strip() for row in train.itertuples()}
    verticals = {row.chat_id: row.vertical for row in train.itertuples()}

    # task 3.2: one global threshold on OOF train scores
    thr, train_macro = threshold_search(dialog_scores, gold, verticals)
    print(f"[train] selected global NONE threshold = {thr:.6f} "
          f"(OOF train macro-F1 = {train_macro:.4f})")

    if train_only:
        # development mode: OOF train signal only, val is NOT evaluated
        print("[train-only] val evaluation skipped (protocol: once, final run)")
        return

    # refit on all train, then evaluate val EXACTLY ONCE (task 4.1)
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           random_state=42)
    final.fit(X_train, y_train)
    X_val, y_val, val_chats, val_spans = build_dataset(val, wp, tp, priors)
    contexts_val, dialog_texts_val, val_sizes = build_contexts(val, wp, tp)
    assert len(contexts_val) == len(X_val) and sum(val_sizes) == len(contexts_val)
    # stage-2 columns from train-fitted helpers only (tasks 2.1 + 2.2)
    ctx_val = context_score_fullfit(contexts_train, y_train, contexts_val)
    dlg_val = dialog_prior_fullfit(dialog_texts_train, y_dialog, dialog_texts_val)
    X_val = add_stage2(X_val, ctx_val, dlg_val, val_sizes)
    assert X_val.shape[1] == X_train.shape[1]
    val_scores = final.predict_proba(X_val)[:, 1]
    assert val_scores.min() >= 0.0 and val_scores.max() <= 1.0
    # dialogs with no candidates start as empty lists -> answer NONE
    val_dialogs = {c: [] for c in val.chat_id}
    val_dialogs.update(group_runs(val_chats, val_scores, val_spans))

    answers = pick_answers(val_dialogs, thr)
    rows = []
    for row in val.itertuples():
        rows.append((row.vertical, str(row.target).strip(), answers[row.chat_id]))
    f1s, macro = macro_f1_by_vertical(rows)

    print(f"\n[val] evaluated once with frozen threshold {thr:.6f}")
    for v in VERTICALS:
        print(f"  {v:<9} F1 = {f1s[v]:.4f}")
    print(f"  macro-F1 = {macro:.4f}")
    print(f"  (baseline 0.383; public reference without BERT 0.817)")


if __name__ == "__main__":
    main(train_only="--train-only" in sys.argv)