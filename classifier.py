"""Per-candidate price classifier (classic stack) for the Avito price task.

Stage 2 of the extraction pipeline: score every verbatim candidate produced
by candidate_recall.py as "is this the buyer's acceptable price", select one
answer per dialog, and apply a single global NONE threshold tuned on
out-of-fold train scores. See openspec/changes/classifier-classic-stack/
for the contract. The classifier-tfidf-stage2 change appends two
leakage-free TF-IDF feature columns (context_score, dialog_prior) to the
hand-crafted matrix; see openspec/changes/classifier-tfidf-stage2/. The
classifier-deal-closure change appends seven negotiation-outcome columns
and reconciles same-value surface variants at answer selection; see
openspec/changes/classifier-deal-closure/. The
classifier-cross-candidate-features change appends two label-free columns,
the buyer's last numeric turn and the verbatim span length; see
openspec/changes/classifier-cross-candidate-features/. The
classifier-official-metric change makes the task's own metric the objective
and the headline; see openspec/changes/classifier-official-metric/.

Metric contract: the official Stepik metric is F1 = 2*C/(P+T) per vertical
(P = dialogs answered with a price, T = dialogs whose gold target is a price,
C = exact string matches), and its equal-weight macro over the four verticals
is the headline. It is the only objective of the threshold search and it is
what MLflow logs under the plain metric names. The per-label F1 average is a
diagnostic only: it is printed and logged under explicit `*_label_*` names,
and it never selects the threshold. The two are never mixed in one comparison.

Constraints honored (design.md): scikit-learn only, CPU only, every mined
statistic comes from train targets only, validation is evaluated exactly
once with the frozen threshold. No code or feature tables from the public
reference solutions are used; all vocabularies are hand-written from this
project's own EDA taxonomy or mined from train.
"""

import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import joblib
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

# deal-closure (classifier-deal-closure) appended columns, design decision 1
DEAL_FEATURES = ["value_in_question", "dimension_adjacent", "time_slot",
                 "model_number", "no_buyer_ack", "ends_in_hesitation",
                 "third_party_quote"]

# cross-candidate (classifier-cross-candidate-features) appended columns:
# the buyer's last numeric turn and the verbatim span length. Both are
# label-free and computed from the candidate list and the span text.
CROSS_CANDIDATE_FEATURES = ["is_last_price_turn", "surface_len"]

# The deal-closure and cross-candidate columns are part of the hand-crafted
# matrix built by dialog_features (22 base names -> 29 -> 31).
FEATURES = FEATURES + DEAL_FEATURES + CROSS_CANDIDATE_FEATURES


# --------------------------------------------- surface-style preference (2.1)

# Surface-style patterns over target strings (classifier-deal-closure design
# decision 3). Counts are mined from train targets only and drive the tie
# reconciliation inside answer selection; they never rewrite a numeric value.
STYLE_PATTERNS = [
    # spaced vs glued unit abbreviations ('500 тыс' vs '500тыс')
    ("spaced_unit", re.compile(r"\d\s+(?:тыс|тысяч|тысящ|тыща|млн|млрд|руб|р|к|т)\b")),
    ("glued_unit", re.compile(r"\d(?:тыс|тысяч|тысящ|тыща|млн|млрд|руб|р|к|т)\b")),
    # dotted vs plain digit grouping ('380.000' vs '380000')
    ("dotted_grouping", re.compile(r"\d{1,3}(?:\.\d{3})+")),
    ("plain_grouping", re.compile(r"(?<![\d.])\d{4,}(?![\d.])")),
    # a dot trailing the digits ('2.350.'), a decimal comma ('12,5')
    ("trailing_dot", re.compile(r"\d\.(?=\s|$)")),
    ("decimal_comma", re.compile(r"\d+,\d+")),
    # word written before the number ('тысяч 5')
    ("reversed_word_number",
     re.compile(r"(?<![\d.])(?:тысяч|тыс|тыщ|млн|млрд|рубл|руб|р)\s+\d")),
    # trailing currency ('1000 руб', '25000р', '5000\u20bd')
    ("currency_suffix", re.compile(r"\d\s*(?:руб|рубл|р\.|₽|\$|€|доллар|евро)")),
]


def mine_style_preference(train_df: pd.DataFrame) -> dict:
    """Pattern counts over priced train targets only (task 2.1 leak constraint):
    style name -> how many train targets show that surface style."""
    counts = {name: 0 for name, _ in STYLE_PATTERNS}
    for row in train_df.itertuples():
        if row.target == NONE:
            continue
        text = str(row.target).strip()
        for name, pat in STYLE_PATTERNS:
            if pat.search(text):
                counts[name] += 1
    return counts


def style_strength(span: str, pref: dict) -> int:
    """Total mined train count of the styles this surface form matches; 0 when
    it matches no counted pattern, so a counted form beats an uncounted one."""
    return sum(pref.get(name, 0) for name, pat in STYLE_PATTERNS if pat.search(span))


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


def fit_final_gbm(X: pd.DataFrame, y: np.ndarray) -> HistGradientBoostingClassifier:
    """The shipped final GBM configuration, fit on full train."""
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           random_state=42)
    final.fit(X, y)
    return final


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


# ------------------------------------------------- encoder score-table join

# Encoder score-table integration: the default scoring path joins the
# fine-tuned encoder's per-candidate scores from a plain CSV written by
# `bert_span_scorer.py`. This module keeps importing nothing from torch or
# transformers; `--classic` is the explicit 33-column fallback.
BERT_SCORES_FLAG = "--bert-scores"
BERT_VAL_SCORES_FLAG = "--bert-val-scores"
BERT_MODEL_FLAG = "--bert-model"
SAVE_ARTIFACTS_FLAG = "--save-artifacts"
CLASSIC_FLAG = "--classic"
MLFLOW_FLAG = "--mlflow"
TRAIN_ONLY_FLAG = "--train-only"
SKIP_SELFCHECK_FLAG = "--skip-selfcheck"
DEFAULT_BERT_SCORES = os.path.join("scores", "tiny2_oof_train.csv")
SCORE_COLUMN = "encoder_score"
BUNDLE_SCHEMA = "price-prediction-bundle-v1"
BUNDLE_MANIFEST = "manifest.json"
BUNDLE_CLASSIFIER = "classifier.joblib"
BUNDLE_ENCODER = "encoder.pt"
KNOWN_ENCODERS = ("tiny2", "modernbert")


class MissingScoreError(RuntimeError):
    """A generated candidate has no record in the score table."""


def load_score_table(path: str) -> pd.DataFrame:
    """Read one score table and check the columns the join needs."""
    table = pd.read_csv(path)
    need = {"chat_id", "msg_index", "span_start", "span_end", "score", "fold",
            "encoder"}
    missing = need - set(table.columns)
    assert not missing, f"{path} is missing column(s) {sorted(missing)}"
    return table


def check_val_table_encoder(table: pd.DataFrame, path: str,
                            encoder_name: str) -> None:
    """Refuse a val table whose encoder differs from the train table's."""
    values = table["encoder"].dropna().astype(str)
    found = sorted(set(values))
    if len(values) != len(table) or found != [encoder_name]:
        raise AssertionError(
            f"val score table {path} carries encoder(s) {found}, expected "
            f"{encoder_name!r} from the train table")


def dialog_fold_map(chat_ids, n_splits: int = FOLDS) -> dict:
    """chat_id -> fold index over the unique ids in the order they appear.

    Same construction as the one the scorer exports with, so a table produced by
    a different fold set fails the equality assertion instead of silently mixing
    scores from models that saw the dialog (design decision 5).
    """
    uniq = list(dict.fromkeys(str(c) for c in chat_ids))
    idx = np.arange(len(uniq))
    splitter = GroupKFold(n_splits=min(n_splits, len(uniq)))
    out: dict = {}
    for fold, (_, test) in enumerate(splitter.split(idx, groups=np.array(uniq))):
        for i in test:
            out[uniq[i]] = fold
    return out


def join_scores(df: pd.DataFrame, word_pattern, tail_pattern,
                table: pd.DataFrame) -> np.ndarray:
    """One score per generated candidate, row-aligned with `build_dataset`.

    Rows are looked up by candidate location, not by position, so a table written
    in a different order still joins correctly. A candidate with no record stops
    the run naming its location rather than being imputed.
    """
    index = {(int(r.chat_id), int(r.msg_index), int(r.span_start), int(r.span_end)):
             float(r.score) for r in table.itertuples()}
    scores: list[float] = []
    for row in df.itertuples():
        for span, msg_index, start, end in cr.dialog_candidates_pos(
                row.msgs, word_pattern, tail_pattern):
            key = (int(row.chat_id), int(msg_index), int(start), int(end))
            if key not in index:
                raise MissingScoreError(
                    f"no score-table record for chat_id {row.chat_id} at message "
                    f"{msg_index}, offsets {start}-{end} (span {span!r}); the "
                    f"table is stale or was written for another split")
            scores.append(index[key])
    return np.asarray(scores, dtype=float)


def add_encoder_score(X: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Append the joined per-candidate column, keeping rows aligned with y."""
    return pd.concat([X.reset_index(drop=True),
                      pd.DataFrame({SCORE_COLUMN: np.asarray(scores, dtype=float)})],
                     axis=1)


_VALUE_FLAGS = (BERT_SCORES_FLAG, BERT_VAL_SCORES_FLAG, BERT_MODEL_FLAG,
                SAVE_ARTIFACTS_FLAG)
_BOOL_FLAGS = (CLASSIC_FLAG, MLFLOW_FLAG, TRAIN_ONLY_FLAG, SKIP_SELFCHECK_FLAG)
_REMOVED_FLAGS = {"--scores": BERT_SCORES_FLAG,
                  "--val-scores": BERT_VAL_SCORES_FLAG,
                  "--encoder-model": BERT_MODEL_FLAG}


def parse_cli(argv):
    """Parse the classifier flags with a strict allowlist (unknown flags fail)."""
    opts = {f: None for f in _VALUE_FLAGS}
    opts.update({f: False for f in _BOOL_FLAGS})
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _REMOVED_FLAGS:
            raise SystemExit(
                f"unknown option {tok}: removed; use {_REMOVED_FLAGS[tok]} instead")
        if tok in _VALUE_FLAGS:
            if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
                raise SystemExit(f"{tok} requires a value")
            if opts[tok] is not None:
                raise SystemExit(f"{tok} given more than once")
            opts[tok] = argv[i + 1]
            i += 2
            continue
        if tok in _BOOL_FLAGS:
            opts[tok] = True
            i += 1
            continue
        if tok.startswith("--"):
            raise SystemExit(f"unknown option {tok}")
        raise SystemExit(f"unexpected argument {tok}")
    return opts


def _missing_score_table_message(path, split, encoder_name=None):
    if split == "train":
        cmd_name = "tiny2" if path == DEFAULT_BERT_SCORES else "<encoder>"
        return (f"encoder score table not found at {path}. Generate it with: "
                f"python bert_span_scorer.py --oof {cmd_name} --out {path}, "
                f"or pass --classic for the 33-column fallback.")
    return (f"encoder validation score table not found at {path}. Generate it with: "
            f"python bert_span_scorer.py --val {encoder_name or '<encoder>'} "
            f"--out {path}.")


def _read_table_encoder(path):
    try:
        meta = pd.read_csv(path, usecols=["encoder"])
    except Exception as exc:
        raise SystemExit(f"cannot read score table {path}: {exc}") from exc
    encs = sorted({str(x) for x in meta["encoder"].dropna()})
    if len(encs) != 1:
        raise SystemExit(
            f"score table {path} must carry exactly one encoder, got {encs}")
    if encs[0] not in KNOWN_ENCODERS:
        raise SystemExit(
            f"unknown encoder {encs[0]!r} in {path}; "
            f"expected one of {list(KNOWN_ENCODERS)}")
    return encs[0]


def resolve_scoring_config(opts, train_only):
    """Resolve encoder inputs and reject conflicting or inert flags early."""
    save_dir = opts.get(SAVE_ARTIFACTS_FLAG)
    bert_flags = [f for f in (BERT_SCORES_FLAG, BERT_VAL_SCORES_FLAG, BERT_MODEL_FLAG)
                  if opts.get(f) is not None]
    if opts.get(CLASSIC_FLAG):
        conflicts = list(bert_flags)
        if save_dir is not None:
            conflicts.append(SAVE_ARTIFACTS_FLAG)
        if conflicts:
            raise SystemExit(f"{CLASSIC_FLAG} conflicts with {', '.join(conflicts)}")
        return {"classic": True, "scores_path": None, "val_scores_path": None,
                "encoder_name": None, "encoder_model_path": None, "save_dir": None}
    if save_dir is not None and not train_only:
        raise SystemExit(f"{SAVE_ARTIFACTS_FLAG} is supported only with --train-only")
    if opts.get(BERT_MODEL_FLAG) is not None and save_dir is None:
        raise SystemExit(f"{BERT_MODEL_FLAG} requires {SAVE_ARTIFACTS_FLAG}")
    if opts.get(BERT_VAL_SCORES_FLAG) is not None and train_only:
        raise SystemExit(f"{BERT_VAL_SCORES_FLAG} is not used with {TRAIN_ONLY_FLAG}")

    scores_path = opts.get(BERT_SCORES_FLAG) or DEFAULT_BERT_SCORES
    if not os.path.isfile(scores_path):
        raise SystemExit(_missing_score_table_message(scores_path, "train"))
    encoder_name = _read_table_encoder(scores_path)

    val_scores_path = None
    if not train_only:
        val_scores_path = opts.get(BERT_VAL_SCORES_FLAG) or os.path.join(
            os.path.dirname(os.path.abspath(scores_path)),
            f"{encoder_name}_val.csv")
        if not os.path.isfile(val_scores_path):
            raise SystemExit(
                _missing_score_table_message(val_scores_path, "val", encoder_name))

    encoder_model_path = None
    if save_dir is not None:
        encoder_model_path = opts.get(BERT_MODEL_FLAG) or os.path.join(
            "models", f"{encoder_name}_fulltrain.pt")
        if not os.path.isfile(encoder_model_path):
            raise SystemExit(f"encoder checkpoint not found at {encoder_model_path}")

    return {"classic": False, "scores_path": scores_path,
            "val_scores_path": val_scores_path, "encoder_name": encoder_name,
            "encoder_model_path": encoder_model_path, "save_dir": save_dir}


def _pkg_version(name: str):
    """Installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def save_artifact_bundle(out_dir: str, *, model, context_model: dict,
                         dialog_model: dict, priors: dict, style_pref: dict,
                         vocab: list, feature_names: list, threshold: float,
                         encoder_name: str, encoder_model_path: str) -> dict:
    """Write a self-contained prediction bundle atomically.

    All inputs are validated before the target directory is touched, so a
    missing or invalid input cannot leave a partial bundle behind.
    """
    if not str(out_dir).strip():
        raise ValueError("artifact output directory must be non-empty")
    if encoder_name not in KNOWN_ENCODERS:
        raise ValueError(
            f"unknown encoder {encoder_name!r}; expected one of {list(KNOWN_ENCODERS)}")
    if not os.path.isfile(encoder_model_path):
        raise FileNotFoundError(
            f"encoder checkpoint not found at {encoder_model_path}")
    expected = list(FEATURES) + list(STAGE2_FEATURES) + [SCORE_COLUMN]
    if list(feature_names) != expected:
        raise ValueError(
            f"feature order mismatch: expected {expected}, got {list(feature_names)}")
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("candidate vocabulary must be a non-empty list")

    bundle = {
        "gbm": model,
        "context_model": context_model,
        "dialog_model": dialog_model,
        "priors": priors,
        "style_pref": style_pref,
        "vocab": list(vocab),
        "feature_names": list(feature_names),
        "threshold": threshold,
    }
    manifest = {
        "schema_version": BUNDLE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(feature_names),
        "threshold": threshold,
        "encoder": {"name": encoder_name, "model_file": BUNDLE_ENCODER},
        "vocabulary": list(vocab),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": _pkg_version("scikit-learn"),
            "joblib": joblib.__version__,
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
        },
    }

    out_dir = os.path.abspath(out_dir)
    parent = os.path.dirname(out_dir) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".artifacts-", dir=parent)
    try:
        joblib.dump(bundle, os.path.join(tmp, BUNDLE_CLASSIFIER))
        shutil.copyfile(encoder_model_path, os.path.join(tmp, BUNDLE_ENCODER))
        with open(os.path.join(tmp, BUNDLE_MANIFEST), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        if os.path.isdir(out_dir) and not os.path.islink(out_dir):
            shutil.rmtree(out_dir)
        elif os.path.exists(out_dir) or os.path.islink(out_dir):
            os.remove(out_dir)
        os.replace(tmp, out_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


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


# --------------------------------------------------------- mlflow tracking

# Optional integration (classifier-deal-closure follow-up): `--mlflow` on the
# command line records one run per `python classifier.py` execution in the
# machine's tracking store. mlflow is imported lazily and only when the flag
# is passed, so classifier.py keeps its sklearn-only runtime and the
# no-lightgbm/xgboost/catboost assertion still passes on machines without it.
MLFLOW_EXPERIMENT = "avito-price-classifier"


def _run_params(stage: str, n_features: int, encoder_name, train_split: str,
                eval_split: str) -> dict:
    """MLflow params shared by the train-only and train+val paths."""
    return {"stage": stage, "n_features": n_features, "folds": FOLDS,
            "gbm_max_iter": 300, "gbm_learning_rate": 0.06,
            "gbm_random_state": 42, "reconciliation": "narrow",
            "train_split": train_split, "eval_split": eval_split,
            "encoder_score": encoder_name or "none",
            "source_change": "classifier-deal-closure"}


def _mlflow_creds() -> dict:
    """Tracking URI + basic-auth for this machine's MLflow store.

    Precedence: environment variables first, then the mlflow MCP server block in
    ~/.config/mcp/mcp.json (pi's own config, which is where the token lives).
    Nothing is written into the repo or git history."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    user = os.environ.get("MLFLOW_TRACKING_USERNAME")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if uri and user and password:
        return {"uri": uri, "user": user, "password": password}
    try:
        cfg = json.load(open(os.path.expanduser("~/.config/mcp/mcp.json")))
        env = (cfg.get("mcpServers") or {}).get("mlflow", {}).get("env", {})
    except Exception:
        env = {}
    return {"uri": env.get("MLFLOW_TRACKING_URI", uri or ""),
            "user": env.get("MLFLOW_TRACKING_USERNAME", user or ""),
            "password": env.get("MLFLOW_TRACKING_PASSWORD", password or "")}


def _log_mlflow_run(params: dict, metrics: dict, tags: dict, summary: str) -> bool:
    """Log one classifier run if `--mlflow` was passed and mlflow is importable.

    Returns True when a run was created. Never raises: a missing flag, an
    unreachable store, or an unimportable mlflow only prints one line and the
    pipeline result is untouched."""
    if MLFLOW_FLAG not in sys.argv:
        return False
    try:
        import mlflow
    except Exception as e:
        print(f"[mlflow] not available on this machine ({e}); run not logged")
        return False
    creds = _mlflow_creds()
    if not creds["uri"]:
        print("[mlflow] no tracking URI (env or ~/.config/mcp/mcp.json); run not logged")
        return False
    mlflow.set_tracking_uri(creds["uri"])
    if creds["user"]:
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", creds["user"])
    if creds["password"]:
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", creds["password"])
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
    except Exception as e:
        print(f"[mlflow] experiment {MLFLOW_EXPERIMENT!r} unreachable ({e}); run not logged")
        return False
    try:
        git_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, cwd=os.path.dirname(__file__) or ".")
        sha = git_sha.stdout.strip() or "unknown"
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                   text=True, cwd=os.path.dirname(__file__) or ".").stdout.strip())
        tags = {**tags, "git_sha": sha, "git_dirty": str(dirty)}
        with mlflow.start_run(run_name=params.get("run_name")) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            mlflow.log_text(summary, "run_summary.txt")
        print(f"[mlflow] logged run {run.info.run_id} to experiment {MLFLOW_EXPERIMENT}")
        return True
    except Exception as e:
        print(f"[mlflow] logging failed ({e}); run result untouched")
        return False


def _eval_rows(dialog_scores: dict, gold: dict, verticals: dict, thr: float,
               style_pref: dict = None) -> list:
    """(vertical, gold, pred) rows for a scored candidate dict at `thr`.

    Shared by the OOF train signal (train-only path) and the val evaluation
    (final path); both use the same exact string-match rule."""
    answers = pick_answers(dialog_scores, thr, style_pref)
    return [(verticals[c], gold[c], answers[c]) for c in gold]


def _oof_per_vertical(dialog_scores: dict, gold: dict, verticals: dict, thr: float,
                      style_pref: dict = None) -> tuple:
    """Both metric families on the same answers at `thr`.

    Returns (rows, f1s, macro, counts, label_f1s, label_macro). The OOF train
    report and the val report both go through here, so the official numbers
    and the diagnostic label averages are produced from one answer dict and
    cannot be swapped or drift apart."""
    rows = _eval_rows(dialog_scores, gold, verticals, thr, style_pref)
    f1s, macro, counts = macro_f1_by_vertical(rows)
    label_f1s, label_macro = label_macro_f1_by_vertical(rows)
    return rows, f1s, macro, counts, label_f1s, label_macro


def _run_log_text(thr: float, oof_f1s: dict, oof_macro: float,
                  oof_counts: dict = None, oof_label_macro: float = None,
                  val_f1s: dict = None, val_macro: float = None,
                  val_counts: dict = None, val_label_macro: float = None,
                  train_counts: tuple = None) -> str:
    """Artifact text for the mlflow run: the same numbers the prints carry.

    The official Stepik number comes first on every line it appears in; the
    label-average diagnostic is always on its own explicitly named line."""
    lines = ["metric: official Stepik F1 = 2*C/(P+T), macro over "
             + ", ".join(VERTICALS),
             f"global NONE threshold: {thr:.6f}",
             f"OOF train macro-F1 (official): {oof_macro:.4f}"]
    if train_counts:
        lines.append(f"train candidates/positives/dialogs: {train_counts[0]}/"
                     f"{train_counts[1]}/{train_counts[2]}")
    lines.append("OOF train per-vertical F1 (official): " + " ".join(
        f"{v}={oof_f1s[v]:.4f}" for v in VERTICALS))
    if oof_counts:
        lines.append("OOF train P/T/C (official): " + " ".join(
            f"{v}={oof_counts[v]['P']}/{oof_counts[v]['T']}/{oof_counts[v]['C']}"
            for v in VERTICALS))
    if oof_label_macro is not None:
        lines.append(f"OOF train label-average macro-F1 (diagnostic): "
                     f"{oof_label_macro:.4f}")
    if val_f1s is not None and val_macro is not None:
        lines.append(f"val macro-F1 (official): {val_macro:.4f} "
                     f"(evaluated once, frozen threshold)")
        lines.append("val per-vertical F1 (official): " + " ".join(
            f"{v}={val_f1s[v]:.4f}" for v in VERTICALS))
        if val_counts:
            lines.append("val P/T/C (official): " + " ".join(
                f"{v}={val_counts[v]['P']}/{val_counts[v]['T']}/{val_counts[v]['C']}"
                for v in VERTICALS))
    if val_label_macro is not None:
        lines.append(f"val label-average macro-F1 (diagnostic): {val_label_macro:.4f}")
    return "\n".join(lines)


# ---------------------------------------------------- deal-closure signals

# Which turn's question mark counts for value_in_question. The change's open
# question (candidate's own turn only vs. also the preceding seller turn) is
# settled by the OOF train run; "own" is the shipped default.
QUESTION_SCOPE = "own"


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


def dialog_features(msgs: list, cands: list, prior: float,
                    word_pattern=None) -> list:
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

    no_buyer_ack, hesitation, accept_suffix = dialog_deal_structure(msgs, texts)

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
            # deal-closure group (classifier-deal-closure design decision 1):
            # features only, never a gate or a second threshold
            "value_in_question": value_in_question(msgs, texts, mi, s, e),
            "dimension_adjacent": dimension_adjacent(text, s, e),
            "time_slot": time_slot(text, s, e),
            "model_number": model_number(text, s, e),
            "no_buyer_ack": no_buyer_ack,
            "ends_in_hesitation": int(hesitation and not accept_suffix[mi]),
            "third_party_quote": int(any(w in text.lower() for w in RETOLD_WORDS)),
            # cross-candidate group (classifier-cross-candidate-features):
            # label-free, computed from the candidate list and span text only
            "is_last_price_turn": int(
                not any(x is not None for x in cand_vals[idx + 1:])
            ),
            "surface_len": len(span),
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
        feats = dialog_features(row.msgs, cands, prior, word_pattern)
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
    """Official Stepik metric: per-vertical F1 = 2*C/(P+T) + macro mean.

    rows: (vertical, gold, pred). P counts dialogs answered with a price, T
    counts dialogs whose gold target is a price, and C counts dialogs where
    the answer and the gold target are the same price string. A NONE-NONE
    pair changes no counter; a priced gold answered with a different price
    string adds to P and T only; a NONE gold answered with a price adds to P
    only. Returns (per-vertical F1, macro, P/T/C table). A vertical with no
    priced dialogs on either side has an empty denominator and contributes 0.
    """
    counts = {v: [0, 0, 0] for v in VERTICALS}      # [P, T, C]
    for v, g, p in rows:
        c = counts[v]
        if p != NONE:
            c[0] += 1
        if g != NONE:
            c[1] += 1
        if g == p and g != NONE:
            c[2] += 1
    f1s, table = {}, {}
    for v in VERTICALS:
        p_c, t_c, c_c = counts[v]
        denom = p_c + t_c
        f1s[v] = 2.0 * c_c / denom if denom else 0.0
        table[v] = {"P": p_c, "T": t_c, "C": c_c}
    macro = float(np.mean([f1s[v] for v in VERTICALS]))
    return f1s, macro, table


def label_macro_f1_by_vertical(rows: list) -> tuple:
    """Per-label F1 average + macro mean. Diagnostic only, never the objective.

    rows: (vertical, gold, pred). Label set per vertical = {NONE} plus the
    gold targets seen there; a prediction outside the set counts as a miss
    for its gold dialog and raises no false positive. This is the number the
    historical 0.045506 threshold was tuned on: it dilutes a false price on a
    NONE dialog into one label among thousands, which is why the official
    metric above replaced it as the threshold objective.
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


def _reconcile_surface(above: list, best: tuple, pref: dict) -> str:
    """Within one normalized value, answer the surface style train prefers, but
    only when the highest-scoring candidate carries no mined style at all while
    another above-threshold candidate with the same value does (design decision
    3, settled by the OOF train run: overriding a scored style cost 88 correct
    answers against 34 gained, the uncounted-style override costs 1 against 23).

    `above` is the above-threshold (score, span) list and `best` its
    highest-scoring pair. Candidates with a different normalized value, or with
    no parseable value, are left alone; ties keep the higher score.
    """
    if not pref or len(above) < 2:
        return best[1]
    value = normalize_value(best[1])[0]
    if value is None:
        return best[1]
    group = [(sc, sp) for sc, sp in above
             if _value_matches(normalize_value(sp)[0] or -1.0, value)]
    if len(group) < 2:
        return best[1]
    strength = {sp: style_strength(sp, pref) for _, sp in group}
    if strength[best[1]] or not max(strength.values()):
        return best[1]
    return max(group, key=lambda p: (strength[p[1]], p[0]))[1]


def pick_answers(dialog_scores: dict, thr: float, style_pref: dict = None) -> dict:
    """dialog_scores: chat_id -> list of (score, span). Answer = verbatim
    span of the highest-scoring candidate when it exceeds thr, else NONE.
    Among candidates above thr that normalize to the same value, a candidate
    carrying no mined style loses to one that does (style_pref); the numeric
    value answered never changes."""
    out = {}
    for chat, pairs in dialog_scores.items():
        if not pairs:
            out[chat] = NONE
            continue
        above = [(sc, sp) for sc, sp in pairs if sc > thr]
        if not above:
            out[chat] = NONE
            continue
        best = max(above)
        out[chat] = _reconcile_surface(above, best, style_pref or {})
    return out


def threshold_search(dialog_scores: dict, gold: dict, verticals: dict) -> tuple:
    """One global threshold on OOF train scores maximizing the OFFICIAL
    per-vertical macro-F1 of the task (2*C/(P+T), task 3.2). Candidate
    thresholds are midpoints of observed per-dialog best scores plus the
    all-NONE and all-pass extremes.

    The sweep selects on UNRECONCILED best spans (style reconciliation is
    post-hoc and deliberately never enters the threshold decision); it is
    therefore consistent with the printed OOF macro only up to the narrow
    reconciliation rule, which the reported number applies afterwards.
    The incremental counting prices every dialog, including the ones that
    carry no candidates (they answer NONE at every threshold), so the
    denominator equals the val rows' denominator.

    State is four integers per vertical: T is constant over the sweep, P counts
    passed dialogs (every pass answers a span, so a price), and C counts passed
    dialogs whose best span equals the gold string. The per-label average does
    not enter this function.
    """
    best = {}
    for chat, pairs in dialog_scores.items():
        if pairs:
            s, span = max(pairs)
            best[chat] = (s, span)
    # Dialogs that carry no candidates (absent from dialog_scores, or empty)
    # never pass: they answer NONE at every threshold and are part of the
    # metric's T denominators alone. They are deliberately NOT staged as
    # (-1.0, NONE) events: a NONE answer is not a price, so counting one as a
    # pass would inflate P and C at the all-pass extreme.
    if not best:
        return 0.5, 0.0

    total_gold = {v: 0 for v in VERTICALS}      # T: priced gold dialogs
    for c, g in gold.items():
        if g != NONE:
            total_gold[verticals[c]] += 1

    events = sorted(best.items(), key=lambda kv: -kv[1][0])
    scores_sorted = [s for _, (s, _) in events]
    cands = [scores_sorted[0] + 1e-9]
    cands += [(a + b) / 2 for a, b in zip(scores_sorted, scores_sorted[1:])]
    cands.append(scores_sorted[-1] - 1e-9)

    passed = {v: 0 for v in VERTICALS}          # P
    correct = {v: 0 for v in VERTICALS}         # C
    pos = 0
    n = len(events)
    best_thr, best_f1 = cands[0], -1.0

    for thr in cands:
        while pos < n and events[pos][1][0] > thr:
            chat, (_s, span) = events[pos]
            pos += 1
            v = verticals[chat]
            if span == NONE:                 # not an answer, no counter moves
                continue
            passed[v] += 1
            if span == gold[chat]:
                correct[v] += 1
        f1s = []
        for v in VERTICALS:
            denom = passed[v] + total_gold[v]
            f1s.append(2.0 * correct[v] / denom if denom else 0.0)
        macro = float(np.mean(f1s))
        if macro > best_f1:
            best_thr, best_f1 = thr, macro
    return best_thr, best_f1


# ------------------------------------------------------------------- entry

def selfcheck(include_val_recall: bool = True) -> None:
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
    wp = cr.build_word_pattern(cr.mine_word_vocab(train))
    tp = cr.build_tail_pattern(cr.mine_word_vocab(train))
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

    # deal-closure columns extend FEATURES and the matrix keeps one row per
    # candidate, aligned with y / chats / spans
    assert len(FEATURES) == 31, f"FEATURES should be 31 columns (22 base + 7 deal-closure + 2 cross-candidate), got {len(FEATURES)}"
    assert FEATURES[22:29] == DEAL_FEATURES, "the 7 deal-closure names must stay in place"
    assert FEATURES[-2:] == CROSS_CANDIDATE_FEATURES, "the two cross-candidate names must be appended"
    assert len(FEATURES) + len(STAGE2_FEATURES) == 33, "33 matrix columns without the encoder"
    assert len(FEATURES) + len(STAGE2_FEATURES) + 1 == 34, "34 matrix columns with the encoder"
    print(f"  FEATURES = {len(FEATURES)} columns (33 without encoder, 34 with)  OK")
    sub = train.head(20)
    X_sub, _, chats_sub, spans_sub = build_dataset(sub, wp, tp, priors)
    assert list(X_sub.columns) == FEATURES, "feature column order must follow FEATURES"
    n_cand_sub = sum(len(cr.dialog_candidates_pos(row.msgs, wp, tp))
                     for row in sub.itertuples())
    assert len(X_sub) == n_cand_sub == len(chats_sub) == len(spans_sub)
    print(f"  FEATURES = {len(FEATURES)} columns, {len(X_sub)} candidate rows on "
          f"{len(sub)} dialogs  OK")

    # classifier-cross-candidate-features task 2.1: the last-price-turn flag
    # clears on an earlier candidate when a later candidate carries a number.
    last_dlg = [
        {"side": False, "text": "За 5000 заберу"},
        {"side": True, "text": "Хорошо"},
        {"side": False, "text": "А если 2 штуки?"},
    ]
    last_cands = cr.dialog_candidates_pos(last_dlg, wp, tp)
    last_feats = dialog_features(last_dlg, last_cands, priors["Goods"])
    flags = [f["is_last_price_turn"] for f in last_feats]
    print(f"  cross-candidate last-turn on {[c[0] for c in last_cands]} -> {flags}")
    assert len(last_cands) >= 2, "last-turn fixture needs at least two candidates"
    assert flags[0] == 0, "an earlier candidate with a later number must be 0"
    assert flags[-1] == 1, "the final numeric candidate must be 1"

    # task 2.2: surface_len is the verbatim span length.
    surface_dlg = [{"side": False, "text": "За 12,5к заберу"}]
    surface_feats = dialog_features(surface_dlg, [("12,5к", 0, 2, 7)], priors["Goods"])
    longer_feats = dialog_features(surface_dlg, [("12,5кк", 0, 2, 8)], priors["Goods"])
    print(f"  cross-candidate surface_len 5/6 -> "
          f"{surface_feats[0]['surface_len']}/{longer_feats[0]['surface_len']}")
    assert surface_feats[0]["surface_len"] == 5, "12,5к must be 5 characters"
    assert longer_feats[0]["surface_len"] == 6, "one appended character must add one"

    # task 2.4: the two features read no target. The same dialog with a price
    # target and with NONE must produce identical feature rows.
    freedom_dlg = [{"side": False, "text": "5000"}]
    freedom_df = pd.DataFrame([
        {"chat_id": "fixture-price", "vertical": "Goods", "msgs": freedom_dlg,
         "target": "5000"},
        {"chat_id": "fixture-none", "vertical": "Goods", "msgs": freedom_dlg,
         "target": "NONE"},
    ])
    Xf, yf, _, _ = build_dataset(freedom_df, wp, tp, priors)
    nf = len(cr.dialog_candidates_pos(freedom_dlg, wp, tp))
    assert nf > 0, "label-freedom fixture needs a candidate"
    pd.testing.assert_frame_equal(
        Xf.iloc[:nf].reset_index(drop=True), Xf.iloc[nf:].reset_index(drop=True))
    assert int(yf[:nf].sum()) >= 1, "the priced copy must keep its positive candidate"
    assert int(yf[nf:].sum()) == 0, "the NONE copy has no positive candidate"
    print(f"  cross-candidate features are label-free on {nf} candidate(s)  OK")

    # task 1.1: deal-closure extractors. The dimension / time-slot / model
    # fragments are the Services false-price excerpts from the autopsy dump;
    # the interrogative cases come from the autopsy dialogs quoted below.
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
    # plain price turns fire none of the span-local extractors, and a value in
    # a declarative clause does not inherit a '?' from another clause
    for text in ("Отдам за 5000, торг уместен", "Цена 5000. Скинете?"):
        m = re.search(r"\d[\d\s.,]*\d|\d", text)
        got = {"value_in_question": value_in_question([], [text], 0, m.start(), m.end()),
               "dimension_adjacent": dimension_adjacent(text, m.start(), m.end()),
               "time_slot": time_slot(text, m.start(), m.end()),
               "model_number": model_number(text, m.start(), m.end())}
        print(f"  deal-closure stays quiet on {text!r} -> {got}")
        assert not any(got.values()), f"deal-closure fired on a plain price turn {text!r}"

    # task 1.2: dialog-structure extractors, on abbreviated fixtures of the
    # autopsy dialogs 27319964664 / 17437037638 / 41765141110 (all NONE)
    dlg_quoted = [   # 17437037638: seller quoted 13000, buyer said 'подумаю'
        {"side": False, "text": "Сколько будет стоить выкопать яму под три кольца?"},
        {"side": True, "text": "Здравствуйте. Какой диаметр колец?"},
        {"side": False, "text": "Внутренний 1,5"},
        {"side": True, "text": "13000"},
        {"side": False, "text": "Хорошо я подумаю"},
    ]
    dlg_retold = [   # 27319964664: quoted on Ozon, buyer left without a deal
        {"side": False, "text": "Здравствуйте! Вам не нужен пластик прозрачный pc?"},
        {"side": True, "text": "Фото посмотрел у вас в объявлений. НА Озоне 3 тыс руб новый"},
        {"side": False, "text": "Он новый, вскрыта упаковка. Покупала за 3800"},
        {"side": False, "text": "Отдам за 2500"},
        {"side": True, "text": "Я подумаю, завтра напомните. Спасибо"},
        {"side": False, "text": "Здравствуйте, извините, уже забрали, спасибо."},
    ]
    dlg_third = [    # 41765141110: 'я за 900 нашёл уже' (somebody else's price)
        {"side": True, "text": "Данную модель могу напечатать за 2500 своим пластиком"},
        {"side": False, "text": "Жесть, я за 900 нашёл уже"},
        {"side": True, "text": "Есть такой вариант например 650 рублей будет стоить"},
        {"side": False, "text": "Да не, там просто тип такую же продаёт"},
    ]
    dlg_closed = [   # the buyer accepts: every deal-closure flag stays 0
        {"side": True, "text": "Здравствуйте, цена 5000"},
        {"side": False, "text": "Хорошо, беру за 5000"},
    ]
    for dlg, expect in ((dlg_quoted, {"no_buyer_ack": 1, "ends_in_hesitation": 1}),
                        (dlg_retold, {"no_buyer_ack": 1, "ends_in_hesitation": 1}),
                        (dlg_third, {"no_buyer_ack": 1, "third_party_quote": 1})):
        texts_d = [m["text"] for m in dlg]
        feats_d = dialog_features(dlg, cr.dialog_candidates_pos(dlg, wp, tp),
                                 priors["Services"], wp)
        fired = {k: max(f[k] for f in feats_d) for k in expect}
        print(f"  deal structure {expect} -> {fired} over {len(feats_d)} candidates")
        assert fired == expect, f"deal-structure flags wrong for dialog excerpt {expect}"
    closed_feats = dialog_features(dlg_closed, cr.dialog_candidates_pos(dlg_closed, wp, tp),
                                   priors["Goods"], wp)
    assert closed_feats and not any(closed_feats[0][f] for f in DEAL_FEATURES), \
        "deal-closure flags must stay 0 on a dialog where the buyer accepts"
    print(f"  deal-closure stays 0 on the accepted dialog  OK")

    # task 2.1: surface-style preference mined from train targets only. The
    # mined direction (probed before writing these assertions): plain digit
    # grouping and spaced unit abbreviations dominate the dotted / glued forms,
    # while reversed word-number order and a trailing dot stay rare.
    pref = mine_style_preference(train)
    print("  style preference (train targets): "
          + ", ".join(f"{k}={v}" for k, v in pref.items()))
    assert pref["plain_grouping"] > pref["dotted_grouping"], \
        "train targets must prefer plain over dotted digit grouping"
    assert pref["spaced_unit"] > pref["glued_unit"], \
        "train targets must prefer spaced over glued unit abbreviations"
    assert pref["currency_suffix"] > 0 and pref["trailing_dot"] < pref["plain_grouping"]

    # task 2.2: within-value surface reconciliation in pick_answers. The rule
    # is narrow on purpose (design decision 3): the mined preference overrides
    # the score only when the best candidate matches no counted style.
    recon_cases = [
        # best '5 000' carries no counted style, so the counted '5000' wins
        ({"c": [(0.9, "5 000"), (0.8, "5000")]}, "5000"),
        ({"c": [(0.9, "1000.0"), (0.8, "1000")]}, "1000"),
        # both forms counted (plain 1682 / dotted 457, spaced 773 / glued 626):
        # the higher score is kept
        ({"c": [(0.9, "380000"), (0.8, "380.000")]}, "380000"),
        ({"c": [(0.9, "500тыс"), (0.8, "500 тыс")]}, "500тыс"),
        # unparseable best / a different value: the highest score is answered
        ({"c": [(0.9, "тысяч 5"), (0.8, "5000")]}, "тысяч 5"),
        # below the threshold: NONE regardless of style
        ({"c": [(0.4, "5 000"), (0.3, "5000")]}, NONE),
    ]
    for scores, expected in recon_cases:
        got = pick_answers(scores, 0.5, pref)["c"]
        print(f"  reconcile {sorted(scores['c'])} thr=0.5 -> {got!r}  "
              f"{'OK' if got == expected else 'FAIL'}")
        assert got == expected, f"reconciliation picked {got!r}, expected {expected!r}"
    # reconciliation never changes the numeric value: every flipped pair keeps it
    assert normalize_value("5 000")[0] == normalize_value("5000")[0]
    assert normalize_value("1000.0")[0] == normalize_value("1000")[0]
    assert style_strength("5 000", pref) == 0 and style_strength("5000", pref) > 0
    assert normalize_value("тысяч 5")[0] is None, \
        "reversed word-number order does not normalize, so it cannot reconcile"

    # task 2.4: seller echo fires when the seller states the number first
    msgs = [
        {"side": True, "text": "продам за 13000, торга нет"},
        {"side": False, "text": "за 13000 отдадите? да ок"},
    ]
    cands = cr.dialog_candidates_pos(msgs, wp, tp)
    feats = dialog_features(msgs, cands, priors["Goods"], wp)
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
    assert X_sub.shape[1] == len(FEATURES)
    # dialog prior broadcast covers every candidate row
    priors_bcast = np.repeat(np.full(len(sub), 0.5), sizes_sub)
    assert len(priors_bcast) == len(X_sub)
    print(f"  build_contexts aligned on {len(sub)} dialogs / {len(X_sub)} candidates  OK")

    # task 3.4 (classifier-bert-span-scorer): the encoder score column joins by
    # candidate location, refuses a missing location, and widens the matrix by
    # exactly one column. The fixtures are two real train dialogs, a priced one
    # whose best candidate carries a high encoder score and a NONE one whose
    # only candidate carries a low score, plus a synthetic missing row.
    join_dialogs = train.head(2)
    X_join, _, chats_join, spans_join = build_dataset(join_dialogs, wp, tp, priors)
    cands_join = [(str(row.chat_id), mi, s, e)
                  for row in join_dialogs.itertuples()
                  for _, mi, s, e in cr.dialog_candidates_pos(row.msgs, wp, tp)]
    assert len(cands_join) == len(X_join), "join fixture must cover every candidate"
    # first dialog's candidates score high, second dialog's score low: the order
    # follows build_dataset's contiguous per-dialog row blocks
    n_first = len(cr.dialog_candidates_pos(join_dialogs.iloc[0].msgs, wp, tp))
    fixture_rows = []
    for i, (cid, mi, s, e) in enumerate(cands_join):
        fixture_rows.append({"chat_id": cid, "msg_index": mi, "span_start": s,
                             "span_end": e, "span": spans_join[i],
                             "score": 0.93 if i < n_first else 0.04,
                             "fold": 0, "encoder": "fixture", "n_span_tokens": 1})
    fixture_table = pd.DataFrame(fixture_rows)
    joined = join_scores(join_dialogs, wp, tp, fixture_table)
    assert len(joined) == len(X_join), "one score per candidate"
    assert joined[:n_first].min() > 0.9 and joined[n_first:].max() < 0.1, \
        "joined scores must follow candidate order"
    X_with = add_encoder_score(X_join, joined)
    assert X_with.shape[1] == X_join.shape[1] + 1
    assert SCORE_COLUMN in X_with.columns
    print(f"  encoder join: {len(joined)} scores over {len(join_dialogs)} dialogs, "
          f"matrix {X_join.shape[1]} -> {X_with.shape[1]} columns, "
          f"priced best {joined[:n_first].max():.2f} / NONE best "
          f"{joined[n_first:].max():.2f}  OK")
    check_val_table_encoder(fixture_table, "fixture-val.csv", "fixture")
    try:
        check_val_table_encoder(
            fixture_table.assign(encoder="modernbert"), "fixture-val.csv", "fixture")
    except AssertionError as exc:
        assert "modernbert" in str(exc) and "fixture" in str(exc), str(exc)
    else:
        raise AssertionError("a val table from another encoder must be refused")
    try:
        check_val_table_encoder(
            fixture_table.assign(encoder=None), "fixture-val.csv", "fixture")
    except AssertionError:
        pass
    else:
        raise AssertionError("a val table with missing encoder must be refused")
    print("  val score table encoder guard  OK")
    # a dropped location stops the run and names it
    dropped = fixture_table.drop(index=0)
    try:
        join_scores(join_dialogs, wp, tp, dropped)
    except MissingScoreError as exc:
        msg = str(exc)
        assert str(cands_join[0][0]) in msg and str(cands_join[0][1]) in msg, \
            "the refusal must name the chat_id and message index"
        print(f"  encoder join refuses a missing row: {msg[:72]}...  OK")
    else:
        raise AssertionError("a missing score-table row must stop the run")
    # the fold map in the table must agree with this process's grouping
    fold_map = dialog_fold_map(list(join_dialogs.chat_id))
    assert set(fold_map) == {str(c) for c in join_dialogs.chat_id}
    for cid, fold in fold_map.items():
        assert isinstance(fold, int) and 0 <= fold < FOLDS
    print(f"  encoder join fold map covers {len(fold_map)} fixture dialogs  OK")

    # task 1.1 + 1.3 (classifier-official-metric): the official scorer against
    # the worked example from task.txt and the three boundary cases. Goods:
    # P=3 (three dialogs answered with a price), T=3 (three priced golds),
    # C=1 (one exact match) -> F1 = 2*1/(3+3) = 1/3.
    worked = [("Goods", "5000", "5000"),      # exact match
              ("Goods", "700", "7000"),       # wrong surface: P and T, no C
              ("Goods", "3000", NONE),         # missed price: T only
              ("Goods", NONE, NONE),           # neutral
              ("Goods", NONE, "1200")]         # false price: P only
    w_f1s, w_macro, w_counts = macro_f1_by_vertical(worked)
    assert w_counts["Goods"] == {"P": 3, "T": 3, "C": 1}, w_counts["Goods"]
    assert abs(w_f1s["Goods"] - 1.0 / 3.0) < 1e-12, w_f1s["Goods"]
    assert all(w_f1s[v] == 0.0 for v in VERTICALS if v != "Goods")
    assert abs(w_macro - (1.0 / 3.0) / len(VERTICALS)) < 1e-12, w_macro
    print(f"  official worked example: Goods P/T/C = 3/3/1 -> F1 = "
          f"{w_f1s['Goods']:.6f}, macro over {len(VERTICALS)} verticals = "
          f"{w_macro:.6f}  OK")

    def _one(g, p):
        """P/T/C of a single Goods row."""
        return macro_f1_by_vertical([("Goods", g, p)])[2]["Goods"]

    assert _one("5000", "5000") == {"P": 1, "T": 1, "C": 1}
    assert _one("5000", "500") == {"P": 1, "T": 1, "C": 0}, "wrong surface"
    assert _one(NONE, "1200") == {"P": 1, "T": 0, "C": 0}, "false price"
    assert _one(NONE, NONE) == {"P": 0, "T": 0, "C": 0}, "NONE-NONE is neutral"
    print("  official boundaries: wrong surface, false price, NONE-NONE  OK")

    # task 1.2: the label average stays a separate diagnostic and still scores
    # the proxy-era worked table; it must not be the official number.
    l_f1s, l_macro = label_macro_f1_by_vertical(worked)
    assert abs(l_macro - w_macro) > 1e-6, "the diagnostics must differ here"
    print(f"  label-average diagnostic on the same rows: macro = {l_macro:.6f} "
          f"(official {w_macro:.6f})  OK")

    # recall tables kept on train and val (the recall floor of the shipped
    # generator: train 0.9810, val 0.9763)
    train_rows = cr.recall_rows(train, wp, tp, "train")
    cr.print_recall_table(train_rows, "train")
    train_recall = sum(r["recalled"] for r in train_rows) / len(train_rows)
    assert round(train_recall, 4) >= 0.9810, f"train recall floor broken: {train_recall:.4f}"
    if include_val_recall:
        val = cr.load_split("val")
        val_rows = cr.recall_rows(val, wp, tp, "val")
        cr.print_recall_table(val_rows, "val")
        val_recall = sum(r["recalled"] for r in val_rows) / len(val_rows)
        assert round(val_recall, 4) >= 0.9763, f"val recall floor broken: {val_recall:.4f}"
    else:
        print("  [selfcheck] val recall check skipped for artifact save (validation unread)")

    # classifier-encoder-default: CLI resolution, conflicts, and error messages.
    # Fixtures use a temporary working directory and dummy CSVs, so they need
    # no real score table, checkpoint, network access, or validation evaluation.
    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            def _expect_cli_error(argv, is_train_only, *needles):
                try:
                    opts = parse_cli(argv)
                    resolve_scoring_config(opts, is_train_only)
                except SystemExit as exc:
                    msg = str(exc)
                    for needle in needles:
                        assert needle in msg, (argv, msg, needle)
                    return msg
                raise AssertionError(f"expected SystemExit for {argv}")

            os.makedirs("scores", exist_ok=True)
            pd.DataFrame({"encoder": ["tiny2"]}).to_csv(
                "scores/tiny2_oof_train.csv", index=False)
            pd.DataFrame({"encoder": ["tiny2"]}).to_csv(
                "scores/tiny2_val.csv", index=False)
            cfg_default = resolve_scoring_config(parse_cli([]), train_only=True)
            assert cfg_default["scores_path"] == "scores/tiny2_oof_train.csv"
            assert cfg_default["encoder_name"] == "tiny2"
            cfg_val = resolve_scoring_config(parse_cli([]), train_only=False)
            assert os.path.basename(cfg_val["val_scores_path"]) == "tiny2_val.csv"
            cfg_classic = resolve_scoring_config(
                parse_cli(["--classic"]), train_only=True)
            assert cfg_classic["classic"] and cfg_classic["scores_path"] is None
            print("  CLI default and classic resolution  OK")

            for flag, value in (("--bert-scores", "x"),
                                ("--bert-val-scores", "y"),
                                ("--bert-model", "z")):
                _expect_cli_error(["--classic", flag, value], True, flag)
            _expect_cli_error(["--classic", "--save-artifacts", "out"], True,
                              "--classic", "--save-artifacts")
            _expect_cli_error(["--bert-model", "m.pt", "--train-only"], True,
                              "--bert-model", "--save-artifacts")
            _expect_cli_error(["--bert-val-scores", "v.csv", "--train-only"], True,
                              "--bert-val-scores", "--train-only")
            _expect_cli_error(["--save-artifacts", "out"], False,
                              "--save-artifacts", "--train-only")
            print("  CLI conflict and inert-flag rejection  OK")

            for old, new in (("--scores", "--bert-scores"),
                             ("--val-scores", "--bert-val-scores"),
                             ("--encoder-model", "--bert-model")):
                _expect_cli_error([old, "x"], True, old, new)
            _expect_cli_error(["--bogus"], True, "unknown option --bogus")
            print("  CLI removed and unknown flag rejection  OK")

            custom_dir = os.path.join(tmp, "custom")
            os.makedirs(custom_dir, exist_ok=True)
            custom = os.path.join(custom_dir, "tiny2_oof.csv")
            custom_val = os.path.join(custom_dir, "tiny2_val.csv")
            pd.DataFrame({"encoder": ["tiny2"]}).to_csv(custom, index=False)
            pd.DataFrame({"encoder": ["tiny2"]}).to_csv(custom_val, index=False)
            cfg_override = resolve_scoring_config(
                parse_cli(["--bert-scores", custom,
                           "--bert-val-scores", custom_val]), train_only=False)
            assert cfg_override["scores_path"] == custom
            assert cfg_override["val_scores_path"] == custom_val
            assert cfg_override["encoder_name"] == "tiny2"
            ckpt = os.path.join(tmp, "ckpt.pt")
            open(ckpt, "wb").close()
            out_dir = os.path.join(tmp, "bundle")
            cfg_save = resolve_scoring_config(
                parse_cli(["--train-only", "--save-artifacts", out_dir,
                           "--bert-model", ckpt]), train_only=True)
            assert cfg_save["encoder_model_path"] == ckpt
            assert not os.path.exists(out_dir), "resolution must not write artifacts"
            missing_ckpt = os.path.join(tmp, "missing.pt")
            _expect_cli_error(["--train-only", "--save-artifacts", out_dir,
                               "--bert-model", missing_ckpt], True,
                              "encoder checkpoint not found at", missing_ckpt)
            print("  CLI encoder overrides and checkpoint guard  OK")

            os.remove("scores/tiny2_oof_train.csv")
            os.remove("scores/tiny2_val.csv")
            missing_train = _expect_cli_error(
                [], True, "scores/tiny2_oof_train.csv",
                "bert_span_scorer.py --oof tiny2 --out scores/tiny2_oof_train.csv",
                "--classic")
            print(f"  CLI missing train table error: {missing_train[:72]}...  OK")
            pd.DataFrame({"encoder": ["tiny2"]}).to_csv(
                "scores/tiny2_oof_train.csv", index=False)
            missing_val = _expect_cli_error(
                [], False, "tiny2_val.csv", "bert_span_scorer.py --val tiny2 --out")
            print(f"  CLI missing val table error: {missing_val[:72]}...  OK")
        finally:
            os.chdir(old_cwd)

    print("selfcheck OK")


def main(train_only: bool = False) -> None:
    for bad in ("lightgbm", "xgboost", "catboost"):
        assert bad not in sys.modules, f"{bad} must not be imported (task 4.1)"

    opts = parse_cli(sys.argv[1:])
    train_only = train_only or bool(opts[TRAIN_ONLY_FLAG])
    cfg = resolve_scoring_config(opts, train_only)
    save_dir = cfg["save_dir"]
    encoder_model_path = cfg["encoder_model_path"]
    if SKIP_SELFCHECK_FLAG not in sys.argv:
        selfcheck(include_val_recall=(save_dir is None))
    mlflow_enabled = MLFLOW_FLAG in sys.argv

    train = cr.load_split("train")
    vocab = cr.mine_word_vocab(train)
    wp = cr.build_word_pattern(vocab)
    tp = cr.build_tail_pattern(vocab)

    # priors and the surface-style table come from train targets only;
    # val labels never enter either step
    priors = mine_vertical_priors(train)
    style_pref = mine_style_preference(train)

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
    base_width = X_train.shape[1]

    # encoder score column on the default path; --classic omits it explicitly
    score_table, scores_path, encoder_name = None, None, None
    if not cfg["classic"]:
        scores_path = cfg["scores_path"]
        encoder_name = cfg["encoder_name"]
        score_table = load_score_table(scores_path)
        if score_table.encoder.nunique() != 1:
            raise AssertionError(
                f"score table {scores_path} mixes encoders "
                f"{sorted(score_table.encoder.unique())}")
        # task 3.3: the table must cover the candidates this process generates,
        # and its per-candidate fold must match the fold this process assigns the
        # candidate's dialog to. A dialog with no generated candidate has no
        # table row, which is expected; only a carried row with a divergent fold
        # is a real contradiction. Key both maps as strings so int64 vs str
        # chat ids cannot masquerade as a mismatch.
        mine_folds = {str(k): v for k, v in dialog_fold_map(train.chat_id).items()}
        table_folds = {}
        for r in score_table.itertuples():
            key = str(r.chat_id)
            if key in mine_folds and mine_folds[key] != int(r.fold):
                raise AssertionError(
                    f"score table fold for chat_id {key} is {int(r.fold)}, "
                    f"this process's GroupKFold assigns {mine_folds[key]}")
        scored_chats = {str(r.chat_id) for r in score_table.itertuples()}
        unscored = sorted(c for c in mine_folds if c not in scored_chats)
        print(f"[train] score table carries {len(scored_chats)} train dialogs; "
              f"{len(unscored)} generated no candidate so no table row")
        # the join itself must find a score for every candidate this process builds
        joined = join_scores(train, wp, tp, score_table)
        assert len(joined) == len(X_train), ("score table row count must equal the "
                                             "candidate count the classifier builds")
        X_train = add_encoder_score(X_train, joined)
        print(f"[train] joined {len(score_table)} encoder scores "
              f"({encoder_name}) from {scores_path}")
    assert X_train.shape[1] == base_width + (1 if score_table is not None else 0)
    print(f"[train] feature matrix = {X_train.shape[1]} columns; "
          f"encoder_score = {encoder_name or 'none'}")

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

    # (dialog-level structures used by thresholding and both evaluation paths)
    gold = {row.chat_id: str(row.target).strip() for row in train.itertuples()}
    verticals = {row.chat_id: row.vertical for row in train.itertuples()}
    # group OOF candidate scores into per-dialog score lists (dialogs with no
    # candidates get an empty list, so every gold row still resolves to NONE)
    dialog_scores = {c: [] for c in gold}
    dialog_scores.update(group_runs(train_chats, oof, train_spans))

    # task 3.2: one global threshold on OOF train scores (selection happens on
    # UNRECONCILED scores: reconciliation is post-hoc and never enters the
    # threshold decision; design decision 3). The reported/logged OOF macro
    # uses reconciled answers so it is comparable to the val number.
    thr, train_macro_unrecon = threshold_search(dialog_scores, gold, verticals)
    (_, oof_f1s, oof_macro, oof_counts,
     oof_label_f1s, oof_label_macro) = _oof_per_vertical(
        dialog_scores, gold, verticals, thr, style_pref)
    print(f"[train] selected global NONE threshold = {thr:.6f}")
    print(f"  [train] official Stepik macro-F1 (2*C/(P+T)) = {oof_macro:.4f} "
          f"(unreconciled sweep {train_macro_unrecon:.4f})")
    for v in VERTICALS:
        c = oof_counts[v]
        print(f"  [train] {v:<9} OOF F1 = {oof_f1s[v]:.4f}  "
              f"P/T/C = {c['P']}/{c['T']}/{c['C']}")
    print(f"  [train] label-average macro-F1 (diagnostic) = {oof_label_macro:.4f}")
    train_counts = (len(X_train), int(y_train.sum()), train.chat_id.nunique())

    if train_only:
        if save_dir is not None:
            # full-fit artifacts are built from train only; validation is never
            # read on this path
            context_model = fit_context_fullfit(contexts_train, y_train)
            dialog_model = fit_dialog_prior_fullfit(dialog_texts_train, y_dialog)
            final = fit_final_gbm(X_train, y_train)
            manifest = save_artifact_bundle(
                save_dir, model=final, context_model=context_model,
                dialog_model=dialog_model, priors=priors, style_pref=style_pref,
                vocab=vocab, feature_names=list(X_train.columns), threshold=thr,
                encoder_name=encoder_name, encoder_model_path=encoder_model_path)
            print(f"[artifacts] wrote bundle to {save_dir} "
                  f"(features={len(manifest['feature_names'])}, "
                  f"encoder={manifest['encoder']['name']}, thr={thr:.6f})")
        # development mode: OOF train signal only, val is NOT evaluated
        print("[train-only] val evaluation skipped (protocol: once, final run)")
        _log_mlflow_run(
            params=_run_params("train-only", X_train.shape[1], encoder_name,
                               "train", "none"),
            metrics={"oof_train_macro_f1": oof_macro,
                     "oof_train_label_macro_f1": oof_label_macro,
                     "none_threshold": thr,
                     **{f"oof_train_{v.lower()}_f1": oof_f1s[v] for v in VERTICALS},
                     **{f"oof_train_{v.lower()}_label_f1": oof_label_f1s[v]
                        for v in VERTICALS}},
            tags={"stage": "train-only", "source_change": "classifier-deal-closure",
                  "metric_schema": "official-stepik-v1"},
            summary=_run_log_text(thr, oof_f1s, oof_macro, oof_counts=oof_counts,
                                  oof_label_macro=oof_label_macro,
                                  train_counts=train_counts))
        return

    # refit on all train, then evaluate val EXACTLY ONCE (task 4.1)
    final = fit_final_gbm(X_train, y_train)
    val = cr.load_split("val")
    X_val, y_val, val_chats, val_spans = build_dataset(val, wp, tp, priors)
    contexts_val, dialog_texts_val, val_sizes = build_contexts(val, wp, tp)
    assert len(contexts_val) == len(X_val) and sum(val_sizes) == len(contexts_val)
    # stage-2 columns from train-fitted helpers only (tasks 2.1 + 2.2)
    context_model = fit_context_fullfit(contexts_train, y_train)
    dialog_model = fit_dialog_prior_fullfit(dialog_texts_train, y_dialog)
    ctx_val = apply_context_fullfit(context_model, contexts_val)
    dlg_val = apply_dialog_prior_fullfit(dialog_model, dialog_texts_val)
    X_val = add_stage2(X_val, ctx_val, dlg_val, val_sizes)
    if score_table is not None:
        # val scores come from the full-train encoder, written by the same script
        val_scores_path = cfg["val_scores_path"]
        val_table = load_score_table(val_scores_path)
        check_val_table_encoder(val_table, val_scores_path, encoder_name)
        X_val = add_encoder_score(X_val, join_scores(val, wp, tp, val_table))
        print(f"[val] joined {len(val_table)} encoder scores from {val_scores_path}")
    assert X_val.shape[1] == X_train.shape[1]
    val_scores = final.predict_proba(X_val)[:, 1]
    assert val_scores.min() >= 0.0 and val_scores.max() <= 1.0
    # dialogs with no candidates start as empty lists -> answer NONE
    val_dialogs = {c: [] for c in val.chat_id}
    val_dialogs.update(group_runs(val_chats, val_scores, val_spans))

    val_gold = {row.chat_id: str(row.target).strip() for row in val.itertuples()}
    val_verticals = {row.chat_id: row.vertical for row in val.itertuples()}
    (_, val_f1s, val_macro, val_counts,
     val_label_f1s, val_label_macro) = _oof_per_vertical(
        val_dialogs, val_gold, val_verticals, thr, style_pref)

    print(f"\n[val] evaluated once with frozen threshold {thr:.6f}")
    print(f"  official Stepik macro-F1 (2*C/(P+T)) = {val_macro:.4f}")
    for v in VERTICALS:
        c = val_counts[v]
        print(f"  {v:<9} F1 = {val_f1s[v]:.4f}  "
              f"P/T/C = {c['P']}/{c['T']}/{c['C']}")
    print(f"  label-average macro-F1 (diagnostic) = {val_label_macro:.4f}")
    print("  official reference: public non-BERT 0.817; "
          "proxy-era shipped val 0.7710 was the label average, not this metric")

    # optional mlflow tracking: one run per execution. val was already scored
    # exactly once above; logging reads those numbers (no second val pass).
    _log_mlflow_run(
        params=_run_params("train+val", X_train.shape[1], encoder_name,
                           "train", "val"),
        metrics={"oof_train_macro_f1": oof_macro, "val_macro_f1": val_macro,
                 "oof_train_label_macro_f1": oof_label_macro,
                 "val_label_macro_f1": val_label_macro,
                 "none_threshold": thr,
                 **{f"oof_train_{v.lower()}_f1": oof_f1s[v] for v in VERTICALS},
                 **{f"oof_train_{v.lower()}_label_f1": oof_label_f1s[v]
                    for v in VERTICALS},
                 **{f"val_{v.lower()}_f1": val_f1s[v] for v in VERTICALS},
                 **{f"val_{v.lower()}_label_f1": val_label_f1s[v]
                    for v in VERTICALS}},
        tags={"stage": "train+val", "source_change": "classifier-deal-closure",
              "metric_schema": "official-stepik-v1"},
        summary=_run_log_text(thr, oof_f1s, oof_macro, oof_counts=oof_counts,
                              oof_label_macro=oof_label_macro,
                              val_f1s=val_f1s, val_macro=val_macro,
                              val_counts=val_counts, val_label_macro=val_label_macro,
                              train_counts=train_counts))


if __name__ == "__main__":
    main(train_only="--train-only" in sys.argv)