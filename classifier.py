"""Per-candidate price classifier (classic stack) for the Avito price task.

Stage 2 of the extraction pipeline: score every verbatim candidate produced
by candidate_recall.py as "is this the buyer's acceptable price", select one
answer per dialog, and apply a single global NONE threshold tuned on
out-of-fold train scores. Feature block construction, text views, fitted
providers, and external score alignment live in features.py; this module
keeps training, threshold search, evaluation, reconciliation, MLflow, and
bundle persistence.

Metric contract: the official Stepik metric is F1 = 2*C/(P+T) per vertical
(P = dialogs answered with a price, T = dialogs whose gold target is a price,
C = exact string matches), and its equal-weight macro over the four verticals
is the headline. The per-label F1 average is a diagnostic only.

Runtime dependency policy: CPU-only, pinned Python libraries only. Pandas,
numpy, scikit-learn, joblib, and pymorphy3 (through candidate_recall.py and
features.py) are the required stack; the default model family is scikit-learn
HistGradientBoostingClassifier (`sklearn_histgb`). Optional LightGBM, XGBoost,
and CatBoost are permitted on CPU but are not imported by the default or
classic paths. Torch and transformers are never imported on classifier paths.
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
import types
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import candidate_recall as cr
import features as feat
from features import (
    VERTICALS, NONE, FOLDS, FEATURES, STAGE2_FEATURES, DEAL_FEATURES,
    CROSS_CANDIDATE_FEATURES, SCORE_COLUMN, FeatureResources, FeatureConfigError,
    MissingScoreError, active_columns, align_external_scores, block_manifest,
    build_eval_matrix, build_oof_matrix, expected_features, fit_full_providers,
    group_runs, mine_vertical_priors, normalize_value, prepare_dialogs,
    resolve_blocks, validate_provider_states, _value_matches,
)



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




def fit_final_gbm(X: pd.DataFrame, y: np.ndarray) -> HistGradientBoostingClassifier:
    """The shipped final GBM configuration, fit on full train."""
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           random_state=42)
    final.fit(X, y)
    return final


def _candidate_labels(batch, targets: list) -> np.ndarray:
    """Candidate labels from train targets, aligned with batch candidate rows."""
    if len(targets) != batch.n_dialogs:
        raise ValueError(f"expected {batch.n_dialogs} targets, got {len(targets)}")
    y = []
    for target, d in zip(targets, range(batch.n_dialogs)):
        start, end = batch.row_offsets[d], batch.row_offsets[d + 1]
        for span, _mi, _s, _e in batch.candidates[start:end]:
            y.append(int(span.strip() == target) if target != NONE else 0)
    return np.asarray(y, dtype=int)


# ------------------------------------------------- encoder score-table join

# Encoder score-table integration: the default scoring path joins the
# fine-tuned encoder's per-candidate scores from a plain CSV written by
# `bert_span_scorer.py`. This module keeps importing nothing from torch or
# transformers; `--classic` is the explicit 28-column fallback.
BERT_SCORES_FLAG = "--bert-scores"
BERT_VAL_SCORES_FLAG = "--bert-val-scores"
BERT_MODEL_FLAG = "--bert-model"
SAVE_ARTIFACTS_FLAG = "--save-artifacts"
CLASSIC_FLAG = "--classic"
ROLE_MARKERS_FLAG = "--role-markers"
MLFLOW_FLAG = "--mlflow"
TRAIN_ONLY_FLAG = "--train-only"
SKIP_SELFCHECK_FLAG = "--skip-selfcheck"
SELFCHECK_FLAG = "--selfcheck"
DEFAULT_BERT_SCORES = os.path.join("scores", "tiny2_oof_train.csv")
BUNDLE_SCHEMA = "price-prediction-bundle-v2"
DEFAULT_MODEL_FAMILY = "sklearn_histgb"
CLASSIFIER_FORBIDDEN_IMPORTS = ("torch", "transformers")
BUNDLE_MANIFEST = "manifest.json"
BUNDLE_CLASSIFIER = "classifier.joblib"
BUNDLE_ENCODER = "encoder.pt"
KNOWN_ENCODERS = ("tiny2", "modernbert")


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


def join_scores(batch, table: pd.DataFrame, column: str = SCORE_COLUMN) -> np.ndarray:
    """One score per generated candidate, row-aligned with the DialogBatch.

    Rows are looked up by candidate location, not by position, so a table
    written in a different order still joins correctly. A candidate with no
    record stops the run naming its location rather than being imputed.
    """
    try:
        return align_external_scores(batch, table.itertuples(), column,
                                     source="score-table")
    except MissingScoreError as exc:
        raise MissingScoreError(str(exc)) from exc


_VALUE_FLAGS = (BERT_SCORES_FLAG, BERT_VAL_SCORES_FLAG, BERT_MODEL_FLAG,
                SAVE_ARTIFACTS_FLAG)
_BOOL_FLAGS = (CLASSIC_FLAG, ROLE_MARKERS_FLAG, MLFLOW_FLAG, TRAIN_ONLY_FLAG,
               SKIP_SELFCHECK_FLAG, SELFCHECK_FLAG)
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
                f"or pass --classic for the 28-column fallback.")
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
        if opts.get(ROLE_MARKERS_FLAG):
            conflicts.append(ROLE_MARKERS_FLAG)
        if conflicts:
            raise SystemExit(f"{CLASSIC_FLAG} conflicts with {', '.join(conflicts)}")
        return {"classic": True, "scores_path": None, "val_scores_path": None,
                "encoder_name": None, "encoder_model_path": None, "save_dir": None,
                "role_markers": False}
    if save_dir is not None and not train_only:
        raise SystemExit(f"{SAVE_ARTIFACTS_FLAG} is supported only with --train-only")
    if opts.get(ROLE_MARKERS_FLAG) and save_dir is None:
        raise SystemExit(f"{ROLE_MARKERS_FLAG} requires {SAVE_ARTIFACTS_FLAG}")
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
            "encoder_model_path": encoder_model_path, "save_dir": save_dir,
            "role_markers": bool(opts.get(ROLE_MARKERS_FLAG))}


def _pkg_version(name: str):
    """Installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def assert_classifier_runtime_boundary() -> None:
    """Enforce the CPU-only, torch-free boundary for classifier paths.

    Optional boosting libraries are permitted and are not rejected here.
    Classifier paths must never import torch or transformers.
    """
    imported = [name for name in CLASSIFIER_FORBIDDEN_IMPORTS
                if name in sys.modules]
    assert not imported, (
        f"classifier paths must stay torch-free and CPU-only; "
        f"imported {sorted(imported)}")


def save_artifact_bundle(out_dir: str, *, model, feature_state: dict,
                         style_pref: dict, feature_names: list,
                         active_blocks: list, threshold: float,
                         encoder_name: str, encoder_model_path: str,
                         role_markers: bool = False) -> dict:
    """Write a self-contained v2 prediction bundle atomically.

    All inputs are validated before the target directory is touched, so a
    missing or invalid input cannot leave a partial bundle behind.
    """
    if not str(out_dir).strip():
        raise ValueError("artifact output directory must be non-empty")
    if encoder_name not in KNOWN_ENCODERS:
        raise ValueError(
            f"unknown encoder {encoder_name!r}; expected one of {list(KNOWN_ENCODERS)}")
    if not isinstance(role_markers, bool):
        raise ValueError(f"role_markers must be a boolean, got {role_markers!r}")
    if not os.path.isfile(encoder_model_path):
        raise FileNotFoundError(
            f"encoder checkpoint not found at {encoder_model_path}")
    if not isinstance(feature_state, dict) or set(feature_state) != {
            "vocab", "priors", "providers"}:
        raise ValueError("feature_state must hold exactly vocab, priors, providers")
    vocab = feature_state["vocab"]
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("candidate vocabulary must be a non-empty list")
    if not isinstance(feature_state["priors"], dict):
        raise ValueError("feature_state['priors'] must be a mapping")
    expected = active_columns(active_blocks)
    if list(feature_names) != expected:
        raise ValueError(
            f"feature order mismatch: expected {expected}, got {list(feature_names)}")
    validate_provider_states(active_blocks, feature_state["providers"])
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")

    bundle = {
        "gbm": model,
        "feature_names": list(feature_names),
        "threshold": threshold,
        "feature_state": {
            "vocab": list(vocab),
            "priors": feature_state["priors"],
            "providers": feature_state["providers"],
        },
        "style_pref": style_pref,
    }
    manifest = {
        "schema_version": BUNDLE_SCHEMA,
        "model_family": DEFAULT_MODEL_FAMILY,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(feature_names),
        "blocks": block_manifest(active_blocks),
        "threshold": threshold,
        "encoder": {"name": encoder_name, "model_file": BUNDLE_ENCODER,
                    **(({"role_markers": True}) if role_markers else {})},
        "vocabulary": list(vocab),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": _pkg_version("scikit-learn"),
            "joblib": joblib.__version__,
            "pymorphy3": _pkg_version("pymorphy3"),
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

# --------------------------------------------------------- mlflow tracking

# Optional integration (classifier-deal-closure follow-up): `--mlflow` on the
# command line records one run per `python classifier.py` execution in the
# machine's tracking store. mlflow is imported lazily and only when the flag
# is passed, so classifier.py keeps its CPU-only, torch-free runtime while
# optional boosting libraries remain permitted.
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

def selfcheck(include_val_recall: bool = True) -> None:
    """Feature, metric, reconciliation, CLI, and bundle contract checks."""
    print("== selfcheck ==")
    assert_classifier_runtime_boundary()
    feat.selfcheck()
    train = cr.load_split("train")
    vocab = cr.mine_word_vocab(train)
    wp = cr.build_word_pattern(vocab)
    tp = cr.build_tail_pattern(vocab)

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

    # classifier encoder score-table guard fixtures
    guard_table = pd.DataFrame([
        {"chat_id": "c1", "msg_index": 0, "span_start": 0, "span_end": 1,
         "score": 0.5, "fold": 0, "encoder": "fixture"}])
    check_val_table_encoder(guard_table, "fixture-val.csv", "fixture")
    try:
        check_val_table_encoder(
            guard_table.assign(encoder="modernbert"), "fixture-val.csv", "fixture")
    except AssertionError as exc:
        assert "modernbert" in str(exc) and "fixture" in str(exc), str(exc)
    else:
        raise AssertionError("a val table from another encoder must be refused")
    try:
        check_val_table_encoder(
            guard_table.assign(encoder=None), "fixture-val.csv", "fixture")
    except AssertionError:
        pass
    else:
        raise AssertionError("a val table with missing encoder must be refused")
    print("  val score table encoder guard  OK")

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
            _expect_cli_error(["--classic", "--role-markers"], True,
                              "--classic", "--role-markers")
            _expect_cli_error(["--role-markers"], True,
                              "--role-markers", "--save-artifacts")
            _expect_cli_error(["--role-markers", "--train-only"], False,
                              "--role-markers", "--save-artifacts")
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
            assert cfg_save["role_markers"] is False
            cfg_save_role = resolve_scoring_config(
                parse_cli(["--train-only", "--save-artifacts", out_dir,
                           "--bert-model", ckpt, "--role-markers"]),
                train_only=True)
            assert cfg_save_role["encoder_model_path"] == ckpt
            assert cfg_save_role["role_markers"] is True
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

    # v2 bundle save/provider round-trip on a dummy checkpoint
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "enc.pt")
        with open(ckpt, "wb") as fh:
            fh.write(b"")
        active, _ = resolve_blocks(encoder_available=True)
        names = active_columns(active)
        feature_state = {
            "vocab": ["13 тысяч"],
            "priors": {"Goods": 2000.0},
            "providers": {
                "context_score": {"vectorizer": {}, "classifier": {}},
                "dialog_prior": {"vectorizer": {}, "classifier": {}},
            },
        }
        bundle_dir = os.path.join(td, "bundle")
        manifest = save_artifact_bundle(
            bundle_dir,
            model=types.SimpleNamespace(n_features_in_=len(names)),
            feature_state=feature_state,
            style_pref={}, feature_names=names, active_blocks=active,
            threshold=0.3, encoder_name="tiny2", encoder_model_path=ckpt)
        assert manifest["schema_version"] == BUNDLE_SCHEMA == "price-prediction-bundle-v2"
        assert manifest["model_family"] == DEFAULT_MODEL_FAMILY == "sklearn_histgb"
        pymorphy_version = _pkg_version("pymorphy3")
        assert pymorphy_version, "pymorphy3 must be installed and recorded"
        assert manifest["library_versions"]["pymorphy3"] == pymorphy_version
        default_model = fit_final_gbm(
            pd.DataFrame({"x": [0.0, 1.0]}), np.array([0, 1]))
        assert isinstance(default_model, HistGradientBoostingClassifier)
        assert manifest["blocks"] == block_manifest(active)
        assert "role_markers" not in manifest["encoder"]
        loaded = joblib.load(os.path.join(bundle_dir, BUNDLE_CLASSIFIER))
        assert set(loaded) == {"gbm", "feature_names", "threshold",
                               "feature_state", "style_pref"}
        assert loaded["feature_state"]["providers"] == feature_state["providers"]
        role_bundle_dir = os.path.join(td, "bundle-role")
        role_manifest = save_artifact_bundle(
            role_bundle_dir,
            model=types.SimpleNamespace(n_features_in_=len(names)),
            feature_state=feature_state,
            style_pref={}, feature_names=names, active_blocks=active,
            threshold=0.3, encoder_name="tiny2", encoder_model_path=ckpt,
            role_markers=True)
        assert role_manifest["encoder"]["role_markers"] is True
        role_loaded = joblib.load(os.path.join(role_bundle_dir, BUNDLE_CLASSIFIER))
        assert set(role_loaded) == set(loaded)
        print("  v2 bundle save and provider state round-trip "
              "(role_markers default off / explicit on)  OK")

    print("selfcheck OK")

def main(train_only: bool = False) -> None:
    assert_classifier_runtime_boundary()

    opts = parse_cli(sys.argv[1:])
    if opts[SELFCHECK_FLAG]:
        selfcheck(include_val_recall=True)
        return
    train_only = train_only or bool(opts[TRAIN_ONLY_FLAG])
    cfg = resolve_scoring_config(opts, train_only)
    save_dir = cfg["save_dir"]
    encoder_model_path = cfg["encoder_model_path"]
    if SKIP_SELFCHECK_FLAG not in sys.argv:
        selfcheck(include_val_recall=(save_dir is None))
    mlflow_enabled = MLFLOW_FLAG in sys.argv

    train = cr.load_split("train")
    vocab = cr.mine_word_vocab(train)
    priors = feat.mine_vertical_priors(train)
    style_pref = mine_style_preference(train)
    resources = FeatureResources(vocab=list(vocab), priors=priors)
    train_batch = feat.prepare_dialogs(train, list(vocab))
    targets = [str(row.target).strip() for row in train.itertuples()]
    y_train = _candidate_labels(train_batch, targets)
    y_dialog = np.array([int(t != NONE) for t in targets])
    labels = {"candidate": y_train, "dialog": y_dialog}
    train_chats = train_batch.candidate_chats
    train_spans = train_batch.candidate_spans
    print(f"\n[train] candidates={train_batch.n_candidates} positives={int(y_train.sum())} "
          f"dialogs={train.chat_id.nunique()}")

    groups = np.array([c for c in train_chats])
    splits = list(GroupKFold(n_splits=FOLDS).split(
        np.arange(train_batch.n_candidates), y_train, groups))
    for tr, te in splits:
        assert not (set(groups[tr]) & set(groups[te])), "chat leaked across folds"

    score_table, scores_path, encoder_name = None, None, None
    external_train = None
    encoder_available = not cfg["classic"]
    if encoder_available:
        scores_path = cfg["scores_path"]
        encoder_name = cfg["encoder_name"]
        score_table = load_score_table(scores_path)
        if score_table.encoder.nunique() != 1:
            raise AssertionError(
                f"score table {scores_path} mixes encoders "
                f"{sorted(score_table.encoder.unique())}")
        mine_folds = {str(k): v for k, v in dialog_fold_map(train.chat_id).items()}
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
        joined = join_scores(train_batch, score_table)
        assert len(joined) == train_batch.n_candidates, (
            "score table row count must equal the candidate count the classifier builds")
        external_train = {SCORE_COLUMN: joined}
        print(f"[train] joined {len(score_table)} encoder scores "
              f"({encoder_name}) from {scores_path}")

    X_train, active_blocks, skipped_blocks = feat.build_oof_matrix(
        train_batch, resources, labels, splits,
        encoder_available=encoder_available,
        external_scores=external_train)
    assert len(X_train) == train_batch.n_candidates
    print(f"[train] feature matrix = {X_train.shape[1]} columns; "
          f"encoder_score = {encoder_name or 'none'}")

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

    gold = {row.chat_id: str(row.target).strip() for row in train.itertuples()}
    verticals = {row.chat_id: row.vertical for row in train.itertuples()}
    dialog_scores = {c: [] for c in gold}
    dialog_scores.update(group_runs(train_chats, oof, train_spans))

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
            provider_states, _, _ = feat.fit_full_providers(
                train_batch, resources, labels, encoder_available=encoder_available)
            final = fit_final_gbm(X_train, y_train)
            feature_state = {
                "vocab": list(vocab),
                "priors": priors,
                "providers": provider_states,
            }
            manifest = save_artifact_bundle(
                save_dir, model=final, feature_state=feature_state,
                style_pref=style_pref, feature_names=list(X_train.columns),
                active_blocks=active_blocks, threshold=thr,
                encoder_name=encoder_name,
                encoder_model_path=encoder_model_path,
                role_markers=cfg["role_markers"])
            print(f"[artifacts] wrote bundle to {save_dir} "
                  f"(features={len(manifest['feature_names'])}, "
                  f"encoder={manifest['encoder']['name']}, "
                  f"role_markers={manifest['encoder'].get('role_markers', False)}, "
                  f"thr={thr:.6f})")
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

    final = fit_final_gbm(X_train, y_train)
    val = cr.load_split("val")
    val_batch = feat.prepare_dialogs(val, list(vocab))
    provider_states, _, _ = feat.fit_full_providers(
        train_batch, resources, labels, encoder_available=encoder_available)
    val_external = None
    if score_table is not None:
        val_scores_path = cfg["val_scores_path"]
        val_table = load_score_table(val_scores_path)
        check_val_table_encoder(val_table, val_scores_path, encoder_name)
        joined_val = join_scores(val_batch, val_table)
        val_external = {SCORE_COLUMN: joined_val}
        print(f"[val] joined {len(val_table)} encoder scores from {val_scores_path}")
    X_val, active_val, skipped_val = feat.build_eval_matrix(
        val_batch, resources, provider_states,
        encoder_available=(score_table is not None),
        external_scores=val_external)
    assert active_columns(active_val) == active_columns(active_blocks)
    assert X_val.shape[1] == X_train.shape[1]
    val_scores = final.predict_proba(X_val)[:, 1]
    assert val_scores.min() >= 0.0 and val_scores.max() <= 1.0
    val_chats = val_batch.candidate_chats
    val_spans = val_batch.candidate_spans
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
    main()
