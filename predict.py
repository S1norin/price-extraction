"""Batch prediction for the Avito buyer-price pipeline.

Loads one self-contained artifact bundle (`manifest.json`, `classifier.joblib`,
`encoder.pt`), builds candidates and the existing feature matrix without
reading any target column, scores candidates live with the fine-tuned encoder,
applies the saved final GBM with the frozen global threshold and style
reconciliation, and writes the task's `answer.csv` format.

The training path in `classifier.py` remains sklearn-only and torch-free; this
module is the runtime boundary that imports `bert_span_scorer.py` lazily.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time

import joblib
import numpy as np
import pandas as pd

import bert_span_scorer as bss
import candidate_recall as cr
import classifier as clf


# --------------------------------------------------------------- bundle I/O

def _expected_features() -> list[str]:
    return list(clf.FEATURES) + list(clf.STAGE2_FEATURES) + [clf.SCORE_COLUMN]


def validate_manifest_fields(manifest: dict, manifest_path: str = "manifest.json") -> dict:
    """Validate manifest fields and return the normalized manifest."""
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: manifest must be a JSON object")
    schema = manifest.get("schema_version")
    if schema != clf.BUNDLE_SCHEMA:
        raise ValueError(
            f"{manifest_path}: unsupported schema_version {schema!r}; "
            f"expected {clf.BUNDLE_SCHEMA!r}")
    expected = _expected_features()
    names = manifest.get("feature_names")
    if not isinstance(names, list) or list(names) != expected:
        raise ValueError(
            f"{manifest_path}: feature_names mismatch; expected the {len(expected)} "
            f"ordered features {expected}, got {names!r}")
    threshold = manifest.get("threshold")
    if (not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
            or not math.isfinite(float(threshold))):
        raise ValueError(
            f"{manifest_path}: threshold missing or invalid: {threshold!r}")
    encoder = manifest.get("encoder")
    if not isinstance(encoder, dict):
        raise ValueError(f"{manifest_path}: encoder field missing or invalid")
    encoder_name = encoder.get("name")
    if encoder_name not in bss.ENCODERS:
        raise ValueError(
            f"{manifest_path}: encoder.name {encoder_name!r} is unknown; "
            f"expected one of {sorted(bss.ENCODERS)}")
    model_file = encoder.get("model_file", clf.BUNDLE_ENCODER)
    if not isinstance(model_file, str) or not model_file:
        raise ValueError(f"{manifest_path}: encoder.model_file missing or invalid")
    vocab = manifest.get("vocabulary")
    if not isinstance(vocab, list) or not vocab or not all(isinstance(v, str) and v for v in vocab):
        raise ValueError(f"{manifest_path}: vocabulary missing, empty, or not a string list")
    return {
        "schema_version": schema,
        "feature_names": list(names),
        "threshold": float(threshold),
        "encoder": {"name": encoder_name, "model_file": model_file},
        "vocabulary": list(vocab),
        "library_versions": manifest.get("library_versions", {}),
    }


def validate_bundle_consistency(manifest: dict, bundle: dict,
                                manifest_path: str, classifier_path: str) -> None:
    """Refuse a manifest that disagrees with the pickled classifier state."""
    if not isinstance(bundle, dict):
        raise ValueError(f"{classifier_path}: classifier artifact must be a mapping")
    required = {"gbm", "context_model", "dialog_model", "priors",
                "style_pref", "vocab", "feature_names", "threshold"}
    missing = sorted(required - set(bundle))
    if missing:
        raise ValueError(
            f"{classifier_path}: classifier artifact missing key(s) {missing}")
    if list(bundle["feature_names"]) != list(manifest["feature_names"]):
        raise ValueError(
            f"manifest/joblib disagreement on feature_names: "
            f"{manifest_path} has {manifest['feature_names']!r}, "
            f"{classifier_path} has {bundle['feature_names']!r}")
    if list(bundle["vocab"]) != list(manifest["vocabulary"]):
        raise ValueError(
            f"manifest/joblib disagreement on vocabulary between "
            f"{manifest_path} and {classifier_path}")
    try:
        b_thr = float(bundle["threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{classifier_path}: invalid threshold {bundle['threshold']!r}") from exc
    if abs(b_thr - float(manifest["threshold"])) > 1e-12:
        raise ValueError(
            f"manifest/joblib disagreement on threshold: "
            f"{manifest_path} has {manifest['threshold']!r}, "
            f"{classifier_path} has {bundle['threshold']!r}")
    for key in ("context_model", "dialog_model"):
        model = bundle[key]
        if (not isinstance(model, dict)
                or "vectorizer" not in model or "classifier" not in model):
            raise ValueError(
                f"{classifier_path}: {key} must be a mapping with vectorizer and classifier")
    gbm = bundle["gbm"]
    n_features = getattr(gbm, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(manifest["feature_names"]):
        raise ValueError(
            f"{classifier_path}: gbm expects {int(n_features)} features but "
            f"{manifest_path} lists {len(manifest['feature_names'])}")


def load_bundle(artifacts_dir: str) -> tuple[dict, dict, str]:
    """Load and validate one self-contained prediction bundle."""
    artifacts_dir = os.path.abspath(artifacts_dir)
    if not os.path.isdir(artifacts_dir):
        raise FileNotFoundError(f"artifact bundle directory not found: {artifacts_dir}")
    manifest_path = os.path.join(artifacts_dir, clf.BUNDLE_MANIFEST)
    classifier_path = os.path.join(artifacts_dir, clf.BUNDLE_CLASSIFIER)
    encoder_path = os.path.join(artifacts_dir, clf.BUNDLE_ENCODER)
    for path in (manifest_path, classifier_path, encoder_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"artifact bundle {artifacts_dir} missing member: {path}")
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            raw_manifest = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{manifest_path}: invalid JSON: {exc}") from exc
    manifest = validate_manifest_fields(raw_manifest, manifest_path)
    actual_encoder_path = os.path.join(artifacts_dir, manifest["encoder"]["model_file"])
    if not os.path.isfile(actual_encoder_path):
        raise FileNotFoundError(
            f"encoder checkpoint missing: {actual_encoder_path} "
            f"(named in {manifest_path})")
    try:
        bundle = joblib.load(classifier_path)
    except Exception as exc:
        raise ValueError(f"{classifier_path}: failed to load classifier artifact: {exc}") from exc
    validate_bundle_consistency(manifest, bundle, manifest_path, classifier_path)
    return manifest, bundle, actual_encoder_path


# ------------------------------------------------------------ input parsing

def load_unlabeled_csv(path: str) -> pd.DataFrame:
    """Read an unlabeled split, ignoring any target column."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input CSV not found: {path}")
    df = pd.read_csv(path, dtype={"chat_id": str})
    need = {"chat_id", "vertical", "payload"}
    missing = sorted(need - set(df.columns))
    if missing:
        raise ValueError(
            f"input {path} missing required column(s) {missing}; "
            f"expected chat_id, vertical, payload")
    if df["chat_id"].isna().any() or (df["chat_id"].astype(str).str.len() == 0).any():
        raise ValueError(f"input {path} has empty or missing chat_id")
    if df["vertical"].isna().any() or (df["vertical"].astype(str).str.len() == 0).any():
        raise ValueError(f"input {path} has empty or missing vertical")
    msgs = []
    for i, payload in enumerate(df["payload"]):
        try:
            parsed = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"input {path}: invalid JSON payload at row {i + 1}: {exc}") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"input {path}: payload at row {i + 1} must be a JSON array")
        msgs.append(parsed)
    out = pd.DataFrame({
        "chat_id": df["chat_id"].astype(str).tolist(),
        "vertical": df["vertical"].tolist(),
        "msgs": msgs,
    })
    return out


# ------------------------------------------------------- feature construction

def build_candidate_rows(df: pd.DataFrame, word_pattern, tail_pattern,
                         priors: dict) -> dict:
    """Build the 31-feature base rows for an unlabeled DataFrame.

    This mirrors `classifier.build_dataset` without the target column: the
    same candidate generator, feature function, context windows, and dialog
    texts are used, with rows kept in dialog order.
    """
    rows, chats, spans, keys, contexts, dialog_texts, dialog_sizes = [], [], [], [], [], [], []
    for row in df.itertuples():
        msgs = row.msgs
        cands = cr.dialog_candidates_pos(msgs, word_pattern, tail_pattern)
        prior = priors.get(row.vertical)
        feats = clf.dialog_features(msgs, cands, prior, word_pattern)
        for (span, mi, s, e) in cands:
            text = msgs[mi].get("text", "") or ""
            contexts.append(clf.candidate_context(text, s, e))
        dialog_texts.append(clf.dialog_text(msgs))
        dialog_sizes.append(len(cands))
        for (span, mi, s, e), feat in zip(cands, feats):
            rows.append(feat)
            chats.append(str(row.chat_id))
            spans.append(span)
            keys.append((str(row.chat_id), int(mi), int(s), int(e)))
    X = pd.DataFrame(rows, columns=clf.FEATURES)
    return {
        "X": X,
        "chats": chats,
        "spans": spans,
        "keys": keys,
        "contexts": contexts,
        "dialog_texts": dialog_texts,
        "dialog_sizes": dialog_sizes,
    }


def add_stage2_features(base: dict, bundle: dict) -> pd.DataFrame:
    """Append saved context_score and dialog_prior columns to the base matrix."""
    X = base["X"]
    if len(X) == 0:
        return pd.DataFrame(columns=list(clf.FEATURES) + list(clf.STAGE2_FEATURES))
    contexts = base["contexts"]
    dialog_texts = base["dialog_texts"]
    sizes = base["dialog_sizes"]
    assert len(contexts) == len(X) and sum(sizes) == len(contexts)
    ctx = clf.apply_context_fullfit(bundle["context_model"], contexts)
    dlg = clf.apply_dialog_prior_fullfit(bundle["dialog_model"], dialog_texts)
    return clf.add_stage2(X, ctx, dlg, sizes)


def attach_encoder_scores(X: pd.DataFrame, keys: list, score_rows: list[dict],
                          feature_names: list[str]) -> pd.DataFrame:
    """Join live encoder rows by candidate location; refuse missing/extra rows."""
    lookup: dict = {}
    for r in score_rows:
        key = (str(r["chat_id"]), int(r["msg_index"]),
               int(r["span_start"]), int(r["span_end"]))
        value = float(r["score"])
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"live encoder score out of [0, 1] at {key}: {value}")
        # Two span forms can share one location (for example a non-breaking
        # and a space-joined digit run); score_examples emits one row per span,
        # and the score-table writer keeps the first row per location. Match
        # that rule so live prediction joins the same score the training path
        # would have used.
        if key not in lookup:
            lookup[key] = value
    missing = [k for k in keys if k not in lookup]
    if missing:
        raise RuntimeError(
            f"missing live encoder score for candidate at {missing[0]} "
            f"(total missing: {len(missing)}); refusing to impute a score")
    extra = sorted(set(lookup) - set(keys))
    if extra:
        raise RuntimeError(
            f"live encoder returned {len(extra)} score row(s) not matching candidates: "
            f"{extra[:3]}")
    scores = np.asarray([lookup[k] for k in keys], dtype=float)
    out = clf.add_encoder_score(X, scores)
    if list(out.columns) != list(feature_names):
        raise ValueError(
            f"prediction feature order mismatch: expected {list(feature_names)}, "
            f"got {list(out.columns)}")
    return out


def select_answers(chats: list, probs, spans: list, chat_ids: list,
                   threshold: float, style_pref: dict) -> dict:
    """Build per-dialog candidate scores and apply frozen-threshold selection."""
    chat_ids = [str(c) for c in chat_ids]
    chats = [str(c) for c in chats]
    dialog_scores = {c: [] for c in chat_ids}
    dialog_scores.update(clf.group_runs(chats, [float(p) for p in probs], list(spans)))
    answers = clf.pick_answers(dialog_scores, float(threshold), style_pref)
    missing = [c for c in chat_ids if c not in answers]
    if missing:
        raise RuntimeError(f"internal error: no answer produced for chat_id {missing[0]}")
    return answers


# --------------------------------------------------------------- prediction

def predict_dialogs(df: pd.DataFrame, manifest: dict, bundle: dict,
                    encoder_path: str, device: str | None = None,
                    log=print) -> tuple[dict, dict]:
    """Run the full label-free prediction path on an input DataFrame."""
    t0 = time.perf_counter()
    wp = cr.build_word_pattern(manifest["vocabulary"])
    tp = cr.build_tail_pattern(manifest["vocabulary"])
    base = build_candidate_rows(df, wp, tp, bundle["priors"])
    X = add_stage2_features(base, bundle)

    encoder_name = manifest["encoder"]["name"]
    resolved = bss.resolve_device(device)
    model = bss.load_model(encoder_name, encoder_path, resolved)
    score_rows = bss.score_dialogs(
        df, wp, tp, encoder_name, model_path=None, device=resolved,
        fold=-1, log=log, split_label="input", model=model)
    X = attach_encoder_scores(X, base["keys"], score_rows, manifest["feature_names"])

    if len(X):
        probs = bundle["gbm"].predict_proba(X)[:, 1]
    else:
        probs = np.asarray([], dtype=float)
    chat_ids = [str(c) for c in df["chat_id"]]
    answers = select_answers(base["chats"], probs, base["spans"], chat_ids,
                             manifest["threshold"], bundle["style_pref"])
    info = {
        "dialogs": len(chat_ids),
        "candidates": len(X),
        "encoder": encoder_name,
        "device": resolved,
        "model_path": encoder_path,
        "elapsed_s": time.perf_counter() - t0,
    }
    return answers, info


def write_answers(output_path: str, chat_ids: list, answers: dict) -> int:
    """Write the task's UTF-8 comma-delimited answer CSV."""
    rows = []
    for cid in [str(c) for c in chat_ids]:
        if cid not in answers:
            raise KeyError(f"no answer generated for chat_id {cid}")
        answer = answers[cid]
        if answer is None or str(answer) == "":
            raise ValueError(f"empty answer for chat_id {cid}")
        rows.append((cid, str(answer)))
    parent = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter=",", quoting=csv.QUOTE_MINIMAL,
                            lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(rows)
    return len(rows)


def run_batch(input_path: str, output_path: str, artifacts_dir: str,
              device: str | None = None, log=print) -> tuple[dict, dict]:
    """Load a bundle, predict one CSV, and write the answer CSV."""
    manifest, bundle, encoder_path = load_bundle(artifacts_dir)
    df = load_unlabeled_csv(input_path)
    answers, info = predict_dialogs(df, manifest, bundle, encoder_path,
                                    device=device, log=log)
    n = write_answers(output_path, [str(c) for c in df["chat_id"]], answers)
    info.update(output=output_path, rows=n,
                features=len(manifest["feature_names"]))
    log(f"[predict] rows={n} dialogs={info['dialogs']} candidates={info['candidates']} "
        f"encoder={info['encoder']} checkpoint={os.path.basename(encoder_path)} "
        f"features={info['features']} device={info['device']} "
        f"elapsed={info['elapsed_s']:.1f}s")
    return answers, info


# ---------------------------------------------------------------- selfcheck

def selfcheck() -> None:
    """Lightweight checks for manifest, feature, join, and CSV contracts."""
    print("== predict selfcheck ==")
    expected = _expected_features()
    assert len(expected) == 34, "expected 34 feature columns"

    # manifest field guards (no torch / no model needed)
    good_manifest = {
        "schema_version": clf.BUNDLE_SCHEMA,
        "feature_names": expected,
        "threshold": 0.3,
        "encoder": {"name": "tiny2", "model_file": clf.BUNDLE_ENCODER},
        "vocabulary": ["13 тысяч"],
        "library_versions": {},
    }
    normalized = validate_manifest_fields(good_manifest, "test-manifest.json")
    assert normalized["threshold"] == 0.3
    for bad, field in (
        ({**good_manifest, "schema_version": "wrong"}, "schema_version"),
        ({**good_manifest, "feature_names": expected[:-1]}, "feature_names"),
        ({**good_manifest, "threshold": None}, "threshold"),
        ({**good_manifest, "encoder": {"name": "bogus"}}, "encoder"),
        ({**good_manifest, "vocabulary": []}, "vocabulary"),
    ):
        try:
            validate_manifest_fields(bad, "test-manifest.json")
        except ValueError as exc:
            assert field in str(exc), f"manifest error should name {field}: {exc}"
        else:
            raise AssertionError(f"manifest guard missing for {field}")
    with tempfile.TemporaryDirectory() as td:
        try:
            load_bundle(td)
        except FileNotFoundError as exc:
            assert "manifest.json" in str(exc), f"missing member error should name file: {exc}"
        else:
            raise AssertionError("load_bundle accepted a directory with no bundle members")
    print("  manifest schema/order/threshold/encoder/vocabulary guards  OK")

    # input parsing ignores any target column
    rows = [
        {
            "chat_id": "001", "vertical": "Goods",
            "payload": json.dumps([{"side": False, "text": "Здравствуйте!"}]),
            "target": "13 тысяч",
        },
        {
            "chat_id": "002", "vertical": "Goods",
            "payload": json.dumps([
                {"side": False, "text": "За 12,5к заберу."},
                {"side": False, "text": "Ну максимум 13 тысяч."},
            ]),
            "target": "13 тысяч",
        },
    ]
    with tempfile.TemporaryDirectory() as td:
        p_with = os.path.join(td, "with_target.csv")
        p_without = os.path.join(td, "without_target.csv")
        pd.DataFrame(rows).to_csv(p_with, index=False)
        pd.DataFrame([{k: v for k, v in r.items() if k != "target"} for r in rows]).to_csv(
            p_without, index=False)
        df_with = load_unlabeled_csv(p_with)
        df_without = load_unlabeled_csv(p_without)
        assert list(df_with.columns) == ["chat_id", "vertical", "msgs"]
        assert "target" not in df_with.columns
        assert df_with.to_dict("records") == df_without.to_dict("records")
        print("  target column is ignored; chat_id stays a string  OK")

        vocab = sorted(set(cr.WORD_FALLBACK), key=len, reverse=True)
        wp = cr.build_word_pattern(vocab)
        tp = cr.build_tail_pattern(vocab)
        base = build_candidate_rows(df_with, wp, tp, {"Goods": 2000.0})
        base_without = build_candidate_rows(df_without, wp, tp, {"Goods": 2000.0})
        assert base["keys"] == base_without["keys"]
        assert base["X"].equals(base_without["X"])
        assert base["X"].columns.tolist() == list(clf.FEATURES)
        assert len(base["keys"]) > 0, "fixture must have candidates"
        print("  label-free feature rows match whether target is present  OK")

        # missing live encoder score refuses the dialog
        try:
            attach_encoder_scores(base["X"], base["keys"], [], expected)
        except RuntimeError as exc:
            assert "missing live encoder score" in str(exc)
        else:
            raise AssertionError("missing encoder score was not refused")
        print("  missing live encoder score refuses candidate join  OK")

        # candidate-less dialog answers NONE
        answers = select_answers(base["chats"], [0.9] * len(base["keys"]),
                                 base["spans"], ["001", "002"],
                                 threshold=0.3, style_pref={})
        assert answers["001"] == clf.NONE, answers
        assert answers["002"] in base["spans"], answers
        print("  candidate-less dialog answers NONE  OK")

        # CSV writer preserves comma prices and exact header
        out = os.path.join(td, "answer.csv")
        n = write_answers(out, ["007"], {"007": "12,5к"})
        assert n == 1
        with open(out, encoding="utf-8", newline="") as fh:
            parsed = list(csv.reader(fh))
        assert parsed[0] == ["chat_id", "target_price"]
        assert parsed[1] == ["007", "12,5к"], parsed
        raw = open(out, encoding="utf-8").read()
        assert '"12,5к"' in raw, "comma price must be quoted in the CSV"
        print("  answer.csv header, string chat_id, comma quote  OK")

    print("predict selfcheck OK")


# ---------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch prediction from a self-contained artifact bundle")
    parser.add_argument("--input", help="input CSV with chat_id, vertical, payload")
    parser.add_argument("--output", help="output CSV path (chat_id,target_price)")
    parser.add_argument("--artifacts", help="artifact bundle directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="encoder device (default: auto, CUDA if available else CPU)")
    parser.add_argument("--selfcheck", action="store_true",
                        help="run selfchecks and exit")
    parser.add_argument("--skip-selfcheck", action="store_true",
                        help="skip the built-in selfchecks before prediction")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.selfcheck:
        selfcheck()
        return
    if not args.skip_selfcheck:
        selfcheck()
    missing = [flag for flag, val in (
        ("--input", args.input),
        ("--output", args.output),
        ("--artifacts", args.artifacts),
    ) if not val]
    if missing:
        raise SystemExit(f"missing required option(s): {', '.join(missing)}")
    run_batch(args.input, args.output, args.artifacts,
              device=args.device, log=print)


if __name__ == "__main__":
    main()
