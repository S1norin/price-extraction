"""Batch prediction for the Avito buyer-price pipeline.

Loads one self-contained artifact bundle (`manifest.json`, `classifier.joblib`,
`encoder.pt`), builds candidates and the existing feature matrix without
reading any target column, scores candidates live with the fine-tuned encoder,
applies the saved final GBM with the frozen global threshold and style
reconciliation, and writes the task's `answer.csv` format.

The training path in `classifier.py` remains sklearn-only and torch-free; this
module is the runtime boundary that imports `bert_span_scorer.py` and scores
the live encoder.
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
import types

import joblib
import numpy as np
import pandas as pd

import bert_span_scorer as bss
import candidate_recall as cr
import classifier as clf
import features as feat


# --------------------------------------------------------------- bundle I/O

def _expected_blocks() -> list:
    active, _ = feat.resolve_blocks(encoder_available=True)
    return feat.block_manifest(active)


def _validate_manifest_blocks(blocks, manifest_path: str) -> None:
    expected = _expected_blocks()
    if not isinstance(blocks, list):
        raise ValueError(f"{manifest_path}: blocks field missing or invalid")
    if len(blocks) != len(expected):
        raise ValueError(
            f"{manifest_path}: blocks mismatch; expected {len(expected)} blocks "
            f"{[b['id'] for b in expected]}, got {blocks!r}")
    for i, (got, exp) in enumerate(zip(blocks, expected)):
        if not isinstance(got, dict):
            raise ValueError(f"{manifest_path}: blocks[{i}] must be a JSON object")
        if got.get("id") != exp["id"]:
            raise ValueError(
                f"{manifest_path}: blocks[{i}].id mismatch: expected "
                f"{exp['id']!r}, got {got.get('id')!r}")
        for field in ("version", "stage", "columns"):
            if got.get(field) != exp[field]:
                raise ValueError(
                    f"{manifest_path}: block {exp['id']!r} {field} mismatch: "
                    f"expected {exp[field]!r}, got {got.get(field)!r}")


def validate_manifest_fields(manifest: dict, manifest_path: str = "manifest.json") -> dict:
    """Validate manifest fields and return the normalized manifest."""
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: manifest must be a JSON object")
    schema = manifest.get("schema_version")
    if schema == "price-prediction-bundle-v1":
        raise ValueError(
            f"{manifest_path}: schema_version {schema!r} is no longer supported; "
            f"rebuild the bundle with `python classifier.py --train-only "
            f"--save-artifacts <dir>`")
    if schema != clf.BUNDLE_SCHEMA:
        raise ValueError(
            f"{manifest_path}: unsupported schema_version {schema!r}; "
            f"expected {clf.BUNDLE_SCHEMA!r}")
    _validate_manifest_blocks(manifest.get("blocks"), manifest_path)
    expected = feat.expected_features(encoder_available=True)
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
    role_markers = encoder.get("role_markers", False)
    if not isinstance(role_markers, bool):
        raise ValueError(
            f"{manifest_path}: encoder.role_markers must be a boolean, "
            f"got {role_markers!r}")
    vocab = manifest.get("vocabulary")
    if not isinstance(vocab, list) or not vocab or not all(isinstance(v, str) and v for v in vocab):
        raise ValueError(f"{manifest_path}: vocabulary missing, empty, or not a string list")
    return {
        "schema_version": schema,
        "blocks": manifest["blocks"],
        "feature_names": list(names),
        "threshold": float(threshold),
        "encoder": {"name": encoder_name, "model_file": model_file,
                     "role_markers": role_markers},
        "vocabulary": list(vocab),
        "library_versions": manifest.get("library_versions", {}),
    }


def validate_bundle_consistency(manifest: dict, bundle: dict,
                                manifest_path: str, classifier_path: str) -> None:
    """Refuse a manifest that disagrees with the pickled classifier state."""
    if not isinstance(bundle, dict):
        raise ValueError(f"{classifier_path}: classifier artifact must be a mapping")
    required = {"gbm", "feature_names", "threshold", "feature_state", "style_pref"}
    missing = sorted(required - set(bundle))
    if missing:
        raise ValueError(
            f"{classifier_path}: classifier artifact missing key(s) {missing}")
    if list(bundle["feature_names"]) != list(manifest["feature_names"]):
        raise ValueError(
            f"manifest/joblib disagreement on feature_names: "
            f"{manifest_path} has {manifest['feature_names']!r}, "
            f"{classifier_path} has {bundle['feature_names']!r}")
    feature_state = bundle["feature_state"]
    if not isinstance(feature_state, dict) or set(feature_state) != {
            "vocab", "priors", "providers"}:
        raise ValueError(
            f"{classifier_path}: feature_state must hold exactly vocab, priors, providers")
    if not isinstance(feature_state["priors"], dict):
        raise ValueError(
            f"{classifier_path}: feature_state priors must be a mapping")
    if list(feature_state["vocab"]) != list(manifest["vocabulary"]):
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
    if not isinstance(bundle["style_pref"], dict):
        raise ValueError(f"{classifier_path}: style_pref must be a mapping")
    active, _ = feat.resolve_blocks(encoder_available=True)
    try:
        feat.validate_provider_states(active, feature_state["providers"])
    except feat.FeatureConfigError as exc:
        raise ValueError(f"{classifier_path}: {exc}") from exc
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


# --------------------------------------------------------------- prediction

def select_answers(chats: list, probs, spans: list, chat_ids: list,
                   threshold: float, style_pref: dict) -> dict:
    """Build per-dialog candidate scores and apply frozen-threshold selection."""
    chat_ids = [str(c) for c in chat_ids]
    chats = [str(c) for c in chats]
    dialog_scores = {c: [] for c in chat_ids}
    dialog_scores.update(feat.group_runs(chats, [float(p) for p in probs], list(spans)))
    answers = clf.pick_answers(dialog_scores, float(threshold), style_pref)
    missing = [c for c in chat_ids if c not in answers]
    if missing:
        raise RuntimeError(f"internal error: no answer produced for chat_id {missing[0]}")
    return answers


def predict_dialogs(df: pd.DataFrame, manifest: dict, bundle: dict,
                    encoder_path: str, device: str | None = None,
                    log=print) -> tuple[dict, dict]:
    """Run the full label-free prediction path on an input DataFrame."""
    t0 = time.perf_counter()
    vocabulary = manifest["vocabulary"]
    resources = feat.FeatureResources(
        vocab=list(vocabulary),
        priors=bundle["feature_state"]["priors"])
    wp, tp = feat.patterns_from_vocabulary(vocabulary)
    batch = feat.prepare_dialogs(df, vocabulary)

    encoder_name = manifest["encoder"]["name"]
    role_markers = bool(manifest["encoder"].get("role_markers", False))
    resolved = bss.resolve_device(device)
    model = bss.load_model(encoder_name, encoder_path, resolved)
    score_rows = bss.score_dialogs(
        df, wp, tp, encoder_name, model_path=None, device=resolved,
        fold=-1, log=log, split_label="input", model=model,
        role_markers=role_markers)
    external_scores = {
        feat.SCORE_COLUMN: feat.align_external_scores(
            batch, score_rows, feat.SCORE_COLUMN)
    }
    X, active_blocks, skipped_blocks = feat.build_eval_matrix(
        batch, resources, bundle["feature_state"]["providers"],
        encoder_available=True, external_scores=external_scores)
    if list(X.columns) != list(manifest["feature_names"]):
        raise ValueError(
            f"prediction feature order mismatch: expected "
            f"{list(manifest['feature_names'])}, got {list(X.columns)}")

    if len(X):
        probs = bundle["gbm"].predict_proba(X)[:, 1]
    else:
        probs = np.asarray([], dtype=float)
    chat_ids = [str(c) for c in df["chat_id"]]
    answers = select_answers(batch.candidate_chats, probs, batch.candidate_spans,
                             chat_ids, manifest["threshold"], bundle["style_pref"])
    info = {
        "dialogs": len(chat_ids),
        "candidates": len(X),
        "encoder": encoder_name,
        "device": resolved,
        "model_path": encoder_path,
        "role_markers": role_markers,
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
        f"role_markers={info['role_markers']} features={info['features']} "
        f"device={info['device']} elapsed={info['elapsed_s']:.1f}s")
    return answers, info


# ---------------------------------------------------------------- selfcheck

def selfcheck() -> None:
    """Lightweight checks for manifest, feature, join, and CSV contracts."""
    print("== predict selfcheck ==")
    expected = feat.expected_features(encoder_available=True)
    expected_blocks = _expected_blocks()

    good_manifest = {
        "schema_version": clf.BUNDLE_SCHEMA,
        "blocks": expected_blocks,
        "feature_names": expected,
        "threshold": 0.3,
        "encoder": {"name": "tiny2", "model_file": clf.BUNDLE_ENCODER},
        "vocabulary": ["13 тысяч"],
        "library_versions": {},
    }
    normalized = validate_manifest_fields(good_manifest, "test-manifest.json")
    assert normalized["threshold"] == 0.3
    assert normalized["encoder"]["role_markers"] is False
    for role_value in (True, False):
        cfg = {**good_manifest, "encoder": {
            **good_manifest["encoder"], "role_markers": role_value}}
        got = validate_manifest_fields(cfg, "test-manifest.json")
        assert got["encoder"]["role_markers"] is role_value
    for bad_role in (1, 0, "true", "false", None, [], {}):
        cfg = {**good_manifest, "encoder": {
            **good_manifest["encoder"], "role_markers": bad_role}}
        try:
            validate_manifest_fields(cfg, "test-manifest.json")
        except ValueError as exc:
            assert "role_markers" in str(exc), str(exc)
        else:
            raise AssertionError(f"invalid role_markers {bad_role!r} was accepted")
    old_artifacts = os.path.join("artifacts", "tiny2-29")
    old_manifest, _, _ = load_bundle(old_artifacts)
    assert old_manifest["encoder"]["name"] == "tiny2"
    assert old_manifest["encoder"]["role_markers"] is False
    bad_blocks = [dict(b) for b in expected_blocks]
    bad_blocks[0]["version"] = 99
    for bad, field in (
        ({**good_manifest, "schema_version": "wrong"}, "schema_version"),
        ({**good_manifest, "feature_names": expected[:-1]}, "feature_names"),
        ({**good_manifest, "threshold": None}, "threshold"),
        ({**good_manifest, "encoder": {"name": "bogus"}}, "encoder"),
        ({**good_manifest, "vocabulary": []}, "vocabulary"),
        ({**good_manifest, "blocks": []}, "blocks"),
        ({**good_manifest, "blocks": bad_blocks}, "numeric_shape"),
    ):
        try:
            validate_manifest_fields(bad, "test-manifest.json")
        except ValueError as exc:
            assert field in str(exc), f"manifest error should name {field}: {exc}"
            if field == "numeric_shape":
                assert "version" in str(exc), str(exc)
        else:
            raise AssertionError(f"manifest guard missing for {field}")
    try:
        validate_manifest_fields(
            {**good_manifest, "schema_version": "price-prediction-bundle-v1"},
            "test-manifest.json")
    except ValueError as exc:
        assert "price-prediction-bundle-v1" in str(exc) and "rebuild" in str(exc), str(exc)
    else:
        raise AssertionError("v1 bundle was not rejected with a rebuild message")

    fake_bundle = {
        "gbm": types.SimpleNamespace(n_features_in_=len(expected)),
        "feature_names": expected,
        "threshold": 0.3,
        "feature_state": {
            "vocab": ["13 тысяч"],
            "priors": {"Goods": 2000.0},
            "providers": {
                "context_score": {"vectorizer": object(), "classifier": object()},
                "dialog_prior": {"vectorizer": object(), "classifier": object()},
            },
        },
        "style_pref": {},
    }
    validate_bundle_consistency(normalized, fake_bundle, "m.json", "c.joblib")
    for mutate, field in (
        (lambda b: b["feature_names"].pop(), "feature_names"),
        (lambda b: b.update(threshold=0.4), "threshold"),
        (lambda b: b["feature_state"].update(vocab=["other"]), "vocabulary"),
        (lambda b: b["feature_state"]["providers"].pop("dialog_prior"),
         "dialog_prior"),
        (lambda b: b["feature_state"]["providers"].update(extra={}), "extra"),
        (lambda b: setattr(b["gbm"], "n_features_in_", 3), "gbm expects"),
    ):
        import copy
        bad_bundle = copy.deepcopy(fake_bundle)
        mutate(bad_bundle)
        try:
            validate_bundle_consistency(normalized, bad_bundle, "m.json", "c.joblib")
        except ValueError as exc:
            assert field in str(exc), f"bundle error should name {field}: {exc}"
        else:
            raise AssertionError(f"bundle guard missing for {field}")
    with tempfile.TemporaryDirectory() as td:
        try:
            load_bundle(td)
        except FileNotFoundError as exc:
            assert "manifest.json" in str(exc), f"missing member error should name file: {exc}"
        else:
            raise AssertionError("load_bundle accepted a directory with no bundle members")
    print("  manifest schema/blocks/order/threshold/encoder/vocabulary/role guards  OK")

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
        resources = feat.FeatureResources(vocab=list(vocab),
                                          priors={"Goods": 2000.0})
        batch = feat.prepare_dialogs(df_with, vocab)
        batch_without = feat.prepare_dialogs(df_without, vocab)
        X_lf, _ = feat.build_label_free_features(batch, resources)
        X_lf_without, _ = feat.build_label_free_features(batch_without, resources)
        assert batch.candidate_keys == batch_without.candidate_keys
        pd.testing.assert_frame_equal(X_lf.reset_index(drop=True),
                                      X_lf_without.reset_index(drop=True))
        assert list(X_lf.columns) == feat.FEATURES
        assert len(batch.candidates) > 0, "fixture must have candidates"
        print("  label-free feature rows match whether target is present  OK")

        try:
            feat.align_external_scores(batch, [], feat.SCORE_COLUMN)
        except RuntimeError as exc:
            assert "missing live encoder score" in str(exc)
        else:
            raise AssertionError("missing encoder score was not refused")
        score_rows = []
        for cid, mi, s, e in batch.candidate_keys:
            score_rows.append({"chat_id": cid, "msg_index": mi,
                               "span_start": s, "span_end": e, "score": 0.8})
        score_rows.insert(1, dict(score_rows[0], score=0.1))
        aligned = feat.align_external_scores(batch, score_rows, feat.SCORE_COLUMN)
        assert aligned[0] == 0.8, "first row per location must win"
        print("  missing live encoder score refuses candidate join; duplicate row "
              "keeps first  OK")

        answers = select_answers(batch.candidate_chats, [0.9] * len(batch.candidates),
                                 batch.candidate_spans, ["001", "002"],
                                 threshold=0.3, style_pref={})
        assert answers["001"] == clf.NONE, answers
        assert answers["002"] in batch.candidate_spans, answers
        print("  candidate-less dialog answers NONE  OK")

        import copy

        class _StopFixture(Exception):
            pass

        captured = {}
        saved_bss = (bss.resolve_device, bss.load_model, bss.score_dialogs)

        def _capture_score(df, wp, tp, encoder, **kwargs):
            role_markers = bool(kwargs.get("role_markers", False))
            captured["role_markers"] = role_markers
            captured["texts"] = [
                bss.assemble_dialog(row.msgs, role_markers=role_markers)[0]
                for row in df.itertuples()
            ]
            raise _StopFixture()

        bss.resolve_device = lambda device: "cpu"
        bss.load_model = lambda *args, **kwargs: object()
        bss.score_dialogs = _capture_score
        try:
            old_manifest_here = old_manifest
            for manifest_here, want_prefix in (
                    (old_manifest_here, False),
                    ({**copy.deepcopy(normalized), "encoder": {
                        **normalized["encoder"], "role_markers": True}}, True)):
                try:
                    predict_dialogs(df_with, manifest_here, fake_bundle,
                                    "fake.pt", device="cpu", log=lambda *a: None)
                except _StopFixture:
                    pass
                else:
                    raise AssertionError("fixture did not reach live scoring")
                assert captured["role_markers"] is want_prefix, captured
                for text in captured["texts"]:
                    has_prefix = bss.ROLE_BUYER in text or bss.ROLE_SELLER in text
                    assert has_prefix is want_prefix, (
                        manifest_here["encoder"], text)
        finally:
            bss.resolve_device, bss.load_model, bss.score_dialogs = saved_bss
        print("  old bundle stays unprefixed; role manifest prefixes live text  OK")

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
