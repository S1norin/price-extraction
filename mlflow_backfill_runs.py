"""One-shot backfill of the two classifier configs measured on 2026-12-13.

The val set is evaluated exactly once per config by protocol, and both numbers
were already measured (see /tmp/full_run.log for the superseded wide rule and
/tmp/full_run2.log for the shipped narrow rule). This script does NOT re-run
anything; it only records the measured numbers as tagged historical MLflow
runs in experiment 'avito-price-classifier' (id 37) on the machine's store.

Run once, from the repo root:
    python mlflow_backfill_runs.py
"""
import json
import os
import subprocess

import mlflow

EXPERIMENT = "avito-price-classifier"


def _creds():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    user = os.environ.get("MLFLOW_TRACKING_USERNAME")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if uri and user and password:
        return uri, user, password
    cfg = json.load(open(os.path.expanduser("~/.config/mcp/mcp.json")))
    env = (cfg.get("mcpServers") or {}).get("mlflow", {}).get("env", {})
    return (env.get("MLFLOW_TRACKING_URI", uri), env.get("MLFLOW_TRACKING_USERNAME", user),
            env.get("MLFLOW_TRACKING_PASSWORD", password))


def _git_sha():
    d = os.path.dirname(os.path.abspath(__file__))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=d).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=d).stdout.strip())
    return sha or "unknown", str(dirty)


# (stage, reconciliation, tags, params, metrics, summary) — numbers transcribed
# verbatim from the two measured logs; nothing here is recomputed.
HISTORICAL = [
    {
        "name": "2026-12-13-wide-rule-superseded",
        "stage": "train+val", "reconciliation": "wide-sum-superseded",
        "tags": {"stage": "train+val", "source_change": "classifier-deal-closure",
                 "reconciliation": "wide-sum-superseded", "backfill": "true",
                 "superseded_by": "narrow-uncounted-override"},
        "params": {"n_features": 31, "folds": 5, "gbm_max_iter": 300,
                   "gbm_learning_rate": 0.06, "gbm_random_state": 42,
                   "train_split": "train", "eval_split": "val",
                   "source_change": "classifier-deal-closure"},
        "metrics": {"oof_train_macro_f1": 0.7460, "val_macro_f1": 0.7578,
                    "none_threshold": 0.016413,
                    "oof_train_goods_f1": 0.8004, "val_goods_f1": 0.8386,
                    "oof_train_transport_f1": 0.7685, "val_transport_f1": 0.8146,
                    "oof_train_realty_f1": 0.7314, "val_realty_f1": 0.7469,
                    "oof_train_services_f1": 0.5742, "val_services_f1": 0.6312},
        "summary": ("Superseded config, measured 2026-12-13 /tmp/full_run.log. "
                    "Spec-literal wide reconciliation (highest train style-count wins every same-value tie). "
                    "OOF train macro-F1 0.7460 (unreconciled selection number as printed then), "
                    "val macro-F1 0.7578 (val evaluated exactly once). Replaced by the narrow rule after the "
                    "OOF probe measured 175 flips / 88 correct lost / 34 gained vs 34 / 1 / 23."),
    },
    {
        "name": "2026-12-13-narrow-rule-shipped",
        "stage": "train+val", "reconciliation": "narrow-uncounted-override",
        "tags": {"stage": "train+val", "source_change": "classifier-deal-closure",
                 "reconciliation": "narrow-uncounted-override", "backfill": "true",
                 "supersedes": "wide-sum-superseded"},
        "params": {"n_features": 31, "folds": 5, "gbm_max_iter": 300,
                   "gbm_learning_rate": 0.06, "gbm_random_state": 42,
                   "train_split": "train", "eval_split": "val",
                   "source_change": "classifier-deal-closure"},
        "metrics": {"oof_train_macro_f1": 0.7529, "val_macro_f1": 0.7710,
                    "none_threshold": 0.016413,
                    "oof_train_goods_f1": 0.8142, "val_goods_f1": 0.8430,
                    "oof_train_transport_f1": 0.8108, "val_transport_f1": 0.8423,
                    "oof_train_realty_f1": 0.7681, "val_realty_f1": 0.7676,
                    "oof_train_services_f1": 0.6186, "val_services_f1": 0.6312},
        "summary": ("Shipped config, measured 2026-12-13 /tmp/full_run2.log (val) and the honest reconciled "
                    "OOF recomputation (0.7529; the 0.7460 printed by the old threshold sweep excluded the "
                    "6598 no-candidate dialogs from its denominator and was corrected in the same edit). "
                    "Narrow reconciliation: the mined style preference overrides the best score only when the "
                    "best candidate matches no counted style and a same-value rival does. "
                    "OOF train macro-F1 0.7529, val macro-F1 0.7710 (evaluated once per config)."),
    },
]


def main() -> None:
    uri, user, password = _creds()
    if not uri:
        raise SystemExit("no tracking URI (env or ~/.config/mcp/mcp.json)")
    mlflow.set_tracking_uri(uri)
    if user:
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", user)
    if password:
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", password)
    mlflow.set_experiment(EXPERIMENT)
    sha, dirty = _git_sha()
    for rec in HISTORICAL:
        tags = {**rec["tags"], "git_sha": sha, "git_dirty": dirty}
        with mlflow.start_run(run_name=rec["name"]) as run:
            mlflow.log_params(rec["params"])
            mlflow.log_metrics(rec["metrics"])
            mlflow.set_tags(tags)
            mlflow.log_text(rec["summary"], "run_summary.txt")
        print(f"backfilled run {run.info.run_id} ({rec['name']})")


if __name__ == "__main__":
    main()