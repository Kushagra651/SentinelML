"""
experiments/temporal_benchmark.py

Reproducible temporal drift, label-delay ECE, and shadow-canary benchmark
on the chronological OpenML Electricity (Elec2) stream (45,312 records).

Compares:
  1. Static model (trained once on elec2_train, never retrained)
  2. SentinelML Adaptive (Bonferroni KS + PSI drift gate + delayed-label ECE
     + shadow/canary SLO gate before promotion)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data.temporal_ingest import ELEC2_FEATURES, ELEC2_TARGET, load_elec2_split
from monitoring.canary_gate import CanaryTracker, evaluate_canary_health
from monitoring.delayed_eval import compute_ece, compute_uncertainty_shift
from monitoring.drift_report import _psi_numerical

RESULTS_DIR = Path("experiments/results")


def _fit_model(df: pd.DataFrame) -> HistGradientBoostingClassifier:
    X = df[ELEC2_FEATURES].to_numpy(dtype=float)
    y = df[ELEC2_TARGET].to_numpy(dtype=int)
    model = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=5,
        learning_rate=0.06,
        random_state=42,
    )
    model.fit(X, y)
    return model


def _bonferroni_ks_psi_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    alpha: float = 0.05,
    min_psi: float = 0.15,
) -> tuple[bool, list[str]]:
    from scipy import stats

    features = [c for c in ELEC2_FEATURES if c != "date"]
    adj_alpha = alpha / len(features)
    drifted: list[str] = []
    for col in features:
        ref_vals = ref_df[col].to_numpy(dtype=float)
        cur_vals = cur_df[col].to_numpy(dtype=float)
        _, p_val = stats.ks_2samp(ref_vals, cur_vals)
        psi_val = _psi_numerical(ref_vals, cur_vals, bins=10)
        if p_val < adj_alpha and psi_val >= min_psi:
            drifted.append(col)
    return len(drifted) > 0, drifted


def run_benchmark(window_size: int = 500, label_delay_windows: int = 2) -> dict:
    train_df = load_elec2_split("train")
    val_df = load_elec2_split("val")
    stream_df = load_elec2_split("stream")

    static_model = _fit_model(train_df)
    adaptive_model = _fit_model(train_df)
    ref_window = val_df.copy()
    ref_probs = adaptive_model.predict_proba(
        ref_window[ELEC2_FEATURES].to_numpy(dtype=float)
    )[:, 1]

    n_windows = len(stream_df) // window_size
    window_logs: list[dict] = []
    retrain_events = 0
    rollback_events = 0

    delayed_buffer: list[pd.DataFrame] = []
    history_df = pd.concat([train_df, val_df], ignore_index=True)

    for w_idx in range(n_windows):
        w_df = stream_df.iloc[w_idx * window_size : (w_idx + 1) * window_size].copy()
        X_w = w_df[ELEC2_FEATURES].to_numpy(dtype=float)
        y_w = w_df[ELEC2_TARGET].to_numpy(dtype=int)

        # Static evaluation
        s_probs = static_model.predict_proba(X_w)[:, 1]
        s_preds = (s_probs >= 0.5).astype(int)
        s_acc = float(accuracy_score(y_w, s_preds))
        s_auc = float(roc_auc_score(y_w, s_probs)) if len(np.unique(y_w)) > 1 else 0.5
        s_ece = compute_ece(y_w, s_probs)

        # Adaptive evaluation
        t0 = time.perf_counter()
        a_probs = adaptive_model.predict_proba(X_w)[:, 1]
        a_lat_ms = (time.perf_counter() - t0) * 1000.0 / len(w_df)
        a_preds = (a_probs >= 0.5).astype(int)
        a_acc = float(accuracy_score(y_w, a_preds))
        a_auc = float(roc_auc_score(y_w, a_probs)) if len(np.unique(y_w)) > 1 else 0.5
        a_ece = compute_ece(y_w, a_probs)

        # Label-free early warning + drift detection
        unc_shift = compute_uncertainty_shift(ref_probs, a_probs)
        drifted, drifted_cols = _bonferroni_ks_psi_drift(ref_window, w_df)

        delayed_buffer.append(w_df)
        promoted = False
        rolled_back = False

        # Only retrain when drift is detected AND delayed labels are available
        if drifted and len(delayed_buffer) > label_delay_windows:
            labeled_df = pd.concat(
                delayed_buffer[:-label_delay_windows], ignore_index=True
            )
            history_df = pd.concat([history_df, labeled_df], ignore_index=True).tail(
                25000
            )
            delayed_buffer = delayed_buffer[-label_delay_windows:]

            candidate = _fit_model(history_df)
            retrain_events += 1

            # Shadow / Canary gate on recent labeled validation slice
            tracker = CanaryTracker()
            val_slice = history_df.tail(min(500, len(history_df)))
            X_val = val_slice[ELEC2_FEATURES].to_numpy(dtype=float)
            y_val = val_slice[ELEC2_TARGET].to_numpy(dtype=int)

            t_p = time.perf_counter()
            p_probs = adaptive_model.predict_proba(X_val)[:, 1]
            p_ms = (time.perf_counter() - t_p) * 1000.0

            t_c = time.perf_counter()
            c_probs = candidate.predict_proba(X_val)[:, 1]
            c_ms = (time.perf_counter() - t_c) * 1000.0

            p_ece = compute_ece(y_val, p_probs)
            c_ece = compute_ece(y_val, c_probs)
            for pp, cp in zip(p_probs, c_probs):
                tracker.record_production(latency_ms=p_ms / len(X_val))
                tracker.record_candidate(
                    latency_ms=c_ms / len(X_val),
                    shadow_agreed=bool((pp >= 0.5) == (cp >= 0.5)),
                    prob_delta=float(cp - pp),
                )

            decision = evaluate_canary_health(
                tracker=tracker,
                mode="shadow",
                candidate_version=f"elec2_w{w_idx}",
                min_samples=50,
                min_shadow_agreement=0.65,
                prod_ece=p_ece,
                cand_ece=c_ece,
                max_ece_regression=0.05,
            )
            if decision.decision == "promote":
                adaptive_model = candidate
                ref_window = val_slice.copy()
                ref_probs = c_probs
                promoted = True
            else:
                rollback_events += 1
                rolled_back = True

        window_logs.append(
            {
                "window": w_idx,
                "static_acc": round(s_acc, 4),
                "static_auc": round(s_auc, 4),
                "static_ece": round(s_ece, 4),
                "adaptive_acc": round(a_acc, 4),
                "adaptive_auc": round(a_auc, 4),
                "adaptive_ece": round(a_ece, 4),
                "entropy_delta": unc_shift["entropy_delta"],
                "drifted": drifted,
                "drifted_features": drifted_cols,
                "promoted": promoted,
                "rolled_back": rolled_back,
                "per_sample_ms": round(a_lat_ms, 4),
            }
        )

    summary = {
        "dataset": "OpenML Electricity (Elec2, id=151)",
        "total_stream_rows": n_windows * window_size,
        "n_windows": n_windows,
        "window_size": window_size,
        "label_delay_windows": label_delay_windows,
        "static_mean_acc": round(
            float(np.mean([w["static_acc"] for w in window_logs])), 4
        ),
        "static_mean_auc": round(
            float(np.mean([w["static_auc"] for w in window_logs])), 4
        ),
        "static_mean_ece": round(
            float(np.mean([w["static_ece"] for w in window_logs])), 4
        ),
        "adaptive_mean_acc": round(
            float(np.mean([w["adaptive_acc"] for w in window_logs])), 4
        ),
        "adaptive_mean_auc": round(
            float(np.mean([w["adaptive_auc"] for w in window_logs])), 4
        ),
        "adaptive_mean_ece": round(
            float(np.mean([w["adaptive_ece"] for w in window_logs])), 4
        ),
        "retrain_events": retrain_events,
        "rollback_events": rollback_events,
        "windows": window_logs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "temporal_benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    md_lines = [
        "# Temporal Drift & Delayed-Label Benchmark (OpenML Elec2)",
        "",
        f"- **Stream evaluated:** {summary['total_stream_rows']} chronological records ({n_windows} windows x {window_size})",
        f"- **Label delay:** {label_delay_windows} windows ({label_delay_windows * window_size} records)",
        f"- **Static Baseline:** Acc `{summary['static_mean_acc']}` | ROC-AUC `{summary['static_mean_auc']}` | ECE `{summary['static_mean_ece']}`",
        f"- **SentinelML Adaptive:** Acc `{summary['adaptive_mean_acc']}` | ROC-AUC `{summary['adaptive_mean_auc']}` | ECE `{summary['adaptive_mean_ece']}`",
        f"- **Retrain Events:** `{retrain_events}` | **Canary Rollbacks:** `{rollback_events}`",
    ]
    (RESULTS_DIR / "temporal_benchmark.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_benchmark()
    print(json.dumps({k: v for k, v in out.items() if k != "windows"}, indent=2))
