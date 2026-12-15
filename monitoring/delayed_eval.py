"""
monitoring/delayed_eval.py

Delayed-label evaluation & online calibration monitoring.

In production ML, ground-truth labels arrive hours or days after /predict.
This module provides:
  1. Label-free early-warning uncertainty signals (confidence & entropy shift)
  2. Thread-safe FeedbackStore matching request_id -> delayed ground-truth label
  3. Online calibration & accuracy metrics (ECE, Brier score, ROC-AUC, F1)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
FEEDBACK_LOG_PATH = ARTIFACTS_DIR / "feedback_buffer.jsonl"
ECE_ALERT_THRESHOLD = float(os.getenv("ECE_ALERT_THRESHOLD", "0.08"))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if len(y_true) == 0:
        return 0.0
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 6)


def compute_binary_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy in nats for binary positive-class probabilities."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0 - 1e-9)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_uncertainty_shift(
    ref_probs: np.ndarray,
    cur_probs: np.ndarray,
) -> dict[str, float]:
    """
    Label-free early warning signals computed before ground truth arrives.
    Large drops in confidence or spikes in entropy indicate out-of-distribution drift.
    """
    ref_p = np.asarray(ref_probs, dtype=float)
    cur_p = np.asarray(cur_probs, dtype=float)
    if len(ref_p) == 0 or len(cur_p) == 0:
        return {
            "ref_mean_confidence": 0.0,
            "cur_mean_confidence": 0.0,
            "confidence_delta": 0.0,
            "ref_mean_entropy": 0.0,
            "cur_mean_entropy": 0.0,
            "entropy_delta": 0.0,
        }

    ref_conf = np.maximum(ref_p, 1.0 - ref_p)
    cur_conf = np.maximum(cur_p, 1.0 - cur_p)
    ref_ent = compute_binary_entropy(ref_p)
    cur_ent = compute_binary_entropy(cur_p)

    return {
        "ref_mean_confidence": round(float(ref_conf.mean()), 6),
        "cur_mean_confidence": round(float(cur_conf.mean()), 6),
        "confidence_delta": round(float(cur_conf.mean() - ref_conf.mean()), 6),
        "ref_mean_entropy": round(float(ref_ent.mean()), 6),
        "cur_mean_entropy": round(float(cur_ent.mean()), 6),
        "entropy_delta": round(float(cur_ent.mean() - ref_ent.mean()), 6),
    }


@dataclass
class DelayedEvalReport:
    """Summary of delayed-label evaluation & calibration."""

    matched_count: int
    pending_count: int
    avg_label_delay_sec: Optional[float]
    roc_auc: Optional[float]
    f1: Optional[float]
    brier_score: Optional[float]
    ece: Optional[float]
    calibration_degraded: bool
    model_version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeedbackStore:
    """Thread-safe in-memory + JSONL store joining predictions with delayed labels."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self.log_path = log_path or FEEDBACK_LOG_PATH

    def record_prediction(
        self,
        request_id: str,
        prob_pos: float,
        prediction: int,
        model_version: str,
        predicted_at: Optional[datetime] = None,
    ) -> None:
        ts = predicted_at or datetime.now(timezone.utc)
        with self._lock:
            self._records[request_id] = {
                "request_id": request_id,
                "prob_pos": float(prob_pos),
                "prediction": int(prediction),
                "model_version": model_version,
                "predicted_at": ts.isoformat(),
                "actual_label": None,
                "observed_at": None,
            }

    def submit_feedback(
        self,
        request_id: str,
        actual_label: int,
        observed_at: Optional[datetime] = None,
    ) -> bool:
        """Attach ground-truth label (0 or 1) to an existing prediction."""
        if actual_label not in (0, 1):
            raise ValueError(f"actual_label must be 0 or 1, got {actual_label}")
        obs_ts = observed_at or datetime.now(timezone.utc)
        with self._lock:
            rec = self._records.get(request_id)
            if rec is None:
                return False
            rec["actual_label"] = int(actual_label)
            rec["observed_at"] = obs_ts.isoformat()
            self._append_jsonl(rec)
            return True

    def _append_jsonl(self, record: dict[str, Any]) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception as exc:
            log.warning("Failed to append feedback JSONL: %s", exc)

    def evaluate(
        self,
        model_version: Optional[str] = None,
        min_samples: int = 20,
        ece_threshold: float = ECE_ALERT_THRESHOLD,
    ) -> DelayedEvalReport:
        with self._lock:
            recs = list(self._records.values())

        if model_version is not None:
            recs = [r for r in recs if r["model_version"] == model_version]

        matched = [r for r in recs if r["actual_label"] is not None]
        pending = len(recs) - len(matched)

        if len(matched) < min_samples:
            return DelayedEvalReport(
                matched_count=len(matched),
                pending_count=pending,
                avg_label_delay_sec=None,
                roc_auc=None,
                f1=None,
                brier_score=None,
                ece=None,
                calibration_degraded=False,
                model_version=model_version,
            )

        y_true = np.array([r["actual_label"] for r in matched], dtype=int)
        y_prob = np.array([r["prob_pos"] for r in matched], dtype=float)
        y_pred = np.array([r["prediction"] for r in matched], dtype=int)

        delays: list[float] = []
        for r in matched:
            p_dt = datetime.fromisoformat(r["predicted_at"])
            o_dt = datetime.fromisoformat(r["observed_at"])
            delays.append(max(0.0, (o_dt - p_dt).total_seconds()))

        roc_val: Optional[float] = None
        if len(np.unique(y_true)) > 1:
            roc_val = round(float(roc_auc_score(y_true, y_prob)), 6)

        f1_val = round(float(f1_score(y_true, y_pred, zero_division=0)), 6)
        brier_val = round(float(brier_score_loss(y_true, y_prob)), 6)
        ece_val = compute_ece(y_true, y_prob)

        return DelayedEvalReport(
            matched_count=len(matched),
            pending_count=pending,
            avg_label_delay_sec=round(float(np.mean(delays)), 2) if delays else None,
            roc_auc=roc_val,
            f1=f1_val,
            brier_score=brier_val,
            ece=ece_val,
            calibration_degraded=ece_val > ece_threshold,
            model_version=model_version,
        )

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


_default_store: Optional[FeedbackStore] = None
_store_lock = threading.Lock()


def get_feedback_store() -> FeedbackStore:
    global _default_store
    with _store_lock:
        if _default_store is None:
            _default_store = FeedbackStore()
        return _default_store
