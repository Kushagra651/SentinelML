"""
monitoring/canary_gate.py

Shadow / Canary deployment telemetry & automated rollback gate.

Supports two safe rollout modes configured via artifacts/canary_model.json:
  1. shadow : 100% of users receive production predictions; candidate runs in-process
              in shadow mode to measure agreement rate, probability delta, and latency.
  2. canary : `canary_pct` of traffic is routed to the candidate model; SLO violations
              (p95 latency regression, error rate, or ECE degradation) trigger an
              automated rollback.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
CANARY_FILE = ARTIFACTS_DIR / "canary_model.json"
AUDIT_LOG_FILE = ARTIFACTS_DIR / "models" / "promotion_audit.log"


@dataclass
class CanaryDecision:
    """Outcome of evaluating shadow/canary rollout SLOs."""

    decision: str  # "promote" | "rollback" | "hold"
    mode: str
    candidate_version: Optional[str]
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CanaryTracker:
    """Thread-safe telemetry collector for production vs. candidate (shadow/canary)."""

    def __init__(self, max_samples: int = 2000) -> None:
        self._lock = threading.RLock()
        self._max_samples = max_samples
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._prod_latencies: list[float] = []
            self._cand_latencies: list[float] = []
            self._prod_errors: int = 0
            self._cand_errors: int = 0
            self._prod_requests: int = 0
            self._cand_requests: int = 0
            self._shadow_agreements: list[int] = []
            self._shadow_prob_deltas: list[float] = []

    def record_production(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self._prod_requests += 1
            if error:
                self._prod_errors += 1
            else:
                self._prod_latencies.append(float(latency_ms))
                if len(self._prod_latencies) > self._max_samples:
                    self._prod_latencies.pop(0)

    def record_candidate(
        self,
        latency_ms: float,
        error: bool = False,
        shadow_agreed: Optional[bool] = None,
        prob_delta: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._cand_requests += 1
            if error:
                self._cand_errors += 1
            else:
                self._cand_latencies.append(float(latency_ms))
                if len(self._cand_latencies) > self._max_samples:
                    self._cand_latencies.pop(0)
            if shadow_agreed is not None:
                self._shadow_agreements.append(1 if shadow_agreed else 0)
                if len(self._shadow_agreements) > self._max_samples:
                    self._shadow_agreements.pop(0)
            if prob_delta is not None:
                self._shadow_prob_deltas.append(float(abs(prob_delta)))
                if len(self._shadow_prob_deltas) > self._max_samples:
                    self._shadow_prob_deltas.pop(0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            prod_p95 = (
                float(np.percentile(self._prod_latencies, 95))
                if self._prod_latencies
                else 0.0
            )
            cand_p95 = (
                float(np.percentile(self._cand_latencies, 95))
                if self._cand_latencies
                else 0.0
            )
            prod_err_rate = (
                self._prod_errors / self._prod_requests if self._prod_requests else 0.0
            )
            cand_err_rate = (
                self._cand_errors / self._cand_requests if self._cand_requests else 0.0
            )
            agreement_rate = (
                float(np.mean(self._shadow_agreements))
                if self._shadow_agreements
                else None
            )
            mean_prob_delta = (
                float(np.mean(self._shadow_prob_deltas))
                if self._shadow_prob_deltas
                else None
            )
            return {
                "prod_requests": self._prod_requests,
                "cand_requests": self._cand_requests,
                "prod_p95_ms": round(prod_p95, 3),
                "cand_p95_ms": round(cand_p95, 3),
                "prod_error_rate": round(prod_err_rate, 6),
                "cand_error_rate": round(cand_err_rate, 6),
                "shadow_agreement_rate": (
                    round(agreement_rate, 4) if agreement_rate is not None else None
                ),
                "shadow_mean_prob_delta": (
                    round(mean_prob_delta, 4) if mean_prob_delta is not None else None
                ),
            }


def evaluate_canary_health(
    tracker: CanaryTracker,
    mode: str = "shadow",
    candidate_version: Optional[str] = None,
    min_samples: int = 20,
    max_latency_ratio: float = 1.5,
    max_error_rate: float = 0.02,
    min_shadow_agreement: float = 0.80,
    prod_ece: Optional[float] = None,
    cand_ece: Optional[float] = None,
    max_ece_regression: float = 0.03,
) -> CanaryDecision:
    """Evaluate candidate model against SLOs and return promote/rollback/hold."""
    stats = tracker.snapshot()
    cand_n = stats["cand_requests"]
    if cand_n < min_samples:
        return CanaryDecision(
            decision="hold",
            mode=mode,
            candidate_version=candidate_version,
            reasons=[f"Insufficient candidate samples ({cand_n} < {min_samples})"],
            metrics=stats,
        )

    rollback_reasons: list[str] = []

    if stats["cand_error_rate"] > max_error_rate:
        rollback_reasons.append(
            f"Candidate error rate {stats['cand_error_rate']:.3f} > {max_error_rate:.3f}"
        )

    prod_p95 = stats["prod_p95_ms"]
    cand_p95 = stats["cand_p95_ms"]
    if prod_p95 > 0 and cand_p95 > prod_p95 * max_latency_ratio:
        rollback_reasons.append(
            f"Candidate p95 latency {cand_p95:.2f}ms > {max_latency_ratio}x prod ({prod_p95:.2f}ms)"
        )

    if (
        mode == "shadow"
        and stats["shadow_agreement_rate"] is not None
        and stats["shadow_agreement_rate"] < min_shadow_agreement
    ):
        rollback_reasons.append(
            f"Shadow agreement {stats['shadow_agreement_rate']:.3f} < {min_shadow_agreement:.3f}"
        )

    if prod_ece is not None and cand_ece is not None:
        ece_delta = cand_ece - prod_ece
        stats["prod_ece"] = round(prod_ece, 6)
        stats["cand_ece"] = round(cand_ece, 6)
        stats["ece_delta"] = round(ece_delta, 6)
        if ece_delta > max_ece_regression:
            rollback_reasons.append(
                f"Calibration ECE regressed by +{ece_delta:.4f} > {max_ece_regression:.4f}"
            )

    if rollback_reasons:
        return CanaryDecision(
            decision="rollback",
            mode=mode,
            candidate_version=candidate_version,
            reasons=rollback_reasons,
            metrics=stats,
        )

    return CanaryDecision(
        decision="promote",
        mode=mode,
        candidate_version=candidate_version,
        reasons=["All shadow/canary SLOs passed"],
        metrics=stats,
    )


def rollback_canary(
    canary_file: Path = CANARY_FILE,
    audit_file: Path = AUDIT_LOG_FILE,
    reason: str = "SLO violation",
) -> dict[str, Any]:
    """Disable active canary/shadow deployment and append to promotion_audit.log."""
    removed_version = None
    if canary_file.exists():
        try:
            data = json.loads(canary_file.read_text(encoding="utf-8"))
            removed_version = data.get("version")
        except Exception:
            removed_version = "unknown"
        canary_file.unlink()
        log.warning("Canary rolled back (%s): %s", removed_version, reason)

    try:
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        with open(audit_file, "a", encoding="utf-8") as fh:
            fh.write(
                f"[{ts}] CANARY_ROLLBACK version={removed_version} reason={reason}\n"
            )
    except Exception as exc:
        log.warning("Failed to write audit log: %s", exc)

    return {
        "rolled_back": removed_version is not None,
        "version": removed_version,
        "reason": reason,
    }


_default_tracker: Optional[CanaryTracker] = None
_tracker_lock = threading.Lock()


def get_canary_tracker() -> CanaryTracker:
    global _default_tracker
    with _tracker_lock:
        if _default_tracker is None:
            _default_tracker = CanaryTracker()
        return _default_tracker
