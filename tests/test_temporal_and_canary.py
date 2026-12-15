"""
tests/test_temporal_and_canary.py

Tests for chronological Elec2 ingestion, delayed-label ECE monitoring,
shadow/canary SLO evaluation, automated rollback, and API feedback routes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from data.temporal_ingest import build_chronological_splits
from monitoring.canary_gate import (
    CanaryTracker,
    evaluate_canary_health,
    get_canary_tracker,
    rollback_canary,
)
from monitoring.delayed_eval import (
    FeedbackStore,
    compute_ece,
    compute_uncertainty_shift,
    get_feedback_store,
)


def test_chronological_splits_no_leakage(tmp_path: Path):
    df = pd.DataFrame(
        {
            "date": np.arange(100, dtype=float),
            "day": np.arange(100) % 7,
            "period": np.linspace(0, 1, 100),
            "nswprice": np.random.default_rng(0).random(100),
            "nswdemand": np.random.default_rng(1).random(100),
            "vicprice": np.random.default_rng(2).random(100),
            "vicdemand": np.random.default_rng(3).random(100),
            "transfer": np.random.default_rng(4).random(100),
            "target": np.arange(100) % 2,
        }
    )
    paths = build_chronological_splits(df, feature_store=tmp_path)
    train_df = pd.read_parquet(paths["train"])
    val_df = pd.read_parquet(paths["val"])
    stream_df = pd.read_parquet(paths["stream"])

    assert len(train_df) == 50
    assert len(val_df) == 15
    assert len(stream_df) == 35
    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < stream_df["date"].min()


def test_ece_and_uncertainty_shift():
    y_true = np.array([0, 0, 1, 1] * 25)
    perfect_probs = np.array([0.05, 0.05, 0.95, 0.95] * 25)
    miscalibrated = np.array([0.9, 0.9, 0.1, 0.1] * 25)

    assert compute_ece(y_true, perfect_probs) < 0.06
    assert compute_ece(y_true, miscalibrated) > 0.75

    shift = compute_uncertainty_shift(
        ref_probs=np.array([0.95, 0.05] * 20),
        cur_probs=np.array([0.52, 0.48] * 20),
    )
    assert shift["confidence_delta"] < -0.35
    assert shift["entropy_delta"] > 0.35


def test_feedback_store_delayed_evaluation(tmp_path: Path):
    store = FeedbackStore(log_path=tmp_path / "fb.jsonl")
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for i in range(30):
        prob = 0.9 if i % 2 == 0 else 0.1
        pred = 1 if prob >= 0.5 else 0
        store.record_prediction(
            request_id=f"req-{i}",
            prob_pos=prob,
            prediction=pred,
            model_version="v1",
            predicted_at=t0,
        )
        # Inverted ground truth -> high ECE / calibration degradation
        actual = 0 if i % 2 == 0 else 1
        assert store.submit_feedback(
            request_id=f"req-{i}",
            actual_label=actual,
            observed_at=t0 + timedelta(hours=2),
        )

    report = store.evaluate(model_version="v1", min_samples=20, ece_threshold=0.10)
    assert report.matched_count == 30
    assert report.pending_count == 0
    assert report.avg_label_delay_sec == 7200.0
    assert report.calibration_degraded is True
    assert report.ece is not None and report.ece > 0.75


def test_canary_gate_promote_and_auto_rollback(tmp_path: Path):
    tracker = CanaryTracker()
    for _ in range(25):
        tracker.record_production(latency_ms=10.0)
        tracker.record_candidate(latency_ms=11.0, shadow_agreed=True, prob_delta=0.02)

    promote_decision = evaluate_canary_health(tracker, mode="shadow", min_samples=20)
    assert promote_decision.decision == "promote"

    # Inject latency + ECE regression
    bad_tracker = CanaryTracker()
    for _ in range(25):
        bad_tracker.record_production(latency_ms=10.0)
        bad_tracker.record_candidate(
            latency_ms=45.0, shadow_agreed=True, prob_delta=0.02
        )

    rollback_decision = evaluate_canary_health(
        bad_tracker,
        mode="shadow",
        min_samples=20,
        prod_ece=0.03,
        cand_ece=0.12,
    )
    assert rollback_decision.decision == "rollback"
    assert len(rollback_decision.reasons) == 2

    canary_file = tmp_path / "canary_model.json"
    audit_file = tmp_path / "promotion_audit.log"
    canary_file.write_text('{"version": "v_bad"}', encoding="utf-8")
    rb = rollback_canary(
        canary_file=canary_file, audit_file=audit_file, reason="latency_slo"
    )
    assert rb["rolled_back"] is True
    assert not canary_file.exists()
    assert "CANARY_ROLLBACK" in audit_file.read_text(encoding="utf-8")


def test_api_feedback_and_canary_endpoints():
    get_feedback_store().clear()
    get_canary_tracker().reset()

    client = TestClient(app)
    resp = client.post(
        "/feedback", json={"request_id": "missing-id", "actual_label": 1}
    )
    assert resp.status_code == 200
    assert resp.json()["accepted"] is False

    cal = client.get("/monitoring/calibration")
    assert cal.status_code == 200
    assert cal.json()["matched_count"] == 0

    status = client.get("/canary/status")
    assert status.status_code == 200
    assert status.json()["prod_requests"] == 0

    ev = client.post("/canary/evaluate?mode=shadow&min_samples=20")
    assert ev.status_code == 200
    assert ev.json()["decision"] == "hold"
