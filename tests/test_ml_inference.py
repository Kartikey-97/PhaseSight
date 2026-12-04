"""Tests for local Phase 3 ML fault-mechanism inference, API routes, and Ollama triage."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Generator

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.deps import get_manager, get_storage
from backend.main import app
from backend.manager import MonitoringManager
from phasesight.ml import (
    STATUS_CANDIDATE_MECHANISMS,
    STATUS_MEASUREMENT_REJECTED,
    STATUS_MECHANISM_UNCERTAIN,
    STATUS_OUTSIDE_ENVELOPE,
    STATUS_UNKNOWN_FAULT_PATTERN,
    STATUS_WITHIN_BASELINE,
    aggregate_order_band_summaries,
    diagnose_spectrum_pair,
    extract_order_band_summary,
    get_model_card_info,
    load_fault_ranker,
    order_band_summary_from_dict,
    order_band_summary_to_dict,
)
from phasesight.storage import StorageManager


def _make_psd(
    freqs: np.ndarray,
    f1_hz: float,
    a1: float,
    a2: float,
    a3: float,
    a4: float = 0.01,
    ah: float = 0.0,
    asub: float = 0.0,
    bb: float = 1e-4,
    bearing_tone: float = 0.0,
) -> np.ndarray:
    """Create clean synthetic multi-order Welch PSD for deterministic mechanism tests."""
    p = np.full_like(freqs, bb, dtype=np.float64)
    components = [
        (f1_hz, a1),
        (2.0 * f1_hz, a2),
        (3.0 * f1_hz, a3),
        (4.0 * f1_hz, a4),
        (0.5 * f1_hz, ah),
        (1.5 * f1_hz, ah),
        (0.4 * f1_hz, asub),
        (2.73 * f1_hz, bearing_tone),
    ]
    for fc, amp in components:
        if amp > 0.0:
            p += amp * np.exp(-0.5 * ((freqs - fc) / 0.35) ** 2)
    return p


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI client using in-memory SQLite + temp directory."""
    temp_storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    temp_manager = MonitoringManager(uploads_dir=tmp_path / "uploads")

    app.dependency_overrides[get_storage] = lambda: temp_storage
    app.dependency_overrides[get_manager] = lambda: temp_manager

    with TestClient(app) as test_client:
        yield test_client

    temp_manager.shutdown()
    temp_storage.close()
    app.dependency_overrides.clear()


def test_real_artifact_loads_cleanly_without_training_imports_and_runs_fast():
    """Real joblib artifact must load standalone and score in < 50 ms on CPU."""
    artifact, card = load_fault_ranker()
    assert artifact is not None
    assert card is not None
    assert "tools.ml_audit.train_fault_ranker" not in sys.modules
    assert sorted(artifact["tiers"].keys()) == ["TIER_2X", "TIER_3X", "TIER_4X"]

    freqs = np.linspace(0.5, 120.0, 513)
    base = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02)
    cur = _make_psd(freqs, 20.0, a1=16.0, a2=0.05, a3=0.02)

    # Warmup once so module/joblib imports don't skew runtime inference timing
    _ = diagnose_spectrum_pair(
        freqs=freqs,
        psd=cur,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
    )

    t0 = time.perf_counter()
    res = diagnose_spectrum_pair(
        freqs=freqs,
        psd=cur,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 50.0
    assert res.model_evidence["inference_ms"] < 50.0
    assert res.model_evidence["model_source"] == "trained_rbf_svm"

    # Verify graceful physics fallback if artifact file is absent
    fallback_res = diagnose_spectrum_pair(
        freqs=freqs,
        psd=cur,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
        model_path=Path("/tmp/nonexistent_phasesight_ranker.joblib"),
    )
    assert fallback_res.model_evidence["model_source"] == "physics_rule_fallback"
    assert fallback_res.status == STATUS_CANDIDATE_MECHANISMS
    assert fallback_res.model_evidence["candidate_mechanisms"][0]["mechanism"] == "unbalance"


def test_six_strict_diagnostic_output_states():
    """Verify all 6 honest states: Rejected, Outside Envelope, Within Baseline, Unknown, Uncertain, Candidate."""
    freqs = np.linspace(0.5, 120.0, 513)
    base = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02)
    unbal = _make_psd(freqs, 20.0, a1=16.0, a2=0.05, a3=0.02)

    # 1. MEASUREMENT_REJECTED (anchor contamination and low optical signal)
    r_contam = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        signal_quality="CONTAMINATED",
        anchor_contaminated=True,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=95.0,
    )
    assert r_contam.status == STATUS_MEASUREMENT_REJECTED
    assert r_contam.model_evidence["candidate_mechanisms"] == []
    assert r_contam.physical_evidence["anchor_status"] == "CONTAMINATED"

    r_low = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        signal_quality="LOW_SIGNAL",
        anchor_contaminated=False,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=95.0,
    )
    assert r_low.status == STATUS_MEASUREMENT_REJECTED
    assert r_low.model_evidence["candidate_mechanisms"] == []

    # 2. OUTSIDE_ENVELOPE (missing RPM, <2.3X bandwidth, <6 dB 1X prominence, no baseline)
    r_no_rpm = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=None,
        f_usable_hz=95.0,
    )
    assert r_no_rpm.status == STATUS_OUTSIDE_ENVELOPE

    r_bw = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=40.0,
    )
    assert r_bw.status == STATUS_OUTSIDE_ENVELOPE

    weak_sig = _make_psd(freqs, 20.0, a1=2e-4, a2=1e-4, a3=1e-4, bb=1e-3)
    r_weak_prom = diagnose_spectrum_pair(
        freqs=freqs,
        psd=weak_sig,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=95.0,
    )
    assert r_weak_prom.status == STATUS_OUTSIDE_ENVELOPE

    r_no_base = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        nominal_rpm=1200.0,
        f_usable_hz=95.0,
    )
    assert r_no_base.status == STATUS_OUTSIDE_ENVELOPE
    assert "0.999" in r_no_base.model_evidence["abstention_reason"]

    # 3. WITHIN_BASELINE (Normal baseline blocks fault emission unless force_evaluate=True)
    r_within = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
        baseline_status="Normal",
    )
    assert r_within.status == STATUS_WITHIN_BASELINE
    assert r_within.model_evidence["candidate_mechanisms"] == []

    r_forced = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
        baseline_status="Normal",
        force_evaluate=True,
    )
    assert r_forced.status == STATUS_CANDIDATE_MECHANISMS
    assert r_forced.model_evidence["candidate_mechanisms"][0]["mechanism"] == "unbalance"

    # 4. UNKNOWN_FAULT_PATTERN (bearing non-order tone + broadband elevation)
    r_bearing = diagnose_spectrum_pair(
        freqs=freqs,
        psd=_make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02, bearing_tone=0.5),
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
    )
    assert r_bearing.status == STATUS_UNKNOWN_FAULT_PATTERN
    assert r_bearing.model_evidence["candidate_mechanisms"] == []

    r_bb = diagnose_spectrum_pair(
        freqs=freqs,
        psd=_make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02, bb=1e-3),
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
    )
    assert r_bb.status == STATUS_UNKNOWN_FAULT_PATTERN

    # 5. MECHANISM_UNCERTAIN (ambiguous competing signatures lacking margin/prob)
    r_unc = diagnose_spectrum_pair(
        freqs=freqs,
        psd=_make_psd(freqs, 20.0, a1=3.2, a2=0.16, a3=0.06, ah=0.004),
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=75.0,
    )
    assert r_unc.status == STATUS_MECHANISM_UNCERTAIN
    assert r_unc.model_evidence["candidate_mechanisms"] == []

    # 6. CANDIDATE_MECHANISMS (strict physical & model evidence separated cleanly)
    assert r_forced.physical_evidence["delta_1x_db"] >= 11.5
    assert "delta_1x_db" in r_forced.physical_evidence
    assert "candidate_mechanisms" in r_forced.model_evidence
    assert "scope_disclosure" in r_forced.model_evidence
    assert r_forced.recommended_inspection


def test_textbook_synthetic_mechanism_rankings():
    """Verify synthetic textbook Unbalance, Misalignment, and Looseness rank #1 accurately."""
    freqs = np.linspace(0.5, 120.0, 513)
    base = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02, a4=0.01)

    # Unbalance (d1x = +12 dB) ranks unbalance #1 in both TIER_2X and TIER_3X
    unbal_psd = _make_psd(freqs, 20.0, a1=16.0, a2=0.05, a3=0.02, a4=0.01)
    for f_u, exp_tier in [(55.0, "TIER_2X"), (75.0, "TIER_3X")]:
        res_u = diagnose_spectrum_pair(
            freqs=freqs,
            psd=unbal_psd,
            baseline_freqs=freqs,
            baseline_psd=base,
            nominal_rpm=1200.0,
            f_usable_hz=f_u,
        )
        assert res_u.physical_evidence["observability_tier"] == exp_tier
        assert res_u.status == STATUS_CANDIDATE_MECHANISMS
        assert res_u.physical_evidence["delta_1x_db"] >= 11.5
        assert res_u.model_evidence["candidate_mechanisms"][0]["mechanism"] == "unbalance"

    # Misalignment (d2x = +12 dB, d1x = +2 dB) ranks misalignment #1
    mis_psd = _make_psd(freqs, 20.0, a1=1.6, a2=0.85, a3=0.02, a4=0.01)
    for f_u, exp_tier in [(55.0, "TIER_2X"), (75.0, "TIER_3X")]:
        res_m = diagnose_spectrum_pair(
            freqs=freqs,
            psd=mis_psd,
            baseline_freqs=freqs,
            baseline_psd=base,
            nominal_rpm=1200.0,
            f_usable_hz=f_u,
        )
        assert res_m.physical_evidence["observability_tier"] == exp_tier
        assert res_m.status == STATUS_CANDIDATE_MECHANISMS
        assert res_m.physical_evidence["delta_2x_db"] >= 11.5
        assert res_m.model_evidence["candidate_mechanisms"][0]["mechanism"] == "misalignment"

    # Looseness at TIER_3X against realistic baseline harmonics (1X, 2X, 3X + half-orders elevated)
    base_loose = _make_psd(
        freqs, 20.0, a1=1.0, a2=0.20, a3=0.10, a4=0.05, ah=0.01, asub=0.01, bb=5e-4
    )
    loose_psd = _make_psd(
        freqs, 20.0, a1=40.0, a2=7.0, a3=4.0, a4=2.0, ah=0.02, asub=0.01, bb=3e-3
    )
    res_l = diagnose_spectrum_pair(
        freqs=freqs,
        psd=loose_psd,
        baseline_freqs=freqs,
        baseline_psd=base_loose,
        nominal_rpm=1200.0,
        f_usable_hz=75.0,
    )
    assert res_l.physical_evidence["observability_tier"] == "TIER_3X"
    assert res_l.status == STATUS_CANDIDATE_MECHANISMS
    assert res_l.model_evidence["candidate_mechanisms"][0]["mechanism"] == "looseness"


def test_diagnostics_api_endpoints_end_to_end(client: TestClient):
    """Test /diagnostics/model-card, /health ML status, /evaluate, /evaluate-live, and /copilot."""
    # 0. Health endpoint includes ML artifact load telemetry & hosted demo toggle
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["model_loaded"] is True
    assert health["architecture"] in ("SoftVotingEnsemble", "RBF-SVM")
    assert isinstance(health["hosted_demo_mode"], bool)

    # 1. Model card endpoint
    card_resp = client.get("/api/v1/diagnostics/model-card")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["artifact_loaded"] is True
    assert card["selected_model"] in ("SoftVotingEnsemble", "RBF-SVM")
    assert card["artifact_size_kb"] > 100.0
    assert card["supported_tiers"] == ["TIER_2X", "TIER_3X", "TIER_4X"]

    # 2. Create asset calibrated to 8.5 Hz (510 RPM) & run 3 healthy portable baselines + changed run
    asset_resp = client.post(
        "/api/v1/assets",
        json={
            "name": "Portable Synth Rig",
            "nominal_speed_rpm": 510.0,
            "expected_fps": 60.0,
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            "asset_id": "ast_diag_portable",
        },
    )
    assert asset_resp.status_code == 201

    base_run_ids = []
    for _ in range(3):
        r = client.post(
            "/api/v1/runs/analyze",
            json={
                "preset_id": "portable_baseline",
                "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
                "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
                "asset_id": "ast_diag_portable",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["summary"].get("order_band_summary") is not None
        base_run_ids.append(body["run_id"])

    bsl_resp = client.post(
        "/api/v1/baselines/build",
        json={
            "asset_id": "ast_diag_portable",
            "run_ids": base_run_ids,
            "require_valid_axes": ["x"],
        },
    )
    assert bsl_resp.status_code == 201

    changed_resp = client.post(
        "/api/v1/runs/analyze",
        json={
            "preset_id": "portable_changed",
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            "asset_id": "ast_diag_portable",
        },
    )
    assert changed_resp.status_code == 200
    changed_run_id = changed_resp.json()["run_id"]

    # 3. Evaluate changed run against active healthy baseline -> CANDIDATE_MECHANISMS
    eval_resp = client.post(
        "/api/v1/diagnostics/evaluate",
        json={"run_id": changed_run_id},
    )
    assert eval_resp.status_code == 200
    diag = eval_resp.json()
    assert diag["status"] == STATUS_CANDIDATE_MECHANISMS
    assert diag["physical_evidence"]["observability_tier"] == "TIER_2X"
    assert diag["physical_evidence"]["delta_2x_db"] > 10.0
    assert diag["model_evidence"]["candidate_mechanisms"][0]["mechanism"] == "misalignment"
    assert diag["model_evidence"]["inference_ms"] < 50.0

    # 4. Evaluate with explicit baseline_run_id reference override & missing run 404
    ref_resp = client.post(
        "/api/v1/diagnostics/evaluate",
        json={"run_id": changed_run_id, "baseline_run_id": base_run_ids[0]},
    )
    assert ref_resp.status_code == 200
    assert ref_resp.json()["reference_source"] == "reference_run"
    assert ref_resp.json()["status"] == STATUS_CANDIDATE_MECHANISMS

    missing_resp = client.post(
        "/api/v1/diagnostics/evaluate",
        json={"run_id": "run_does_not_exist"},
    )
    assert missing_resp.status_code == 404

    # 5. Copilot offline fallback never fails or alters diagnostic structure
    cop_resp = client.post(
        "/api/v1/diagnostics/copilot",
        json={
            "diagnostic_result": diag,
            "question": "Why is misalignment ranked first?",
        },
    )
    assert cop_resp.status_code == 200
    cop = cop_resp.json()
    assert "answer" in cop
    assert isinstance(cop["available"], bool)
    if not cop["available"]:
        assert "Local Ollama not running" in cop["answer"]

    # 6. Live session evaluate-live handles active session cleanly
    start_resp = client.post(
        "/api/v1/sessions",
        json={
            "source_type": "video_replay",
            "preset_id": "portable_changed",
            "asset_id": "ast_diag_portable",
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            "playback_rate": 4.0,
            "loop": True,
        },
    )
    assert start_resp.status_code in (200, 201)
    sess_id = start_resp.json()["session_id"]
    try:
        # Poll briefly until live session reaches ACTIVE or at least confirm warmup response
        live_diag = None
        for _ in range(25):
            live_resp = client.post(
                "/api/v1/diagnostics/evaluate-live",
                json={"session_id": sess_id},
            )
            assert live_resp.status_code == 200
            live_diag = live_resp.json()
            if live_diag["status"] != STATUS_OUTSIDE_ENVELOPE:
                break
            time.sleep(0.15)
        assert live_diag is not None
        assert live_diag["model_evidence"]["inference_ms"] < 50.0
    finally:
        client.post(f"/api/v1/sessions/{sess_id}/stop")


def test_order_band_summary_serialization_and_model_card():
    """Verify OrderBandSummary roundtrip + median aggregation and model card helper."""
    freqs = np.linspace(0.5, 100.0, 513)
    p1 = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02)
    p2 = _make_psd(freqs, 20.0, a1=1.2, a2=0.06, a3=0.03)
    s1 = extract_order_band_summary(freqs, p1, nominal_rpm=1200.0, f_usable_hz=85.0)
    s2 = extract_order_band_summary(freqs, p2, nominal_rpm=1200.0, f_usable_hz=85.0)

    d1 = order_band_summary_to_dict(s1)
    r1 = order_band_summary_from_dict(d1)
    assert r1.f1_refined_hz == pytest.approx(s1.f1_refined_hz)
    assert r1.noise_floor_psd == pytest.approx(s1.noise_floor_psd)

    agg = aggregate_order_band_summaries([r1, s2])
    assert agg.band_energies["1x"] == pytest.approx(
        0.5 * (r1.band_energies["1x"] + s2.band_energies["1x"])
    )

    info = get_model_card_info()
    assert info["artifact_loaded"] is True
    assert info["model_source"] == "trained_rbf_svm"


def test_exp3a_guardrails_negative_deltas_and_moderate_pure_1x():
    """Exp 3A regression tests: reject non-elevated forced runs and avoid false misalignment on moderate 1X."""
    freqs = np.linspace(0.5, 225.0, 513)

    # Case 1a: All order + broadband deltas negative even with force_evaluate=True
    base_1k = _make_psd(freqs, 16.67, a1=2.0, a2=0.2, a3=0.1, a4=0.05, ah=0.01, bb=2e-4)
    neg_cur = _make_psd(freqs, 16.67, a1=1.2, a2=0.1, a3=0.04, a4=0.02, ah=0.006, bb=1e-4)
    r_neg = diagnose_spectrum_pair(
        freqs=freqs,
        psd=neg_cur,
        baseline_freqs=freqs,
        baseline_psd=base_1k,
        nominal_rpm=1000.0,
        f_usable_hz=225.0,
        baseline_status="Normal",
        force_evaluate=True,
    )
    assert r_neg.status == STATUS_MECHANISM_UNCERTAIN
    assert r_neg.model_evidence["candidate_mechanisms"] == []
    assert "no_positive_order_elevation" in r_neg.model_evidence["abstention_reason"]
    assert "reference baseline" in r_neg.recommended_inspection.lower()

    # Normal baseline with force_evaluate=False must still return WITHIN_BASELINE
    r_neg_normal = diagnose_spectrum_pair(
        freqs=freqs,
        psd=neg_cur,
        baseline_freqs=freqs,
        baseline_psd=base_1k,
        nominal_rpm=1000.0,
        f_usable_hz=225.0,
        baseline_status="Normal",
        force_evaluate=False,
    )
    assert r_neg_normal.status == STATUS_WITHIN_BASELINE
    assert r_neg_normal.model_evidence["candidate_mechanisms"] == []

    # Case 1b: Synchronous harmonics all strictly below baseline (-3..-8 dB), mild +3.8 dB half-order noise
    neg_sync_cur = _make_psd(freqs, 16.67, a1=1.0, a2=0.06, a3=0.015, a4=0.01, ah=0.025, bb=4e-5)
    r_neg_sync = diagnose_spectrum_pair(
        freqs=freqs,
        psd=neg_sync_cur,
        baseline_freqs=freqs,
        baseline_psd=base_1k,
        nominal_rpm=1000.0,
        f_usable_hz=225.0,
        force_evaluate=True,
    )
    assert r_neg_sync.status == STATUS_MECHANISM_UNCERTAIN
    assert r_neg_sync.model_evidence["candidate_mechanisms"] == []
    assert "no_positive_order_elevation" in r_neg_sync.model_evidence["abstention_reason"]

    # Case 2: Moderate pure-1X shift (+4.2 dB 1X, -0.7 dB 2X, -0.1 dB 3X) must classify directly
    # inside joint MAFAULDA+Brito TIER_4X (or TIER_2X on legacy bundles) without false misalignment.
    base_3k = _make_psd(freqs, 50.0, a1=2.0, a2=0.2, a3=0.1, a4=0.05, ah=0.01, bb=1e-4)
    mod_1x_cur = _make_psd(freqs, 50.0, a1=5.3, a2=0.17, a3=0.095, a4=0.05, ah=0.015, bb=1e-4)
    r_mod = diagnose_spectrum_pair(
        freqs=freqs,
        psd=mod_1x_cur,
        baseline_freqs=freqs,
        baseline_psd=base_3k,
        nominal_rpm=3000.0,
        f_usable_hz=225.0,
        force_evaluate=True,
    )
    assert r_mod.physical_evidence["observability_tier"] == "TIER_4X"
    assert (
        "TIER_4X" in r_mod.model_evidence["scope_disclosure"]
        or "TIER_2X" in r_mod.model_evidence["scope_disclosure"]
    )
    assert r_mod.status in (STATUS_CANDIDATE_MECHANISMS, STATUS_MECHANISM_UNCERTAIN)
    if r_mod.status == STATUS_CANDIDATE_MECHANISMS:
        assert r_mod.model_evidence["candidate_mechanisms"][0]["mechanism"] == "unbalance"
    else:
        assert r_mod.model_evidence["candidate_mechanisms"] == []


def test_broadband_dominant_margin_accepts_textbook_2x_misalignment():
    """Tightened +6.0 dB broadband dominance margin prevents false OOD rejection on severe 2X faults."""
    freqs = np.linspace(0.5, 120.0, 513)
    base = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02, ah=0.015, asub=0.015, bb=1e-5)
    # Mirror MAFAULDA Ch1: strong 2X (+16 dB) with elevated broadband (~+19.8 dB > bb_p99) sits within +6 dB margin
    cur_mis = _make_psd(freqs, 20.0, a1=1.7, a2=2.1, a3=0.02, ah=0.02, asub=0.02, bb=9.8e-4)
    res_mis = diagnose_spectrum_pair(
        freqs=freqs,
        psd=cur_mis,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=55.0,
        force_evaluate=True,
    )
    assert res_mis.physical_evidence["delta_2x_db"] >= 15.0
    assert res_mis.physical_evidence["delta_broadband_db"] > res_mis.physical_evidence["delta_2x_db"] + 3.0
    assert res_mis.physical_evidence["delta_broadband_db"] <= res_mis.physical_evidence["delta_2x_db"] + 6.0
    assert res_mis.status == STATUS_CANDIDATE_MECHANISMS
    assert res_mis.model_evidence["candidate_mechanisms"][0]["mechanism"] == "misalignment"


def test_v2_metrology_pre_gate_blocks_ml_even_with_force_evaluate(monkeypatch: pytest.MonkeyPatch):
    """REJECTED MeasurementValidity unconditionally blocks ML even on clean faults with force_evaluate=True."""
    from phasesight.metrology import (
        ML_DIAGNOSTICS,
        PIXEL_SPECTRUM,
        REASON_PARALLAX_EXCEEDS_SNR,
        FrequencyEnvelope,
        MeasurementValidity,
    )
    import phasesight.ml.inference as ml_inf

    freqs = np.linspace(0.5, 120.0, 513)
    base = _make_psd(freqs, 20.0, a1=1.0, a2=0.05, a3=0.02, a4=0.01)
    unbal = _make_psd(freqs, 20.0, a1=16.0, a2=0.05, a3=0.02, a4=0.01)

    def _forbid_model_load(*args, **kwargs):
        raise AssertionError("ML ranker must NOT be loaded or invoked when MeasurementValidity blocks ML_DIAGNOSTICS")

    monkeypatch.setattr(ml_inf, "load_fault_ranker", _forbid_model_load)

    env_rej = FrequencyEnvelope(
        f_min_hz=0.5,
        f_max_hz=80.0,
        nyquist_hz=100.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=80.0,
        exposure_attenuation_quantified=True,
    )
    rejected_val = MeasurementValidity(
        calibration_state="CALIBRATED_PLANAR",
        validity_state="REJECTED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_rej,
        permitted_analyses=[PIXEL_SPECTRUM],
        reasons=[REASON_PARALLAX_EXCEEDS_SNR],
    )

    res_rej = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unbal,
        baseline_freqs=freqs,
        baseline_psd=base,
        nominal_rpm=1200.0,
        f_usable_hz=80.0,
        force_evaluate=True,
        validity=rejected_val,
    )
    assert res_rej.status == STATUS_MEASUREMENT_REJECTED
    assert res_rej.model_evidence["candidate_mechanisms"] == []
    assert res_rej.model_evidence["abstention_label"] == STATUS_MEASUREMENT_REJECTED
    assert REASON_PARALLAX_EXCEEDS_SNR in res_rej.model_evidence["abstention_reason"]

    # Also verify valid MeasurementValidity caps f_usable_hz via frequency_envelope.f_max_hz
    monkeypatch.undo()
    env_tight = FrequencyEnvelope(
        f_min_hz=0.5,
        f_max_hz=50.0,  # 1800 RPM -> 30 Hz 1X -> TIER_2X requires 2.3 * 30 = 69 Hz!
        nyquist_hz=120.0,
        limiting_factor="EXPOSURE_SINC",
        phase_f_max_hz=50.0,
        exposure_attenuation_quantified=True,
    )
    tight_val = MeasurementValidity(
        calibration_state="CALIBRATED_PLANAR",
        validity_state="VALID",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_tight,
        permitted_analyses=[PIXEL_SPECTRUM, ML_DIAGNOSTICS],
        reasons=[],
    )
    res_capped = diagnose_spectrum_pair(
        freqs=freqs,
        psd=_make_psd(freqs, 30.0, a1=16.0, a2=0.05, a3=0.02),
        baseline_freqs=freqs,
        baseline_psd=_make_psd(freqs, 30.0, a1=1.0, a2=0.05, a3=0.02),
        nominal_rpm=1800.0,
        f_usable_hz=100.0,  # would mistakenly pass without envelope cap
        validity=tight_val,
    )
    assert res_capped.status == STATUS_OUTSIDE_ENVELOPE
    assert res_capped.physical_evidence["f_usable_hz"] == pytest.approx(50.0)


