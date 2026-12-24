"""Targeted regression tests for Waves 1-3 system audit bug fixes."""

from __future__ import annotations

import builtins
import collections
import math
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.deps import reset_dependencies
from backend.main import create_app
from backend.presets import resolve_video_path, validate_client_media_path
from backend.ws import _MESH_PROGRESS_EVENTS, publish_mesh_progress
from phasesight.baseline import SpatialBaseline
from phasesight.calibration.planar import _validate_non_collinear_quad, fit_planar_homography
from phasesight.capture import (
    acquisition_metadata_from_stability,
    calculate_timestamp_stability,
    compute_frequency_envelope,
)
from phasesight.diagnostics import build_next_inspection_plan, evaluate_spatial_physics, run_two_layer_diagnostics
from phasesight.ego_motion.compensator import _estimate_rotational_vs_translational
from phasesight.env import is_hosted_environment
from phasesight.metrology.coverage import compute_coverage_report
from phasesight.metrology.uncertainty import evaluate_mesh_metrology
from phasesight.modal.vibefield import compute_vibefield
from phasesight.monitoring.rtsp_adapter import grab_single_stream_frame, validate_stream_url
from phasesight.monitoring.session import (
    MeshMonitoringConfig,
    MeshMonitoringSession,
    MonitoringConfig,
    MonitoringSession,
)
from phasesight.synthetic import generate_multipoint_ods_video
from phasesight.tracker import ROI
from phasesight.video import _sanitize_json_obj, analyse_video, analyse_video_mesh
from phasesight.virtual_sensors.mesh import VirtualSensorMeshTracker
from phasesight.virtual_sensors.models import OdsResult, VirtualSensorSpec


def test_next_action_returns_blockers_for_all_rejected_states() -> None:
    """REJECTED states (including REJECTED_LOW_TEXTURE, DROPPED_FRAMES, unknown) must emit BLOCKER."""
    for reason in (
        "REJECTED_LOW_TEXTURE",
        "DROPPED_FRAMES_EXCESSIVE",
        "REJECTED_SATURATED",
        "FUTURE_UNKNOWN_REJECTION_CODE",
    ):
        plan = build_next_inspection_plan(
            validity_state="REJECTED",
            validity_reasons=[reason],
            layer2_status="MEASUREMENT_REJECTED",
        )
        assert plan[0]["priority"] == "BLOCKER", f"{reason} produced {plan[0]}"
        assert plan[0]["code"] != "ROUTINE_RESCREEN"


def test_ws_mesh_progress_clean_disconnect_evicts_completed_run() -> None:
    """Disconnecting /ws/v1/mesh/{run_id}/progress must not raise NameError and must evict completed keys."""
    run_id = "mesh_progress_audit_test"
    _MESH_PROGRESS_EVENTS.pop(run_id, None)
    publish_mesh_progress(run_id, "completed", 10, 10, eta_s=0.0)
    app = create_app()
    with TestClient(app) as client:
        with client.websocket_connect(f"/ws/v1/mesh/{run_id}/progress") as ws:
            msg = ws.receive_json()
            assert msg["stage"] == "completed"
    assert run_id not in _MESH_PROGRESS_EVENTS


def test_presets_upload_id_and_media_path_traversal_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Path traversal via upload_id or video_path must be rejected; hosted mode scopes FS roots."""
    with pytest.raises(ValueError, match="traversal"):
        validate_client_media_path("../secret.mp4", tmp_path)

    monkeypatch.setenv("PHASESIGHT_HOSTED_MODE", "1")
    outside = tmp_path.parent / "outside.mp4"
    with pytest.raises(ValueError, match="forbidden"):
        validate_client_media_path(str(outside), tmp_path)

    inside = tmp_path / "clip.mp4"
    resolved = validate_client_media_path(str(inside), tmp_path)
    assert resolved == inside.resolve()

    with pytest.raises(ValueError, match="Invalid upload_id"):
        resolve_video_path(None, "../../etc/passwd", tmp_path)

    reset_dependencies()
    monkeypatch.setenv("PHASESIGHT_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(tmp_path / "storage"))
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/v1/videos/stream", params={"upload_id": "../../etc/passwd"})
        assert resp.status_code in (400, 404)
    reset_dependencies()


def test_rtsp_adapter_blocks_metadata_ssrf_and_hosted_private_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloud metadata hosts are always blocked; file:// and loopback are blocked in hosted mode."""
    with pytest.raises(ValueError, match="metadata|link-local"):
        validate_stream_url("http://169.254.169.254/latest/meta-data/")

    monkeypatch.setenv("PHASESIGHT_HOSTED_MODE", "1")
    with pytest.raises(ValueError, match="disabled|blocked"):
        validate_stream_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="disabled|blocked"):
        validate_stream_url("rtsp://127.0.0.1:8554/live")


def test_compensator_signed_roll_edge_rms_accurate() -> None:
    """Pure sinusoidal 1.0 deg RMS roll must yield un-underestimated edge RMS and flag instability."""
    n_frames = 120
    half_span = 120.0
    anchors = np.array(
        [
            [320.0 - half_span, 240.0],
            [320.0 + half_span, 240.0],
        ],
        dtype=np.float64,
    )
    center = np.mean(anchors, axis=0)
    t = np.arange(n_frames, dtype=np.float64) / 60.0
    theta_rad = np.radians(1.0 * math.sqrt(2.0)) * np.sin(2.0 * math.pi * 3.0 * t)
    disp = np.zeros((len(anchors), n_frames, 2), dtype=np.float64)
    for k, th in enumerate(theta_rad):
        c, s = math.cos(th), math.sin(th)
        r_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
        for i, pt in enumerate(anchors):
            rel = pt - center
            disp[i, k] = (r_mat @ rel) - rel
    mask = np.ones((len(anchors), n_frames), dtype=bool)
    roll_deg_rms, trans_rms, rot_edge_rms, is_instab = _estimate_rotational_vs_translational(
        [0, 1], anchors, disp, mask, n_frames
    )
    expected_edge_rms = float(np.std(np.sin(theta_rad) * half_span))
    assert roll_deg_rms == pytest.approx(1.0, rel=0.05)
    assert trans_rms < 1e-6
    assert rot_edge_rms == pytest.approx(expected_edge_rms, rel=0.05)
    assert is_instab is True


def test_vibefield_baseline_diff_invariant_to_global_phase_shift() -> None:
    """Identical ODS rotated by an arbitrary global phase shift must yield ~0 baseline_diff_mag_grid."""
    positions = {
        "S1": (150.0, 150.0),
        "S2": (450.0, 150.0),
        "S3": (450.0, 350.0),
        "S4": (150.0, 350.0),
    }
    sids = ["S1", "S2", "S3", "S4"]
    amps = [1.2, 0.8, 1.5, 0.6]
    phases_cur = [0.0, 180.0, 10.0, -170.0]
    phases_base = [p + 137.0 for p in phases_cur]
    ods_cur = OdsResult(
        frequency_hz=16.7,
        order_multiple=1.0,
        reference_sensor_id="S1",
        sensor_ids=sids,
        amplitudes=amps,
        phases_deg=phases_cur,
        phase_unc_deg=[0.1] * 4,
        coherences=[0.99] * 4,
        valid_mask=[True] * 4,
    )
    ods_base = OdsResult(
        frequency_hz=16.7,
        order_multiple=1.0,
        reference_sensor_id="S3",
        sensor_ids=sids,
        amplitudes=amps,
        phases_deg=phases_base,
        phase_unc_deg=[0.1] * 4,
        coherences=[0.99] * 4,
        valid_mask=[True] * 4,
    )
    vf_same = compute_vibefield(
        ods_cur, positions, grid_width=41, grid_height=31, frame_width=640, frame_height=480, baseline_ods=ods_base
    )
    assert vf_same.baseline_diff_mag_grid is not None
    assert float(np.nanmax(vf_same.baseline_diff_mag_grid)) < 1e-9

    ods_changed = OdsResult(
        frequency_hz=16.7,
        order_multiple=1.0,
        reference_sensor_id="S3",
        sensor_ids=sids,
        amplitudes=[1.2, 2.2, 1.5, 0.6],
        phases_deg=phases_base,
        phase_unc_deg=[0.1] * 4,
        coherences=[0.99] * 4,
        valid_mask=[True] * 4,
    )
    vf_diff = compute_vibefield(
        ods_cur, positions, grid_width=41, grid_height=31, frame_width=640, frame_height=480, baseline_ods=ods_changed
    )
    assert vf_diff.baseline_diff_mag_grid is not None
    assert float(np.nanmax(vf_diff.baseline_diff_mag_grid)) > 1.0


def test_planar_regular_9x6_checkerboard_validates_and_fits() -> None:
    """Row-major 9x6 checkerboard must pass _validate_planar_points and fit a planar homography."""
    cols, rows = 9, 6
    world_pts = np.array([(c * 25.0, r * 25.0) for r in range(rows) for c in range(cols)], dtype=np.float64)
    img_pts = world_pts * 2.5 + np.array([100.0, 80.0])
    _validate_non_collinear_quad(img_pts, name="checkerboard_img", min_height=2.0)
    cal = fit_planar_homography(img_pts, world_pts, calibration_id="cal_grid_9x6")
    assert cal.level == "PLANAR_CALIBRATED"
    assert cal.reprojection_rmse_px is not None and cal.reprojection_rmse_px < 1e-6


def test_coverage_negative_constant_bias_fails() -> None:
    """Negative optical bias on a constant reference must fail slope/coverage check."""
    n = 35
    ref = np.ones(n, dtype=np.float64) * 5.0
    u_opt = np.ones(n, dtype=np.float64) * 0.05
    u_ref = np.ones(n, dtype=np.float64) * 0.01
    opt = ref - 10.0 * u_opt
    rep = compute_coverage_report(opt, ref, u_opt, u_ref, min_trials=30)
    assert rep.ols_slope == 0.0
    assert rep.passed is False


def test_video_matplotlib_fallback_and_json_nan_sanitize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """analyse_video must not crash with UnboundLocalError if matplotlib is absent; _sanitize_json_obj strips NaN/Inf."""
    assert _sanitize_json_obj({"a": float("nan"), "b": [1.0, float("inf")]}) == {"a": None, "b": [1.0, None]}

    import cv2

    vid_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (160, 120))
    rng = np.random.default_rng(3)
    tex = rng.integers(30, 220, size=(120, 160), dtype=np.uint8)
    for _ in range(40):
        writer.write(cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR))
    writer.release()

    real_import = builtins.__import__

    def _block_mpl(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("simulated missing matplotlib")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_mpl)
    out = analyse_video(
        vid_path,
        target_roi=ROI(x=30, y=30, width=32, height=32),
        anchor_roi=ROI(x=95, y=30, width=32, height=32),
        output_dir=tmp_path / "out",
        fps_override=60.0,
    )
    assert out["outputs"]["plot"] is None


def test_monitoring_sessions_bound_pending_traces_and_track_replay_idle() -> None:
    """V1 pending_traces is bounded at <= 2000; replay with 0 WS clients accumulates idle time."""
    cfg = MonitoringConfig(
        session_id="sess_bound",
        source_type="video_replay",
        target_roi=ROI(20, 20, 32, 32),
        anchor_roi=ROI(80, 20, 32, 32),
    )
    s1 = MonitoringSession(cfg)
    assert isinstance(s1.pending_traces, collections.deque)
    assert s1.pending_traces.maxlen == 2000
    for i in range(2500):
        s1.pending_traces.append({"t": float(i)})
    assert len(s1.pending_traces) == 2000

    frame = np.random.default_rng(11).integers(40, 220, size=(120, 160), dtype=np.uint8)
    sensors = [
        VirtualSensorSpec(
            sensor_id="T1",
            label="Target",
            role="TARGET",
            asset_id="a1",
            bbox_xywh=(20, 20, 32, 32),
            ref_center_px=(36.0, 36.0),
        ),
        VirtualSensorSpec(
            sensor_id="A1",
            label="Anchor",
            role="STATIC_ANCHOR",
            asset_id="a1",
            bbox_xywh=(90, 20, 32, 32),
            ref_center_px=(106.0, 36.0),
        ),
    ]
    mesh_sess = MeshMonitoringSession(
        MeshMonitoringConfig(
            session_id="mesh_idle_test",
            source_type="video_replay",
            sensors=sensors,
            expected_fps=60.0,
        )
    )
    mesh_sess.ingest_frame(frame, timestamp_s=0.0)
    mesh_sess._last_activity_monotonic -= 5.0
    mesh_sess.ingest_frame(frame, timestamp_s=0.05)
    assert mesh_sess.idle_seconds() >= 4.5


def test_mesh_tracker_preserves_explicit_1d_directional_spec_under_auto() -> None:
    """Explicit 1D_DIRECTIONAL + valid_axis_unit on a 2D textured patch must not be overwritten to 2D_FULL."""
    rng = np.random.default_rng(5)
    frame = rng.integers(30, 220, size=(120, 120), dtype=np.uint8)
    spec = VirtualSensorSpec(
        sensor_id="T1",
        label="Edge",
        role="TARGET",
        asset_id="a1",
        bbox_xywh=(30, 30, 41, 41),
        ref_center_px=(50.0, 50.0),
        tracker_algo="AUTO",
        dof_mode="1D_DIRECTIONAL",
        valid_axis_unit=(0.0, 1.0),
    )
    tracker = VirtualSensorMeshTracker(frame, [spec])
    assert tracker.sensors[0].dof_mode == "1D_DIRECTIONAL"
    assert tracker.sensors[0].valid_axis_unit == pytest.approx((0.0, 1.0))


def test_periodic_stutter_rejected_unstable_not_bypassed_by_mad() -> None:
    """REJECTED_UNSTABLE stutter with collapsed MAD==0 must propagate to REJECTED metrology validity."""
    dt_pattern = np.array([1.0, 1.0, 1.0, 0.6, 1.4], dtype=np.float64) / 60.0
    dts = np.tile(dt_pattern, 30)
    ts = np.concatenate([[0.0], np.cumsum(dts)])
    stab = calculate_timestamp_stability(ts, nominal_fps=60.0)
    assert stab.status == "REJECTED_UNSTABLE"
    assert stab.robust_jitter_ratio == pytest.approx(0.0, abs=1e-9)

    acq_meta = acquisition_metadata_from_stability(stab, width=320, height=240)
    env = compute_frequency_envelope(acq_meta, window_duration_s=float(ts[-1]))
    sensors = [
        VirtualSensorSpec(
            sensor_id="T1",
            label="Target",
            role="TARGET",
            asset_id="a1",
            bbox_xywh=(60, 60, 32, 32),
            ref_center_px=(76.0, 76.0),
        )
    ]
    validity, _, _ = evaluate_mesh_metrology(acq_meta, env, sensors)
    assert validity.validity_state == "REJECTED"


def test_mesh_analysis_single_dropped_frame_warning_jitter_no_crash(tmp_path: Path) -> None:
    """1 isolated dropped frame (WARNING_JITTER) must not raise ValueError in analyse_video_mesh."""
    vid_file = tmp_path / "drop_test.avi"
    out = generate_multipoint_ods_video(
        output_path=vid_file,
        fps=60.0,
        duration_s=1.6,
        frequency_hz=12.0,
        include_static_anchor=True,
    )
    cap = cv2.VideoCapture(str(vid_file))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    ts = np.arange(len(frames), dtype=np.float64) / 60.0
    keep = np.ones(len(frames), dtype=bool)
    keep[len(frames) // 2] = False
    frames_drop = [f for f, k in zip(frames, keep) if k]
    ts_drop = ts[keep]

    res = analyse_video_mesh(
        vid_file,
        out.sensors,
        fps_override=60.0,
        frames_override=frames_drop,
        timestamps_override_s=ts_drop,
        nperseg=32,
    )
    assert "measurement_validity" in res
    assert len(res["sensors"]) == len(out.sensors)


def test_mesh_analysis_uses_measured_fps_over_mislabeled_header(tmp_path: Path) -> None:
    """CSD and ODS extraction must follow acq_meta.measured_fps when container FPS header mismatches."""
    vid_file = tmp_path / "fps_mismatch.avi"
    out = generate_multipoint_ods_video(
        output_path=vid_file,
        fps=120.0,
        duration_s=1.2,
        frequency_hz=18.0,
        include_static_anchor=True,
    )
    cap = cv2.VideoCapture(str(vid_file))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    ts_120 = np.arange(len(frames), dtype=np.float64) / 120.0

    res = analyse_video_mesh(
        vid_file,
        out.sensors,
        fps_override=60.0,
        frames_override=frames,
        timestamps_override_s=ts_120,
        nperseg=64,
    )
    assert res["ods_results"]
    assert abs(float(res["ods_results"][0]["frequency_hz"]) - 18.0) <= 2.5


def test_hosted_environment_recognizes_hosted_demo_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unified hosted detector honors RENDER, PHASESIGHT_HOSTED_MODE, PHASESIGHT_HOSTED_DEMO, and PHASESIGHT_DEMO_MODE."""
    for var in ("RENDER", "PHASESIGHT_HOSTED_MODE", "PHASESIGHT_HOSTED_DEMO", "PHASESIGHT_DEMO_MODE"):
        monkeypatch.delenv(var, raising=False)
    assert is_hosted_environment() is False

    monkeypatch.setenv("PHASESIGHT_HOSTED_DEMO", "true")
    assert is_hosted_environment() is True
    monkeypatch.delenv("PHASESIGHT_HOSTED_DEMO", raising=False)
    monkeypatch.setenv("PHASESIGHT_DEMO_MODE", "1")
    assert is_hosted_environment() is True


def test_rtsp_ssrf_cgnat_trailing_dot_and_credential_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trailing-dot metadata host, RFC 6598 CGNAT in hosted mode, and credential masking work cleanly."""
    with pytest.raises(ValueError, match="metadata|link-local"):
        validate_stream_url("http://metadata.google.internal./computeMetadata/v1/")

    monkeypatch.setenv("PHASESIGHT_HOSTED_MODE", "1")
    with pytest.raises(ValueError, match="Non-public|blocked"):
        validate_stream_url("http://100.100.100.200/latest/")

    class _DummyCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    monkeypatch.delenv("PHASESIGHT_HOSTED_MODE", raising=False)
    with pytest.raises(RuntimeError) as exc_info:
        grab_single_stream_frame(
            "rtsp://admin:super_secret_pw@example.invalid:554/stream",
            capture_factory=lambda _u: _DummyCap(),
        )
    assert "super_secret_pw" not in str(exc_info.value)


def test_spatial_rules_uses_ods_units_mm_for_ratio_uncertainty() -> None:
    """evaluate_spatial_physics must pass mesh_result['ods_units']=='mm' so u_ind uses mm scale."""
    base_ods = OdsResult(
        frequency_hz=16.7,
        order_multiple=1.0,
        reference_sensor_id="T1",
        sensor_ids=["T1", "T2"],
        amplitudes=[0.05, 0.02],
        phases_deg=[0.0, 10.0],
        phase_unc_deg=[0.2, 0.3],
        coherences=[0.99, 0.99],
        valid_mask=[True, True],
    )
    cur_ods = OdsResult(
        frequency_hz=16.7,
        order_multiple=1.0,
        reference_sensor_id="T1",
        sensor_ids=["T1", "T2"],
        amplitudes=[0.20, 0.08],
        phases_deg=[0.0, 12.0],
        phase_unc_deg=[0.2, 0.3],
        coherences=[0.99, 0.99],
        valid_mask=[True, True],
    )
    sb = SpatialBaseline(
        baseline_id="sb_mm",
        asset_id="a_mm",
        sensor_ids=["T1", "T2"],
        reference_ods_by_freq={"16.7": base_ods},
    )
    mesh_res = {
        "fps_used": 500.0,
        "ods_units": "mm",
        "ods_results": [cur_ods.to_dict()],
        "sensors": [
            {
                "spec": {"sensor_id": "T1", "role": "TARGET", "dof_mode": "2D_FULL"},
                "valid_frame_fraction": 1.0,
                "x_axis": {
                    "signal_quality": "VALID",
                    "dominant_frequency_hz": 16.7,
                    "rms_displacement_px": 1.0,
                    "rms_displacement_mm": 0.1414,
                    "peak_to_median_db": 20.0,
                    "synchronous_1x_frequency_hz": 16.7,
                    "synchronous_1x_prominence_db": 20.0,
                    "synchronous_2x_prominence_db": 4.0,
                },
                "y_axis": None,
            },
            {
                "spec": {"sensor_id": "T2", "role": "TARGET", "dof_mode": "2D_FULL"},
                "valid_frame_fraction": 1.0,
                "x_axis": {
                    "signal_quality": "VALID",
                    "dominant_frequency_hz": 16.7,
                    "rms_displacement_px": 0.4,
                    "rms_displacement_mm": 0.0566,
                    "peak_to_median_db": 18.0,
                },
                "y_axis": None,
            },
        ],
        "measurement_validity": {
            "validity_state": "VALID",
            "calibration_state": "CALIBRATED_PLANAR",
            "uncertainty_state": "MODEL_ESTIMATED_UNVALIDATED",
            "permitted_analyses": ["PIXEL_SPECTRUM", "PHYSICAL_DISPLACEMENT", "ODS", "ML_DIAGNOSTICS"],
            "reasons": [],
            "frequency_envelope": {
                "f_min_hz": 0.5,
                "f_max_hz": 210.0,
                "nyquist_hz": 250.0,
                "limiting_factor": "NYQUIST_GUARD",
            },
        },
        "uncertainty_budgets": {
            "T1": {
                "sensor_id": "T1",
                "u_tracking_px": 0.05,
                "u_ego_residual_px": 0.0,
                "u_parallax_px": 0.0,
                "u_calibration_rel": 0.02,
                "u_combined_disp_px": 0.05,
                "u_combined_disp_mm": 0.00707,
                "u_expanded_95_disp_px": 0.1,
                "u_expanded_95_disp_mm": 0.01414,
                "k_factor": 2.0,
                "dof_effective": 100.0,
            }
        },
    }
    report = evaluate_spatial_physics(mesh_res, spatial_baseline=sb, nominal_rpm=1000.0)
    ratio_ind = next(i for i in report.indicators if i.indicator_name == "amplitude_ratio_vs_baseline")
    assert ratio_ind.uncertainty is not None
    # With px leaked as mm (u=0.05 instead of 0.00707), uncertainty would be ~4.19 instead of ~0.59
    assert ratio_ind.uncertainty < 1.0


def test_fusion_broadband_ood_spike_not_suppressed_at_gate3() -> None:
    """Broadband +14 dB jump with quiet 1X/2X must reach Gate 4 OOD instead of WITHIN_BASELINE."""
    freqs = np.linspace(1.0, 200.0, 400)
    f1 = 20.0
    base_psd = 1e-6 + 5e-2 * np.exp(-0.5 * ((freqs - f1) / 0.8) ** 2)
    curr_psd = 3e-5 + 5e-2 * np.exp(-0.5 * ((freqs - f1) / 0.8) ** 2)
    base_ods = OdsResult(
        frequency_hz=f1,
        order_multiple=1.0,
        reference_sensor_id="T1",
        sensor_ids=["T1", "T2"],
        amplitudes=[0.12, 0.10],
        phases_deg=[0.0, 5.0],
        phase_unc_deg=[0.5, 0.5],
        coherences=[0.99, 0.99],
        valid_mask=[True, True],
    )
    sb = SpatialBaseline(
        baseline_id="sb_bb",
        asset_id="a_bb",
        sensor_ids=["T1", "T2"],
        reference_ods_by_freq={"20.0": base_ods},
    )
    mesh_res = {
        "fps_used": 500.0,
        "ods_units": "px",
        "ods_results": [base_ods.to_dict()],
        "measurement_validity": {
            "validity_state": "VALID",
            "calibration_state": "PIXEL_ONLY",
            "uncertainty_state": "MODEL_ESTIMATED_UNVALIDATED",
            "permitted_analyses": ["PIXEL_SPECTRUM", "ODS", "ML_DIAGNOSTICS"],
            "reasons": [],
            "frequency_envelope": {
                "f_min_hz": 0.5,
                "f_max_hz": 200.0,
                "nyquist_hz": 250.0,
                "limiting_factor": "NYQUIST_GUARD",
            },
        },
        "sensors": [
            {
                "spec": {"sensor_id": "T1", "role": "TARGET", "dof_mode": "2D_FULL"},
                "valid_frame_fraction": 1.0,
                "x_axis": {
                    "signal_quality": "VALID",
                    "dominant_frequency_hz": f1,
                    "rms_displacement_px": 0.12,
                    "peak_to_median_db": 22.0,
                    "frequencies": freqs.tolist(),
                    "psd": curr_psd.tolist(),
                    "synchronous_1x_frequency_hz": f1,
                    "synchronous_1x_prominence_db": 22.0,
                    "synchronous_2x_prominence_db": 2.0,
                },
                "y_axis": None,
            },
            {
                "spec": {"sensor_id": "T2", "role": "TARGET", "dof_mode": "2D_FULL"},
                "valid_frame_fraction": 1.0,
                "x_axis": {
                    "signal_quality": "VALID",
                    "dominant_frequency_hz": f1,
                    "rms_displacement_px": 0.10,
                    "peak_to_median_db": 20.0,
                    "frequencies": freqs.tolist(),
                    "psd": curr_psd.tolist(),
                    "synchronous_1x_frequency_hz": f1,
                    "synchronous_1x_prominence_db": 20.0,
                    "synchronous_2x_prominence_db": 2.0,
                },
                "y_axis": None,
            },
        ],
    }
    res = run_two_layer_diagnostics(
        mesh_res,
        spatial_baseline=sb,
        nominal_rpm=1200.0,
        baseline_freqs=freqs,
        baseline_psd=base_psd,
    )
    assert res.layer1_physics.status == "HEALTHY_CONSISTENT"
    assert res.layer2_ml is not None
    assert res.layer2_ml["status"] != "WITHIN_BASELINE"


def test_stopped_mesh_session_ignores_late_frames_and_does_not_resurrect() -> None:
    """STOPPED MeshMonitoringSession must ignore late frames and stay STOPPED on telemetry reads."""
    frame = np.random.default_rng(17).integers(40, 220, size=(120, 160), dtype=np.uint8)
    sensors = [
        VirtualSensorSpec("T1", "Target", "TARGET", "a1", (20, 20, 32, 32), (36.0, 36.0)),
        VirtualSensorSpec("A1", "Anchor", "STATIC_ANCHOR", "a1", (90, 20, 32, 32), (106.0, 36.0)),
    ]
    sess = MeshMonitoringSession(
        MeshMonitoringConfig(
            session_id="mesh_stop_test",
            source_type="video_replay",
            sensors=sensors,
            expected_fps=60.0,
        )
    )
    assert sess.ingest_frame(frame, timestamp_s=0.0) is not None
    sess.stop_and_persist(storage=None, persist_run=False)
    assert sess.state == "STOPPED"
    assert sess.ingest_frame(frame, timestamp_s=0.05) is None
    telem = sess.get_rolling_telemetry()
    assert telem["state"] == "STOPPED"


def test_cors_wildcard_disables_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """PHASESIGHT_ALLOWED_ORIGINS=* must not combine allow_credentials=True with origin reflection."""
    reset_dependencies()
    monkeypatch.setenv("PHASESIGHT_ALLOWED_ORIGINS", "*")
    monkeypatch.setenv("PHASESIGHT_DB_PATH", str(tmp_path / "cors.db"))
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(tmp_path / "cors_storage"))
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/v1/health", headers={"Origin": "https://attacker.example"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-credentials", "").lower() != "true"
    reset_dependencies()


def test_disturbance_lab_frame_drops_no_nameerror(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """POST /api/disturbance-lab/run on ladisk_plate_2d with frame drops must return 200 (no warnings NameError)."""
    reset_dependencies()
    monkeypatch.setenv("PHASESIGHT_DB_PATH", str(tmp_path / "disturb.db"))
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(tmp_path / "disturb_storage"))
    app = create_app()
    with TestClient(app) as client:
        presets_resp = client.get("/api/v1/videos/presets")
        assert presets_resp.status_code == 200
        presets_data = presets_resp.json()
        preset_list = presets_data if isinstance(presets_data, list) else presets_data.get("presets", [])
        plate_preset = next(p for p in preset_list if p.get("preset_id") == "ladisk_plate_2d")
        plate_sensors = plate_preset.get("default_sensors") or plate_preset.get("sensors") or []
        if not plate_sensors:
            plate_sensors = [
                {
                    "sensor_id": "T1",
                    "label": "Plate T1",
                    "role": "TARGET",
                    "asset_id": "ladisk_plate_2d",
                    "bbox_xywh": [120, 120, 31, 31],
                    "ref_center_px": [135.5, 135.5],
                },
                {
                    "sensor_id": "T2",
                    "label": "Plate T2",
                    "role": "TARGET",
                    "asset_id": "ladisk_plate_2d",
                    "bbox_xywh": [200, 200, 31, 31],
                    "ref_center_px": [215.5, 215.5],
                },
            ]
        for drop_rate in (0.05, 0.20):
            resp = client.post(
                "/api/disturbance-lab/run",
                json={
                    "preset_id": "ladisk_plate_2d",
                    "sensors": plate_sensors,
                    "fps_override": float(plate_preset.get("recommended_fps_override") or 1000.0),
                    "config": {"frame_drop_rate": drop_rate},
                },
            )
            assert resp.status_code == 200, f"drop_rate={drop_rate}: {resp.text}"
            payload = resp.json()
            result = payload.get("result", payload)
            assert "perturbed_validity_state" in result
            assert "layer2_ml_status" in result
    reset_dependencies()


def test_automesh_sorts_targets_left_to_right() -> None:
    """AutoMesh must assign auto_T1..auto_TN in monotonic left-to-right order along a horizontal strip."""
    from phasesight.virtual_sensors.automesh import propose_virtual_sensor_mesh

    rng = np.random.default_rng(42)
    h, w = 240, 640
    frame = np.full((h, w), 28, dtype=np.uint8)
    # Paint a horizontal band of high-contrast textured patches along y=100..150
    for cx in (90, 210, 330, 450, 560):
        patch = rng.integers(30, 240, size=(48, 48), dtype=np.uint8)
        frame[96:144, cx - 24 : cx + 24] = patch
    # Add two static anchor textures near bottom corners
    frame[185:225, 30:70] = rng.integers(20, 240, size=(40, 40), dtype=np.uint8)
    frame[185:225, 570:610] = rng.integers(20, 240, size=(40, 40), dtype=np.uint8)

    # Give targets slight vertical oscillation so they classify as moving targets
    frames = []
    for k in range(12):
        dy = int(round(np.sin(2.0 * np.pi * k / 12.0)))
        fr = np.full((h, w), 28, dtype=np.uint8)
        fr[96 + dy : 144 + dy, :] = frame[96:144, :]
        fr[185:225, :] = frame[185:225, :]
        frames.append(fr)

    proposal = propose_virtual_sensor_mesh(frames, max_targets=4, max_anchors=2, asset_id="strip_test")
    assert len(proposal.targets) >= 2
    xs = [float(c.spec.ref_center_px[0]) for c in proposal.targets]
    assert xs == sorted(xs), f"Expected left-to-right target order, got xs={xs}"
    assert [c.spec.sensor_id for c in proposal.targets] == [
        f"auto_T{i + 1}" for i in range(len(proposal.targets))
    ]
    if len(proposal.anchors) >= 2:
        axs = [float(c.spec.ref_center_px[0]) for c in proposal.anchors]
        assert axs == sorted(axs), f"Expected left-to-right anchor order, got axs={axs}"


def test_hosted_presets_all_real_benchmarks_exist(tmp_path: Path) -> None:
    """Every curated preset must resolve cleanly on Render even when local data/rotor_dataset/ is absent."""
    from backend.presets import list_presets

    repo_root = Path(__file__).resolve().parents[1]
    fake_root = tmp_path / "render_app"
    (fake_root / "data").mkdir(parents=True)
    (fake_root / "data" / "hosted_samples").symlink_to(repo_root / "data" / "hosted_samples")
    (fake_root / "data" / "portable").symlink_to(repo_root / "data" / "portable")

    hosted_presets = list_presets(base_dir=fake_root)
    missing = [p.preset_id for p in hosted_presets if not p.exists]
    assert not missing, f"Hosted presets missing fallback clips: {missing}"

    # Verify both newly bundled 2000 RPM and 3000 RPM clips decode cleanly and track their fundamentals
    for pid, expected_hz in (("rotor_2000rpm_unb1", 33.33), ("rotor_3000rpm_unb1", 50.0)):
        meta = next(p for p in hosted_presets if p.preset_id == pid)
        clip_path = fake_root / meta.rel_path
        assert clip_path.is_file()
        sensors = [VirtualSensorSpec.from_dict(s) for s in (meta.default_sensors or [])]
        res = analyse_video_mesh(
            clip_path,
            sensors,
            fps_override=float(meta.recommended_fps_override),
            shutter_mode="GLOBAL",
            exposure_us=500.0,
            nominal_rpm=float(meta.recommended_nominal_rpm or 2000.0),
            nperseg=256,
        )
        assert res["ods_results"], f"Expected ODS results for {pid}"
        ods_f = float(res["ods_results"][0]["frequency_hz"])
        assert abs(ods_f - expected_hz) <= 3.0, f"{pid} expected ~{expected_hz} Hz, got {ods_f:.2f} Hz"


def test_hosted_kang_automesh_plus_manual_targets_stays_valid_no_false_anchor_vibration() -> None:
    """Hosted 1,000 RPM AutoMesh anchors upgrade to 45x45 and adding manual targets never false-flags CONTAMINATED_ANCHOR."""
    import cv2
    from phasesight.virtual_sensors.automesh import propose_virtual_sensor_mesh

    clip = Path("data/hosted_samples/kang_1000rpm_demo.mp4")
    if not clip.is_file():
        pytest.skip("Hosted 1,000 RPM demo clip not present")

    cap = cv2.VideoCapture(str(clip))
    frames_gray: list[np.ndarray] = []
    while len(frames_gray) < 24:
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        frames_gray.append(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY))
    cap.release()

    prop = propose_virtual_sensor_mesh(
        frames_gray,
        max_targets=6,
        max_anchors=2,
        target_y_range_norm=(0.568, 0.652),
        target_x_ranges_norm=((0.23, 0.49), (0.53, 0.65), (0.78, 0.88)),
        force_radial_axis=(0.0, 1.0),
        anchor_y_exclude_range_norm=(0.05, 0.84),
    )
    assert len(prop.anchors) == 2
    assert all(a.chosen_subset_size >= 31 for a in prop.anchors), [
        (a.spec.sensor_id, a.chosen_subset_size) for a in prop.anchors
    ]

    sensors = [t.spec for t in prop.targets] + [
        VirtualSensorSpec.from_dict({**a.spec.to_dict(), "plane_relation": "COPLANAR_VERIFIED"})
        for a in prop.anchors
    ]
    # Add manual targets on coupling collar & flywheel (the exact interaction that triggered false CONTAMINATED_ANCHOR)
    for sid, (bx, by, bw, bh) in (
        ("T7", (695, 342, 45, 45)),
        ("T8", (168, 330, 45, 45)),
    ):
        sensors.append(
            VirtualSensorSpec(
                sensor_id=sid,
                label=sid,
                role="TARGET",
                asset_id="steel_rotor_rig",
                bbox_xywh=(bx, by, bw, bh),
                ref_center_px=(bx + bw / 2.0, by + bh / 2.0),
                tracker_algo="AUTO",
                dof_mode="2D_FULL",
                plane_relation="UNKNOWN_DEPTH",
            )
        )

    res = analyse_video_mesh(
        clip,
        sensors,
        fps_override=500.0,
        nominal_rpm=1000.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    mv = res["measurement_validity"]
    assert mv["validity_state"] == "VALID", mv
    assert "CONTAMINATED_ANCHOR" not in mv["reasons"], mv
    assert res["ego_motion"]["contaminated_anchor_ids"] == []
