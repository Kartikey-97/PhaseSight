"""Comprehensive integration tests for PhaseSight FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time
from typing import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.deps import get_manager, get_storage
from backend.main import app
from backend.manager import MonitoringManager
from phasesight.storage import StorageManager
from phasesight.synthetic import DEFAULT_ANCHOR_ROI, DEFAULT_TARGET_ROI, SyntheticConfig, make_scene


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI test client with in-memory SQLite and temporary disk storage."""
    temp_storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    temp_manager = MonitoringManager(uploads_dir=tmp_path / "uploads")

    app.dependency_overrides[get_storage] = lambda: temp_storage
    app.dependency_overrides[get_manager] = lambda: temp_manager

    with TestClient(app) as test_client:
        yield test_client

    temp_manager.shutdown()
    temp_storage.close()
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. Health Endpoint
# ---------------------------------------------------------------------------


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "numpy" in data["versions"]
    assert "scipy" in data["versions"]
    assert "cv2" in data["versions"]
    assert "fastapi" in data["versions"]
    assert data["storage_ready"] is True
    assert data["active_session_id"] is None


# ---------------------------------------------------------------------------
# 2. Asset CRUD Endpoints
# ---------------------------------------------------------------------------


def test_asset_crud(client: TestClient):
    # 1. Create asset
    create_payload = {
        "name": "Compressor C101",
        "description": "Primary feed compressor",
        "nominal_speed_rpm": 1800.0,
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "expected_fps": 60.0,
        "asset_id": "ast_comp_101",
    }
    resp = client.post("/api/v1/assets", json=create_payload)
    assert resp.status_code == 201
    created = resp.json()
    assert created["asset_id"] == "ast_comp_101"
    assert created["name"] == "Compressor C101"

    # 2. List assets
    resp_list = client.get("/api/v1/assets")
    assert resp_list.status_code == 200
    assets = resp_list.json()
    assert len(assets) == 1
    assert assets[0]["asset_id"] == "ast_comp_101"

    # 3. Get single asset
    resp_get = client.get("/api/v1/assets/ast_comp_101")
    assert resp_get.status_code == 200
    assert resp_get.json()["asset_id"] == "ast_comp_101"

    # 4. Delete asset
    resp_del = client.delete("/api/v1/assets/ast_comp_101")
    assert resp_del.status_code == 200
    assert resp_del.json()["status"] == "deleted"

    # 5. Verify 404
    resp_get_deleted = client.get("/api/v1/assets/ast_comp_101")
    assert resp_get_deleted.status_code == 404


# ---------------------------------------------------------------------------
# 3. Video Presets, Preview, and ROI Validation
# ---------------------------------------------------------------------------


def test_video_presets_preview_and_check_rois(client: TestClient):
    # 1. List presets
    resp_presets = client.get("/api/v1/videos/presets")
    assert resp_presets.status_code == 200
    presets = resp_presets.json()
    assert len(presets) >= 4
    preset_ids = [p["preset_id"] for p in presets]
    assert "portable_baseline" in preset_ids

    # 2. Preview portable_baseline
    resp_prev = client.post(
        "/api/v1/videos/preview", data={"preset_id": "portable_baseline"}
    )
    assert resp_prev.status_code == 200
    prev_data = resp_prev.json()
    assert prev_data["width"] > 0
    assert prev_data["height"] > 0
    assert len(prev_data["preview_png_base64"]) > 100
    assert prev_data["default_target_roi"] == {
        "x": 360,
        "y": 110,
        "width": 160,
        "height": 160,
    }

    # 3. Check ROIs (valid)
    check_payload = {
        "preset_id": "portable_baseline",
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
    }
    resp_check = client.post("/api/v1/videos/check-rois", json=check_payload)
    assert resp_check.status_code == 200
    check_data = resp_check.json()
    assert check_data["valid"] is True
    assert check_data["target_texture_std"] > 2.0
    assert check_data["anchor_texture_std"] > 2.0
    assert check_data["errors"] == []

    # 4. Check ROIs (invalid overlap)
    invalid_check = {
        "preset_id": "portable_baseline",
        "target_roi": {"x": 100, "y": 100, "width": 100, "height": 100},
        "anchor_roi": {"x": 100, "y": 100, "width": 100, "height": 100},
    }
    resp_inv = client.post("/api/v1/videos/check-rois", json=invalid_check)
    assert resp_inv.status_code == 200
    assert resp_inv.json()["valid"] is False
    assert len(resp_inv.json()["errors"]) > 0


# ---------------------------------------------------------------------------
# 4. Batch Analysis Endpoint (`portable_baseline`)
# ---------------------------------------------------------------------------


def test_runs_analyze_portable_baseline(client: TestClient):
    payload = {
        "preset_id": "portable_baseline",
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "asset_id": "ast_portable_rig",
        "nperseg": 256,
    }
    resp = client.post("/api/v1/runs/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["run_id"] is not None
    assert data["asset_id"] == "ast_portable_rig"
    summary = data["summary"]
    assert abs(summary["x_axis"]["dominant_frequency_hz"] - 8.5) < 0.2
    assert summary["x_axis"]["signal_quality"] == "VALID"
    assert "arrays" in data
    assert len(data["arrays"]["timestamps_s"]) > 0

    # Verify run persisted to GET /api/v1/runs
    resp_list = client.get("/api/v1/runs?asset_id=ast_portable_rig")
    assert resp_list.status_code == 200
    runs = resp_list.json()
    assert len(runs) == 1
    assert runs[0]["run_id"] == data["run_id"]

    # Verify run details with arrays
    resp_detail = client.get(f"/api/v1/runs/{data['run_id']}")
    assert resp_detail.status_code == 200
    detail = resp_detail.json()
    assert detail["run_id"] == data["run_id"]
    assert "arrays" in detail
    assert len(detail["arrays"]["timestamps_s"]) == len(
        detail["arrays"]["relative_dx_px"]
    )


# ---------------------------------------------------------------------------
# 5. Batch Analysis Endpoint on Mendeley Rotor Dataset
# ---------------------------------------------------------------------------


def test_runs_analyze_rotor_dataset(client: TestClient):
    rotor_file = Path("data/rotor_dataset/Raw videos/1000rpm-Unb1.avi")
    if not rotor_file.is_file():
        pytest.skip("Mendeley 1000rpm-Unb1.avi not present")

    payload = {
        "preset_id": "rotor_1000rpm_unb1",
        "target_roi": {"x": 850, "y": 460, "width": 64, "height": 64},
        "anchor_roi": {"x": 600, "y": 560, "width": 64, "height": 64},
        "fps_override": 500.0,
        "nperseg": 256,
        "asset_id": "ast_rotor_1000",
    }
    resp = client.post("/api/v1/runs/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    summary = data["summary"]

    # 1000 RPM fundamental is 16.67 Hz (recovering ~16.5 Hz on X)
    x_freq = summary["x_axis"]["dominant_frequency_hz"]
    assert abs(x_freq - 16.5) < 1.0

    # Y axis has strong 2X harmonic around 33.2 Hz
    y_freq = summary["y_axis"]["dominant_frequency_hz"]
    assert abs(y_freq - 33.2) < 1.5


# ---------------------------------------------------------------------------
# 6. Continuous Video Replay Session Lifecycle & WebSockets
# ---------------------------------------------------------------------------


def test_video_replay_session_lifecycle(client: TestClient):
    start_payload = {
        "session_id": "live_replay_sess",
        "source_type": "video_replay",
        "preset_id": "portable_baseline",
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "playback_rate": 20.0,
        "loop": True,
    }
    resp_start = client.post("/api/v1/sessions", json=start_payload)
    assert resp_start.status_code == 201
    assert resp_start.json()["session_id"] == "live_replay_sess"

    # Conflict check: concurrent second session must return 409
    resp_conflict = client.post("/api/v1/sessions", json=start_payload)
    assert resp_conflict.status_code == 409

    # Connect WebSocket telemetry
    with client.websocket_connect(
        "/ws/v1/sessions/live_replay_sess/telemetry"
    ) as ws:
        # Read messages until we see ACTIVE or timeout
        start_t = time.perf_counter()
        reached_active = False
        while (time.perf_counter() - start_t) < 10.0:
            msg = ws.receive_json()
            if msg.get("state") == "ACTIVE":
                reached_active = True
                assert (
                    abs(msg["x_axis"]["dominant_frequency_hz"] - 8.5) < 0.5
                )
                break

        assert reached_active is True

    # Frame JPEG preview endpoint
    resp_frame = client.get("/api/v1/sessions/live_replay_sess/frame.jpg")
    assert resp_frame.status_code == 200
    assert resp_frame.headers["content-type"] == "image/jpeg"
    assert resp_frame.content.startswith(b"\xff\xd8")

    # Stop session
    resp_stop = client.post("/api/v1/sessions/live_replay_sess/stop")
    assert resp_stop.status_code == 200
    stop_data = resp_stop.json()
    assert stop_data["session_id"] == "live_replay_sess"
    assert stop_data["run_id"] is not None
    assert stop_data["state"] == "PERSISTED"


# ---------------------------------------------------------------------------
# 7. Browser Webcam Binary Ingest WebSocket & NaN-Safe Serialization
# ---------------------------------------------------------------------------


def test_browser_webcam_binary_ingest_lifecycle(client: TestClient):
    target_roi = DEFAULT_TARGET_ROI  # 70x70
    anchor_roi = DEFAULT_ANCHOR_ROI  # 70x70

    start_payload = {
        "session_id": "webcam_sess_1",
        "source_type": "browser_webcam",
        "target_roi": {
            "x": target_roi.x,
            "y": target_roi.y,
            "width": target_roi.width,
            "height": target_roi.height,
        },
        "anchor_roi": {
            "x": anchor_roi.x,
            "y": anchor_roi.y,
            "width": anchor_roi.width,
            "height": anchor_roi.height,
        },
        "expected_fps": 60.0,
        "buffer_capacity": 512,
    }
    resp_start = client.post("/api/v1/sessions", json=start_payload)
    assert resp_start.status_code == 201

    # Generate synthetic frames (60 FPS, 8.5 Hz)
    synth_cfg = SyntheticConfig(
        duration_s=5.0,
        vibration_frequency_hz=8.5,
        vibration_amplitude_px=0.4,
        noise_sigma=0.5,
        seed=200,
    )
    frames, _ = make_scene(synth_cfg)

    # Stream 260 binary packets into ingest WebSocket
    header_fmt = "<dIHHHHI"
    with client.websocket_connect("/ws/v1/sessions/webcam_sess_1/ingest") as ws:
        for i in range(260):
            t_s = i / 60.0
            frame = frames[i]

            # Ingest 1 flat frame at index 50 to test NaN/inf handling
            if i == 50:
                t_patch = np.zeros(
                    (target_roi.height, target_roi.width), dtype=np.uint8
                )
                a_patch = np.zeros(
                    (anchor_roi.height, anchor_roi.width), dtype=np.uint8
                )
            else:
                t_patch = (
                    target_roi.crop(frame).astype(np.uint8)
                    if frame.ndim == 2
                    else target_roi.crop(frame)[:, :, 0].astype(np.uint8)
                )
                a_patch = (
                    anchor_roi.crop(frame).astype(np.uint8)
                    if frame.ndim == 2
                    else anchor_roi.crop(frame)[:, :, 0].astype(np.uint8)
                )

            header = struct.pack(
                header_fmt,
                float(t_s),
                i,
                target_roi.width,
                target_roi.height,
                anchor_roi.width,
                anchor_roi.height,
                0,
            )
            packet = header + t_patch.tobytes() + a_patch.tobytes()
            ws.send_bytes(packet)

    # Now verify telemetry WebSocket connects and reports ACTIVE without serialization crash
    with client.websocket_connect(
        "/ws/v1/sessions/webcam_sess_1/telemetry"
    ) as ws_telem:
        msg = ws_telem.receive_json()
        assert msg["type"] == "snapshot"
        assert msg["state"] == "ACTIVE"
        assert abs(msg["x_axis"]["dominant_frequency_hz"] - 8.5) < 0.5
        # Verify valid_ratio accounts for the 1 flat frame
        assert msg["valid_ratio"] < 1.0

    # Stop session cleanly
    resp_stop = client.post("/api/v1/sessions/webcam_sess_1/stop")
    assert resp_stop.status_code == 200
    assert resp_stop.json()["state"] == "PERSISTED"


# ---------------------------------------------------------------------------
# 8. Baseline Quorum and Strict Validity Enforcement
# ---------------------------------------------------------------------------


def test_baseline_build_valid_axes_enforcement(
    client: TestClient, tmp_path: Path
):
    storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    app.dependency_overrides[get_storage] = lambda: storage

    asset = storage.create_asset(
        name="Turbine T1",
        target_roi={"x": 100, "y": 100, "width": 64, "height": 64},
        anchor_roi={"x": 200, "y": 100, "width": 64, "height": 64},
        expected_fps=60.0,
        asset_id="ast_turbine_1",
    )

    # Create 3 runs: X axis is VALID, Y axis is LOW_SIGNAL
    run_ids = []
    for idx in range(3):
        summary = {
            "video": f"run_{idx + 1}.mp4",
            "fps_used": 60.0,
            "target_roi_xywh": {"x": 100, "y": 100, "width": 64, "height": 64},
            "anchor_roi_xywh": {"x": 200, "y": 100, "width": 64, "height": 64},
            "x_axis": {
                "dominant_frequency_hz": 12.0,
                "rms_displacement_px": 0.25,
                "peak_to_median_db": 22.0,
                "second_harmonic_ratio": None,
                "signal_quality": "VALID",
            },
            "y_axis": {
                "dominant_frequency_hz": 5.0,
                "rms_displacement_px": 0.05,
                "peak_to_median_db": 6.0,  # < 10 dB -> LOW_SIGNAL
                "second_harmonic_ratio": None,
                "signal_quality": "LOW_SIGNAL",
            },
        }
        rec = storage.create_inspection_run(
            asset_id="ast_turbine_1",
            video_path=f"run_{idx + 1}.mp4",
            measured_fps=60.0,
            duration_s=10.0,
            frames_analysed=600,
            summary=summary,
            status="Unassessed",
        )
        run_ids.append(rec.run_id)

    # 1. Strict require_valid_axes=["x", "y"] must fail with HTTP 422
    fail_payload = {
        "asset_id": "ast_turbine_1",
        "run_ids": run_ids,
        "require_valid_axes": ["x", "y"],
        "notes": "Strict two-axis baseline",
    }
    resp_fail = client.post("/api/v1/baselines/build", json=fail_payload)
    assert resp_fail.status_code == 422
    assert "Y-axis signal quality is 'LOW_SIGNAL'" in resp_fail.json()["detail"]

    # 2. Relaxed require_valid_axes=["x"] must succeed with HTTP 201
    success_payload = {
        "asset_id": "ast_turbine_1",
        "run_ids": run_ids,
        "require_valid_axes": ["x"],
        "notes": "X-axis only baseline",
    }
    resp_ok = client.post("/api/v1/baselines/build", json=success_payload)
    assert resp_ok.status_code == 201
    baseline_data = resp_ok.json()
    assert baseline_data["asset_id"] == "ast_turbine_1"
    assert baseline_data["run_count"] == 3
    assert (
        baseline_data["baseline_record"]["x_axis"]["dominant_frequency_hz"][
            "median"
        ]
        == 12.0
    )


# ---------------------------------------------------------------------------
# 11. Custom Video Upload & Analysis Flow (upload_id only)
# ---------------------------------------------------------------------------


def test_custom_video_upload_flow(client: TestClient):
    """Test full multipart video upload to preview, ROI check, and offline batch analysis using upload_id only."""
    video_path = Path("data/portable/baseline.mp4")
    assert video_path.is_file(), f"Test video not found: {video_path}"
    video_bytes = video_path.read_bytes()

    # 1. Upload multipart .mp4 file to /api/v1/videos/preview
    files = {"file": ("test_upload.mp4", video_bytes, "video/mp4")}
    resp_prev = client.post("/api/v1/videos/preview", files=files)
    assert resp_prev.status_code == 200
    prev_data = resp_prev.json()
    upload_id = prev_data["upload_id"]
    assert upload_id is not None
    assert upload_id.startswith("upl_")
    assert prev_data["preset_id"] is None
    assert prev_data["frame_width"] > 0
    assert prev_data["frame_height"] > 0
    assert prev_data["preview_png_base64"]

    # 2. Check ROIs using upload_id (no preset_id)
    target_roi = {"x": 360, "y": 110, "width": 160, "height": 160}
    anchor_roi = {"x": 60, "y": 100, "width": 160, "height": 160}
    check_payload = {
        "upload_id": upload_id,
        "preset_id": None,
        "target_roi": target_roi,
        "anchor_roi": anchor_roi,
    }
    resp_check = client.post("/api/v1/videos/check-rois", json=check_payload)
    assert resp_check.status_code == 200
    check_data = resp_check.json()
    assert check_data["valid"] is True
    assert check_data["target_texture_std"] >= 2.0
    assert check_data["anchor_texture_std"] >= 2.0

    # 3. Execute offline batch analysis with upload_id (no preset_id)
    analyze_payload = {
        "upload_id": upload_id,
        "preset_id": None,
        "target_roi": target_roi,
        "anchor_roi": anchor_roi,
        "asset_id": "ast_comp_101",
        "fps_override": 60.0,
        "nperseg": 256,
    }
    resp_analyze = client.post("/api/v1/runs/analyze", json=analyze_payload)
    assert resp_analyze.status_code == 200
    res_data = resp_analyze.json()
    assert res_data["run_id"].startswith("run_")
    summary = res_data["summary"]
    assert summary["frames_analysed"] == 600
    # Portable baseline has ~8.5 Hz dominant frequency on X axis
    x_dom = summary["x_axis"]["dominant_frequency_hz"]
    assert 8.0 <= x_dom <= 9.0
    assert summary["x_axis"]["signal_quality"] == "VALID"


def test_browser_webcam_ignores_fps_override(client: TestClient):
    """Ensure browser_webcam enforces timebase_source='browser_media_time' and ignores stale fps_override."""
    payload = {
        "source_type": "browser_webcam",
        "target_roi": {"x": 100, "y": 100, "width": 64, "height": 64},
        "anchor_roi": {"x": 20, "y": 20, "width": 64, "height": 64},
        "fps_override": 500.0,
        "expected_fps": 30.0,
    }
    resp = client.post("/api/v1/sessions", json=payload)
    assert resp.status_code == 201
    sess_id = resp.json()["session_id"]

    manager = app.dependency_overrides[get_manager]()
    session = manager.get_session(sess_id)
    assert session is not None
    assert session.config.timebase_source == "browser_media_time"
    assert session.config.expected_fps == 30.0

    telem_resp = client.get(f"/api/v1/sessions/{sess_id}")
    assert telem_resp.status_code == 200
    telem = telem_resp.json()
    assert telem["timebase_source"] == "browser_media_time"
    assert telem["measured_fps"] == 30.0

    stop_resp = client.post(f"/api/v1/sessions/{sess_id}/stop")
    assert stop_resp.status_code == 200


# ---------------------------------------------------------------------------
# 12. Two-Point Physical Scale Calibration & Live RTSP / IP Stream Endpoints
# ---------------------------------------------------------------------------


def test_scale_calibration_asset_persistence_and_inheritance(client: TestClient):
    """Verify 2-point scale calibration persists via POST/PATCH and inherits into runs and sessions."""
    create_payload = {
        "name": "Calibrated Fan F2",
        "nominal_speed_rpm": 1200.0,
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "expected_fps": 60.0,
        "scale_calibration": {
            "pixel_distance": 200.0,
            "physical_mm": 50.0,
            "reference_label": "50mm Flange Bolt",
            "point_a": [100.0, 120.0],
            "point_b": [300.0, 120.0],
        },
        "asset_id": "ast_calibrated_1",
    }
    resp_create = client.post("/api/v1/assets", json=create_payload)
    assert resp_create.status_code == 201
    asset = resp_create.json()
    assert asset["scale_calibration"]["mm_per_px"] == pytest.approx(0.25)
    assert asset["scale_calibration"]["reference_label"] == "50mm Flange Bolt"

    # GET verifies SQLite persistence
    resp_get = client.get("/api/v1/assets/ast_calibrated_1")
    assert resp_get.status_code == 200
    assert resp_get.json()["scale_calibration"]["mm_per_px"] == pytest.approx(0.25)

    # Batch analyze inheriting asset's calibration automatically
    analyze_payload = {
        "preset_id": "portable_baseline",
        "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "asset_id": "ast_calibrated_1",
        "fps_override": 60.0,
        "nperseg": 256,
    }
    resp_run = client.post("/api/v1/runs/analyze", json=analyze_payload)
    assert resp_run.status_code == 200
    run_data = resp_run.json()
    assert run_data["scale_calibration"]["mm_per_px"] == pytest.approx(0.25)
    x_m = run_data["x_metrics"]
    assert x_m["signal_quality"] == "VALID"
    assert x_m["rms_displacement_mm"] == pytest.approx(x_m["rms_displacement_px"] * 0.25)
    assert x_m["rms_displacement_um"] == pytest.approx(x_m["rms_displacement_mm"] * 1000.0)
    assert x_m["estimated_velocity_mm_s"] is not None
    assert x_m["estimated_velocity_mm_s"] > 0.0

    # Session start inherits asset calibration automatically
    sess_resp = client.post(
        "/api/v1/sessions",
        json={
            "source_type": "browser_webcam",
            "target_roi": {"x": 360, "y": 110, "width": 96, "height": 96},
            "anchor_roi": {"x": 60, "y": 100, "width": 96, "height": 96},
            "asset_id": "ast_calibrated_1",
        },
    )
    assert sess_resp.status_code == 201
    sess_id = sess_resp.json()["session_id"]
    telem = client.get(f"/api/v1/sessions/{sess_id}").json()
    assert telem["scale_calibration"]["mm_per_px"] == pytest.approx(0.25)
    assert client.post(f"/api/v1/sessions/{sess_id}/stop").status_code == 200

    # PATCH update then clear calibration
    resp_patch = client.patch(
        "/api/v1/assets/ast_calibrated_1",
        json={
            "scale_calibration": {
                "pixel_distance": 100.0,
                "physical_mm": 50.0,
                "reference_label": "Updated 50mm Span",
            }
        },
    )
    assert resp_patch.status_code == 200
    assert resp_patch.json()["scale_calibration"]["mm_per_px"] == pytest.approx(0.5)

    resp_clear = client.patch(
        "/api/v1/assets/ast_calibrated_1",
        json={"scale_calibration": None},
    )
    assert resp_clear.status_code == 200
    assert resp_clear.json()["scale_calibration"] is None


def test_rtsp_stream_snapshot_and_session_lifecycle(client: TestClient):
    """Validate RTSP/IP snapshot, invalid URL 400 rejection, ACTIVE ~8.5 Hz streaming, and stop persistence."""
    # Invalid stream URL validation -> 400
    bad_snap = client.post(
        "/api/v1/videos/stream-snapshot",
        json={"stream_url": "ftp://invalid.host/stream"},
    )
    assert bad_snap.status_code == 400

    bad_sess = client.post(
        "/api/v1/sessions",
        json={
            "source_type": "rtsp_stream",
            "stream_url": "ftp://invalid.host/stream",
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        },
    )
    assert bad_sess.status_code == 400

    missing_url_sess = client.post(
        "/api/v1/sessions",
        json={
            "source_type": "rtsp_stream",
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        },
    )
    assert missing_url_sess.status_code == 400

    # Valid snapshot grab using local video fixture
    snap_resp = client.post(
        "/api/v1/videos/stream-snapshot",
        json={"stream_url": "data/portable/baseline.mp4", "timeout_s": 5.0},
    )
    assert snap_resp.status_code == 200
    snap = snap_resp.json()
    assert snap["frame_width"] == 640
    assert snap["frame_height"] == 360
    assert snap["preview_image_base64"].startswith("data:image/jpeg;base64,")

    # Live RTSP session reaching ACTIVE ~8.5 Hz with arrival clock
    start_resp = client.post(
        "/api/v1/sessions",
        json={
            "session_id": "rtsp_live_test",
            "source_type": "rtsp_stream",
            "stream_url": "data/portable/baseline.mp4",
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            "expected_fps": 60.0,
            "nperseg_override": 64,
        },
    )
    assert start_resp.status_code == 201
    assert start_resp.json()["source_type"] == "rtsp_stream"

    deadline = time.perf_counter() + 10.0
    reached_active = False
    latest_telem = None
    while time.perf_counter() < deadline:
        r = client.get("/api/v1/sessions/rtsp_live_test")
        assert r.status_code == 200
        latest_telem = r.json()
        if latest_telem.get("state") == "ACTIVE":
            reached_active = True
            break
        time.sleep(0.15)

    assert reached_active is True, f"Last telemetry before timeout: {latest_telem}"
    assert latest_telem["timebase_source"] == "rtsp_arrival_clock"
    x_ax = latest_telem["x_axis"]
    assert x_ax["signal_quality"] == "VALID"
    assert abs(x_ax["dominant_frequency_hz"] - 8.5) < 0.75

    frame_resp = client.get("/api/v1/sessions/rtsp_live_test/frame.jpg")
    assert frame_resp.status_code == 200
    assert frame_resp.content.startswith(b"\xff\xd8")

    stop_resp = client.post("/api/v1/sessions/rtsp_live_test/stop")
    assert stop_resp.status_code == 200
    stop_data = stop_resp.json()
    assert stop_data["state"] == "PERSISTED"
    assert stop_data["run_id"] is not None
    assert stop_data["report"]["timebase_source"] == "rtsp_arrival_clock"


def test_v2_calibration_mesh_ods_baseline_and_bundle_e2e(client: TestClient, tmp_path: Path):
    """End-to-end V2 FastAPI workflow: planar cal (incl. 422), texture preview, mesh run, ODS query, spatial baseline, and ZIP bundle."""
    import io
    import zipfile
    from phasesight.synthetic import generate_multipoint_ods_video

    # 1. Register V1 asset to anchor V2 spatial baselines & mesh runs
    asset_resp = client.post(
        "/api/v1/assets",
        json={
            "name": "V2 Multi-Sensor Pump",
            "nominal_speed_rpm": 510.0,
            "target_roi": {"x": 80, "y": 120, "width": 41, "height": 41},
            "anchor_roi": {"x": 280, "y": 240, "width": 41, "height": 41},
            "expected_fps": 60.0,
            "asset_id": "ast_v2_pump",
        },
    )
    assert asset_resp.status_code == 201

    # 2. Planar calibration: collinear points must return 422; non-collinear succeeds & persists
    bad_cal = client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_bad_collinear",
            "asset_id": "ast_v2_pump",
            "image_points_px": [[100.0, 100.0], [200.0, 100.0], [300.0, 100.0], [400.0, 100.0]],
            "world_points_mm": [[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]],
        },
    )
    assert bad_cal.status_code == 422

    good_cal = client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_v2_planar",
            "asset_id": "ast_v2_pump",
            "image_points_px": [[40.0, 40.0], [600.0, 40.0], [600.0, 320.0], [40.0, 320.0]],
            "world_points_mm": [[10.0, 10.0], [150.0, 10.0], [150.0, 80.0], [10.0, 80.0]],
        },
    )
    assert good_cal.status_code == 200
    cal_payload = good_cal.json()
    assert cal_payload["calibration"]["level"] == "PLANAR_CALIBRATED"
    assert cal_payload["sample_scale_mm_per_px"] == pytest.approx(0.25, rel=1e-2)
    assert client.get("/api/calibrations/cal_v2_planar").status_code == 200
    assert len(client.get("/api/calibrations").json()) == 1

    # 3. Synthesize a 4-target + 1-anchor MP4 video long enough for n_segments_eff >= 4 Welch averages
    mp4_path = tmp_path / "api_v2_mesh.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.4, -0.4, -1.0),
        fps=60.0,
        duration_s=2.5,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        include_static_anchor=True,
        output_path=mp4_path,
    )

    # 4. Structure-tensor texture preview before running tracking
    preview_resp = client.post(
        "/api/mesh/preview-texture",
        json={
            "video_path": str(mp4_path),
            "sensors": [
                {"sensor_id": sp.sensor_id, "bbox_xywh": list(sp.bbox_xywh)}
                for sp in scene.sensors
            ],
        },
    )
    assert preview_resp.status_code == 200
    prev_data = preview_resp.json()
    assert len(prev_data["sensors"]) == len(scene.sensors)
    assert prev_data["sensors"][0]["classification"] == "ICGN_2D"

    # 5. Execute V2 streaming mesh analysis + Layer 1/2 diagnostics
    run_resp = client.post(
        "/api/runs/mesh",
        json={
            "asset_id": "ast_v2_pump",
            "video_path": str(mp4_path),
            "sensors": [sp.to_dict() for sp in scene.sensors],
            "calibration_id": "cal_v2_planar",
            "nominal_rpm": 510.0,
            "fps_override": 60.0,
            "nperseg": 32,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
            "ods_frequencies_hz": [8.5],
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    run_id = run_data["run_id"]
    assert run_data["validity"]["validity_state"] == "VALID"
    assert len(run_data["ods_results"]) == 1
    assert run_data["diagnostics_v2"]["layer1_physics"]["status"] in (
        "EVIDENCE_AVAILABLE",
        "HEALTHY_CONSISTENT",
    )
    assert client.get(f"/api/runs/mesh/{run_id}").status_code == 200
    assert len(client.get("/api/runs/mesh").json()) == 1

    # 6. Register healthy SpatialBaseline from run_id and re-query cursor ODS
    sb_resp = client.post(
        "/api/baselines/spatial",
        json={
            "baseline_id": "sb_v2_api",
            "asset_id": "ast_v2_pump",
            "run_id": run_id,
        },
    )
    assert sb_resp.status_code == 200
    assert len(client.get("/api/baselines/spatial").json()) == 1

    ods_resp = client.get(f"/api/runs/mesh/{run_id}/ods?freq_hz=8.5")
    assert ods_resp.status_code == 200
    ods_q = ods_resp.json()
    assert ods_q["validity_state"] == "VALID"
    assert len(ods_q["coherence_matrix"]) == 4

    # 7. Export standalone reproducible audit bundle ZIP
    zip_resp = client.get(f"/api/runs/mesh/{run_id}/export-bundle")
    assert zip_resp.status_code == 200
    assert "application/zip" in zip_resp.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
        assert {"manifest.json", "displacements.csv"}.issubset(set(zf.namelist()))
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["run_id"] == run_id


def test_live_v2_mesh_replay_ws_snapshot_and_stop(client: TestClient, tmp_path: Path):
    """End-to-end live V2 replay session: /mesh/start -> WS telemetry -> /ods-freq -> /snapshot -> /stop."""
    from phasesight.synthetic import generate_multipoint_ods_video

    good_cal = client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_live_v2_api",
            "image_points_px": [[40.0, 40.0], [600.0, 40.0], [600.0, 440.0], [40.0, 440.0]],
            "world_points_mm": [[10.0, 10.0], [150.0, 10.0], [150.0, 110.0], [10.0, 110.0]],
        },
    )
    assert good_cal.status_code == 200

    mp4_path = tmp_path / "api_live_mesh.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.5, -0.5, -1.0),
        fps=30.0,
        duration_s=3.5,
        frequency_hz=5.0,
        base_amplitude_px=0.55,
        include_static_anchor=True,
        output_path=mp4_path,
    )

    start_resp = client.post(
        "/api/v1/sessions/mesh/start",
        json={
            "source_type": "replay",
            "video_path": str(mp4_path),
            "sensors": [sp.to_dict() for sp in scene.sensors[:5]],
            "calibration_id": "cal_live_v2_api",
            "fps_override": 30.0,
            "playback_rate": 4.0,
            "loop": True,
            "buffer_capacity": 256,
            "analysis_interval_s": 0.05,
            "min_frame_stride": 4,
            "nperseg_override": 32,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert start_resp.status_code == 201
    start_data = start_resp.json()
    session_id = start_data["session_id"]
    assert start_data["mode"] == "v2_mesh"
    assert start_data["sensor_count"] == 5

    # Active endpoint reflects V2 mesh mode & blocks concurrent V1 session with 409
    act = client.get("/api/v1/sessions/active").json()
    assert act["active"] is True
    assert act["mode"] == "v2_mesh"
    assert act["session_id"] == session_id

    v1_conflict = client.post(
        "/api/v1/sessions",
        json={
            "source_type": "mock_stream",
            "target_roi": {"x": 100, "y": 100, "width": 64, "height": 64},
            "anchor_roi": {"x": 20, "y": 20, "width": 64, "height": 64},
        },
    )
    assert v1_conflict.status_code == 409

    # Connect WS and verify initial snapshot schema (including nyquist_hz)
    with client.websocket_connect(f"/ws/v1/sessions/mesh/{session_id}") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert "nyquist_hz" in snap["validity"]["frequency_envelope"]

    # Wait until replay fills warmup window and transitions to ACTIVE
    deadline = time.perf_counter() + 6.0
    telem = None
    while time.perf_counter() < deadline:
        r = client.get(f"/api/v1/sessions/mesh/{session_id}")
        assert r.status_code == 200
        telem = r.json()
        if telem["state"] == "ACTIVE" and telem.get("ods_live") is not None:
            break
        time.sleep(0.05)

    assert telem is not None
    assert telem["state"] == "ACTIVE"
    assert telem["validity"]["validity_state"] == "VALID"
    assert client.get(f"/api/v1/sessions/mesh/{session_id}/frame.jpg").status_code == 200

    # Pin ODS frequency dynamically
    pin_resp = client.post(
        f"/api/v1/sessions/mesh/{session_id}/ods-freq",
        json={"freq_hz": 5.0},
    )
    assert pin_resp.status_code == 200
    assert pin_resp.json()["pinned_ods_freq_hz"] == pytest.approx(5.0)

    # Save Snapshot to V2 storage while session remains running
    snap_resp = client.post(f"/api/v1/sessions/mesh/{session_id}/snapshot")
    assert snap_resp.status_code == 200
    snap_run_id = snap_resp.json()["run_id"]
    assert snap_run_id is not None
    assert client.get(f"/api/runs/mesh/{snap_run_id}").status_code == 200

    # Stop cleanly & persist final run
    stop_resp = client.post(f"/api/v1/sessions/mesh/{session_id}/stop", json={"persist_run": True})
    assert stop_resp.status_code == 200
    assert stop_resp.json()["run_id"] is not None
    assert client.get("/api/v1/sessions/active").json()["active"] is False


def test_live_v2_mesh_webcam_binary_jpeg_ingest_and_rolling_shutter_gate(client: TestClient):
    """Browser webcam mode ingests binary <dI + JPEG frames over WS and enforces ROLLING shutter disclosure."""
    import cv2

    rng = np.random.default_rng(13)
    h, w = 240, 320
    base = np.clip(rng.normal(128.0, 48.0, (h, w)), 12, 244).astype(np.uint8)

    start_resp = client.post(
        "/api/v1/sessions/mesh/start",
        json={
            "source_type": "browser_webcam",
            "expected_fps": 30.0,
            "shutter_mode": "ROLLING",
            "nperseg_override": 32,
            "buffer_capacity": 128,
            "analysis_interval_s": 0.05,
            "min_frame_stride": 4,
            "sensors": [
                {
                    "sensor_id": "T1",
                    "label": "T1",
                    "role": "TARGET",
                    "asset_id": "cam",
                    "bbox_xywh": [40, 40, 48, 48],
                    "ref_center_px": [64.0, 64.0],
                    "tracker_algo": "ICGN_2D",
                    "dof_mode": "2D_FULL",
                    "plane_relation": "COPLANAR_VERIFIED",
                },
                {
                    "sensor_id": "T2",
                    "label": "T2",
                    "role": "TARGET",
                    "asset_id": "cam",
                    "bbox_xywh": [210, 140, 48, 48],
                    "ref_center_px": [234.0, 164.0],
                    "tracker_algo": "ICGN_2D",
                    "dof_mode": "2D_FULL",
                    "plane_relation": "COPLANAR_VERIFIED",
                },
                {
                    "sensor_id": "A1",
                    "label": "A1",
                    "role": "STATIC_ANCHOR",
                    "asset_id": "cam",
                    "bbox_xywh": [125, 140, 48, 48],
                    "ref_center_px": [149.0, 164.0],
                    "tracker_algo": "ICGN_2D",
                    "dof_mode": "2D_FULL",
                    "plane_relation": "COPLANAR_VERIFIED",
                },
            ],
        },
    )
    assert start_resp.status_code == 201
    session_id = start_resp.json()["session_id"]

    ok, enc = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    jpeg_bytes = enc.tobytes()

    with client.websocket_connect(f"/ws/v1/sessions/mesh/{session_id}") as ws:
        init_pkt = ws.receive_json()
        assert init_pkt["type"] == "snapshot"
        for i in range(68):
            hdr = struct.pack("<dI", i / 30.0, 0)
            ws.send_bytes(hdr + jpeg_bytes)
        ingest_deadline = time.perf_counter() + 5.0
        while time.perf_counter() < ingest_deadline:
            snap_state = client.get(f"/api/v1/sessions/mesh/{session_id}").json()
            if snap_state.get("buffer_filled", 0) >= 68:
                break
            time.sleep(0.05)

    telem = client.get(f"/api/v1/sessions/mesh/{session_id}").json()
    assert telem["buffer_filled"] == 68
    env = telem["validity"]["frequency_envelope"]
    assert env["phase_f_max_hz"] is None
    assert "ROLLING_SHUTTER_UNQUANTIFIED" in telem["validity"]["reasons"]
    assert "CROSS_PHASE" not in telem["validity"]["permitted_analyses"]

    stop_resp = client.post(
        f"/api/v1/sessions/mesh/{session_id}/stop",
        json={"persist_run": False},
    )
    assert stop_resp.status_code == 200
    assert stop_resp.json()["run_id"] is None


def test_v3_endpoints_automesh_vibefield_transient_and_disturbance_lab(
    client: TestClient, tmp_path: Path
):
    """Verify all 5 Sprint-2 V3 endpoints end-to-end against real FastAPI TestClient."""
    import math
    import cv2

    # Build a synthetic multi-sensor vibrating video (4 vibrating targets + 2 stationary anchors)
    w, h = 420, 320
    fps = 100.0
    n_frames = 96
    rng = np.random.default_rng(77)

    bg = np.full((h, w), 120.0, dtype=np.float32)
    anchors_def = [
        ("A1", 20, 20, 48, 48),
        ("A2", 352, 252, 48, 48),
    ]
    for _, ax, ay, aw, ah in anchors_def:
        bg[ay : ay + ah, ax : ax + aw] = np.clip(
            120.0 + rng.normal(0.0, 36.0, (ah, aw)), 15.0, 240.0
        )

    targets_def = [
        ("T1", 90, 60, 56, 56, 1.4),
        ("T2", 270, 60, 56, 56, 1.2),
        ("T3", 270, 200, 56, 56, 1.0),
        ("T4", 90, 200, 56, 56, 0.8),
    ]
    target_patches = {
        tid: np.clip(120.0 + rng.normal(0.0, 38.0, (th, tw)), 15.0, 240.0).astype(np.float32)
        for tid, _, _, tw, th, _ in targets_def
    }

    vid_path = tmp_path / "v3_e2e_mesh.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            t_s = k / fps
            fr = bg.copy()
            for tid, tx, ty, tw, th, amp in targets_def:
                dy = amp * math.sin(2.0 * math.pi * 12.0 * t_s)
                shifted = cv2.warpAffine(
                    target_patches[tid],
                    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy]], dtype=np.float32),
                    (tw, th),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                fr[ty : ty + th, tx : tx + tw] = shifted
            u8 = np.clip(np.rint(fr), 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    sensor_payload = [
        {
            "sensor_id": tid,
            "label": tid,
            "role": "TARGET",
            "asset_id": "v3_rig",
            "bbox_xywh": [tx, ty, tw, th],
            "ref_center_px": [tx + tw / 2.0, ty + th / 2.0],
            "tracker_algo": "AUTO",
            "dof_mode": "2D_FULL",
            "plane_relation": "COPLANAR_VERIFIED",
        }
        for tid, tx, ty, tw, th, _ in targets_def
    ] + [
        {
            "sensor_id": aid,
            "label": aid,
            "role": "STATIC_ANCHOR",
            "asset_id": "v3_rig",
            "bbox_xywh": [ax, ay, aw, ah],
            "ref_center_px": [ax + aw / 2.0, ay + ah / 2.0],
            "tracker_algo": "AUTO",
            "dof_mode": "2D_FULL",
            "plane_relation": "COPLANAR_VERIFIED",
        }
        for aid, ax, ay, aw, ah in anchors_def
    ]

    # 1. POST /api/automesh/propose
    r_auto = client.post(
        "/api/automesh/propose",
        json={
            "video_path": str(vid_path),
            "preview_frames": 24,
            "max_targets": 6,
            "max_anchors": 3,
        },
    )
    assert r_auto.status_code == 200, r_auto.text
    auto_data = r_auto.json()
    assert len(auto_data["targets"]) >= 2
    assert len(auto_data["anchors"]) >= 1
    assert all(a["requires_user_confirmation"] is True for a in auto_data["anchors"])
    assert all(a["spec"]["plane_relation"] == "UNKNOWN_DEPTH" for a in auto_data["anchors"])

    cal_payload = {
        "calibration_id": "v3_planar_cal",
        "level": "PLANAR_CALIBRATED",
        "homography_px_to_mm": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        "reprojection_rmse_px": 0.25,
        "physical_scale_rel_unc": 0.01,
    }

    # Persist a V2 mesh run first so /api/runs/mesh/{run_id}/vibefield & /api/transient/ods-slice(run_id) test real DB+NPZ
    r_run = client.post(
        "/api/runs/mesh",
        json={
            "video_path": str(vid_path),
            "sensors": sensor_payload,
            "calibration": cal_payload,
            "fps_override": fps,
            "nperseg": 32,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
            "ods_frequencies_hz": [12.0],
        },
    )
    assert r_run.status_code == 200, r_run.text
    run_id = r_run.json()["run_id"]

    # 2. POST /api/runs/mesh/{run_id}/vibefield
    r_vf = client.post(
        f"/api/runs/mesh/{run_id}/vibefield",
        json={"freq_hz": 12.0, "grid_width": 40, "grid_height": 30},
    )
    assert r_vf.status_code == 200, r_vf.text
    vf_data = r_vf.json()
    assert vf_data["status"] == "OK"
    assert vf_data["amplitude_grid"][0][0] is None  # strictly masked outside hull

    # 3. POST /api/transient/analyze
    r_tr = client.post(
        "/api/transient/analyze",
        json={
            "video_path": str(vid_path),
            "sensors": sensor_payload,
            "calibration": cal_payload,
            "fps_override": fps,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
            "nperseg": 32,
            "overlap_frac": 0.75,
            "f_max_hz": 40.0,
        },
    )
    assert r_tr.status_code == 200, r_tr.text
    tr_data = r_tr.json()
    assert tr_data["campbell"]["mode"] == "TACHOMETER_LESS_RIDGE_ESTIMATE"
    transient_id = tr_data["transient_id"]

    # 4. POST /api/transient/ods-slice (using transient_id and run_id)
    r_slice = client.post(
        "/api/transient/ods-slice",
        json={
            "transient_id": transient_id,
            "time_s": 0.45,
            "freq_hz": 12.0,
            "grid_width": 32,
            "grid_height": 24,
        },
    )
    assert r_slice.status_code == 200, r_slice.text
    slice_data = r_slice.json()
    assert slice_data["vibefield"]["status"] == "OK"

    r_slice_run = client.post(
        "/api/transient/ods-slice",
        json={
            "run_id": run_id,
            "time_s": 0.45,
            "freq_hz": 12.0,
            "nperseg": 32,
            "grid_width": 32,
            "grid_height": 24,
        },
    )
    assert r_slice_run.status_code == 200, r_slice_run.text
    assert r_slice_run.json()["vibefield"]["status"] == "OK"

    # 5. POST /api/disturbance-lab/run (single + sweep)
    r_dist = client.post(
        "/api/disturbance-lab/run",
        json={
            "video_path": str(vid_path),
            "sensors": sensor_payload,
            "calibration": cal_payload,
            "fps_override": fps,
            "nperseg": 32,
            "config": {"blur_sigma_px": 6.0},
        },
    )
    assert r_dist.status_code == 200, r_dist.text
    dist_res = r_dist.json()["result"]
    assert dist_res["baseline_validity_state"] == "VALID"
    assert dist_res["perturbed_validity_state"] == "REJECTED"
    assert dist_res["layer2_ml_status"] == "MEASUREMENT_REJECTED"

    r_sweep = client.post(
        "/api/disturbance-lab/run",
        json={
            "video_path": str(vid_path),
            "sensors": sensor_payload,
            "calibration": cal_payload,
            "fps_override": fps,
            "nperseg": 32,
            "sweep_param": "blur_sigma_px",
            "sweep_values": [0.0, 6.0],
        },
    )
    assert r_sweep.status_code == 200, r_sweep.text
    sweep_pts = r_sweep.json()["sweep"]["points"]
    assert [p["perturbed_validity_state"] for p in sweep_pts] == ["VALID", "REJECTED"]

    # Verify strict bounded LRU eviction (_TRANSIENT_CACHE_MAX == 4): push 4 more transient runs so initial transient_id evicts
    t_ids = [transient_id]
    for _ in range(4):
        resp_more = client.post(
            "/api/transient/analyze",
            json={
                "video_path": str(vid_path),
                "sensors": sensor_payload,
                "calibration": cal_payload,
                "fps_override": fps,
                "shutter_mode": "GLOBAL",
                "exposure_us": 500.0,
                "nperseg": 32,
                "overlap_frac": 0.75,
                "f_max_hz": 40.0,
            },
        )
        assert resp_more.status_code == 200
        t_ids.append(resp_more.json()["transient_id"])
    # Oldest (t_ids[0]) MUST be evicted (404), newest (t_ids[-1]) remains live (200)
    evicted = client.post("/api/transient/ods-slice", json={"transient_id": t_ids[0], "time_s": 0.45, "freq_hz": 12.0})
    assert evicted.status_code == 404
    latest = client.post("/api/transient/ods-slice", json={"transient_id": t_ids[-1], "time_s": 0.45, "freq_hz": 12.0})
    assert latest.status_code == 200


def test_presets_hosted_samples_fallback_when_rotor_dataset_absent(tmp_path: Path):
    """When full data/rotor_dataset is absent, rotor_1000rpm_unb1 and rotor_4s_unb1 fall back cleanly to data/hosted_samples/."""
    from backend.presets import get_preset, list_presets, resolve_video_path

    data_root = tmp_path / "data"
    data_root.mkdir()
    hosted_src = Path("data/hosted_samples").resolve()
    portable_src = Path("data/portable").resolve()
    assert (hosted_src / "kang_1000rpm_demo.mp4").is_file()
    assert (hosted_src / "kang_4s_rampup_demo.mp4").is_file()

    (data_root / "hosted_samples").symlink_to(hosted_src)
    (data_root / "portable").symlink_to(portable_src)

    presets = {p.preset_id: p for p in list_presets(base_dir=tmp_path)}
    assert presets["rotor_1000rpm_unb1"].exists is True
    assert presets["rotor_1000rpm_unb1"].rel_path == "data/hosted_samples/kang_1000rpm_demo.mp4"
    assert presets["rotor_1000rpm_unb1"].recommended_fps_override == 500.0

    assert presets["rotor_4s_unb1"].exists is True
    assert presets["rotor_4s_unb1"].rel_path == "data/hosted_samples/kang_4s_rampup_demo.mp4"
    assert presets["rotor_4s_unb1"].recommended_fps_override == 250.0
    assert presets["rotor_4s_unb1"].default_target_roi["x"] == 435

    assert presets["rotor_2000rpm_unb1"].exists is True
    assert presets["rotor_2000rpm_unb1"].rel_path == "data/hosted_samples/kang_2000rpm_demo.mp4"
    assert presets["rotor_2000rpm_unb1"].recommended_fps_override == 500.0
    assert presets["rotor_3000rpm_unb1"].exists is True
    assert presets["rotor_3000rpm_unb1"].rel_path == "data/hosted_samples/kang_3000rpm_demo.mp4"
    assert presets["rotor_3000rpm_unb1"].recommended_fps_override == 500.0

    p1 = resolve_video_path("rotor_1000rpm_unb1", None, tmp_path / "uploads", base_dir=tmp_path)
    p2 = resolve_video_path("rotor_4s_unb1", None, tmp_path / "uploads", base_dir=tmp_path)
    assert p1.name == "kang_1000rpm_demo.mp4"
    assert p2.name == "kang_4s_rampup_demo.mp4"

    p4_meta = get_preset("rotor_4s_unb1", base_dir=tmp_path)
    assert p4_meta is not None and p4_meta["recommended_fps_override"] == 250.0


def test_cloud_cors_vercel_origin_and_hosted_demo_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """create_app permits *.vercel.app origins and reports PHASESIGHT_HOSTED_DEMO=1 in /api/v1/health."""
    from backend.deps import reset_dependencies
    from backend.main import create_app

    reset_dependencies()
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("PHASESIGHT_HOSTED_DEMO", "1")
    monkeypatch.setenv("PHASESIGHT_CORS_ORIGINS", "https://phasesight-ui.vercel.app,https://*.vercel.app")
    cloud_app = create_app()
    try:
        with TestClient(cloud_app) as tc:
            h = tc.get("/api/v1/health")
            assert h.status_code == 200
            assert h.json()["hosted_demo_mode"] is True

            pre = tc.options(
                "/api/v1/videos/presets",
                headers={
                    "Origin": "https://phasesight-git-preview-team.vercel.app",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert pre.status_code == 200
            assert (
                pre.headers.get("access-control-allow-origin")
                == "https://phasesight-git-preview-team.vercel.app"
            )
    finally:
        reset_dependencies()


def test_mesh_session_force_replace_stop_active_and_idle_reaper(tmp_path: Path):
    """Starting a new mesh session auto-replaces an orphaned one (force_replace=True), /stop-active clears it, and idle timeout reaps stale sessions."""
    temp_storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    temp_manager = MonitoringManager(uploads_dir=tmp_path / "uploads", idle_timeout_s=0.15)
    app.dependency_overrides[get_storage] = lambda: temp_storage
    app.dependency_overrides[get_manager] = lambda: temp_manager

    base_sensors = [
        {
            "sensor_id": "T1",
            "label": "Node 1",
            "role": "TARGET",
            "asset_id": "cam_asset",
            "bbox_xywh": [80, 80, 45, 45],
            "ref_center_px": [102.5, 102.5],
            "tracker_algo": "AUTO",
            "dof_mode": "2D_FULL",
            "plane_relation": "UNKNOWN_DEPTH",
        },
        {
            "sensor_id": "A1",
            "label": "Anchor 1",
            "role": "STATIC_ANCHOR",
            "asset_id": "cam_asset",
            "bbox_xywh": [200, 160, 45, 45],
            "ref_center_px": [222.5, 182.5],
            "tracker_algo": "AUTO",
            "dof_mode": "2D_FULL",
            "plane_relation": "COPLANAR_VERIFIED",
        },
    ]

    try:
        with TestClient(app) as tc:
            # 1. Start initial browser webcam mesh session
            r1 = tc.post(
                "/api/v1/sessions/mesh/start",
                json={
                    "source_type": "browser_webcam",
                    "sensors": base_sensors,
                    "fps_override": 30.0,
                    "shutter_mode": "ROLLING",
                    "exposure_us": 500.0,
                },
            )
            assert r1.status_code == 201, r1.text
            sid1 = r1.json()["session_id"]

            # 2. Explicit force_replace=False preserves 409 guard when desired
            r_conflict = tc.post(
                "/api/v1/sessions/mesh/start",
                json={
                    "source_type": "browser_webcam",
                    "sensors": base_sensors,
                    "fps_override": 30.0,
                    "shutter_mode": "ROLLING",
                    "force_replace": False,
                },
            )
            assert r_conflict.status_code == 409

            # 3. Default force_replace=True cleanly terminates sid1 and starts sid2
            r2 = tc.post(
                "/api/v1/sessions/mesh/start",
                json={
                    "source_type": "browser_webcam",
                    "sensors": base_sensors,
                    "fps_override": 30.0,
                    "shutter_mode": "ROLLING",
                },
            )
            assert r2.status_code == 201, r2.text
            sid2 = r2.json()["session_id"]
            assert sid2 != sid1

            act = tc.get("/api/v1/sessions/active").json()
            assert act["active"] is True
            assert act["session_id"] == sid2

            # 4. /stop-active clears any active session immediately
            stop_act = tc.post("/api/v1/sessions/stop-active")
            assert stop_act.status_code == 200
            assert stop_act.json()["stopped"] is True
            assert stop_act.json()["session_id"] == sid2
            assert tc.get("/api/v1/sessions/active").json()["active"] is False

            # 5. Idle reaper clears orphaned session after idle_timeout_s
            r3 = tc.post(
                "/api/v1/sessions/mesh/start",
                json={
                    "source_type": "browser_webcam",
                    "sensors": base_sensors,
                    "fps_override": 30.0,
                    "shutter_mode": "ROLLING",
                },
            )
            assert r3.status_code == 201
            time.sleep(0.25)
            reaped_active = tc.get("/api/v1/sessions/active").json()
            assert reaped_active["active"] is False
    finally:
        temp_manager.shutdown()
        temp_storage.close()
        app.dependency_overrides.clear()


def test_ladisk_2d_preset_analysis_and_planar_vibefield(client: TestClient):
    """Curated 2D LADISK structural plate preset includes ArUco planar calibration and renders a valid 2D VibeField."""
    presets = {p["preset_id"]: p for p in client.get("/api/v1/videos/presets").json()}
    ladisk = presets["ladisk_plate_2d"]
    assert ladisk["exists"] is True
    assert ladisk["recommended_fps_override"] == 1000.0
    assert ladisk["recommended_nperseg"] == 64
    assert len(ladisk["default_sensors"]) == 9
    assert ladisk["default_calibration"]["level"] == "PLANAR_CALIBRATED"

    run_resp = client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "ladisk_plate_2d",
            "sensors": ladisk["default_sensors"],
            "calibration": ladisk["default_calibration"],
            "fps_override": 1000.0,
            "nperseg": 64,
            "shutter_mode": "GLOBAL",
            "exposure_us": 100.0,
        },
    )
    assert run_resp.status_code == 200, run_resp.text
    run_data = run_resp.json()
    assert run_data["validity"]["validity_state"] == "VALID"
    assert run_data["summary"]["ods_units"] == "mm"
    assert len(run_data["ods_results"]) >= 1

    vf_resp = client.post(
        f"/api/runs/mesh/{run_data['run_id']}/vibefield",
        json={"freq_hz": run_data["ods_results"][0]["frequency_hz"]},
    )
    assert vf_resp.status_code == 200, vf_resp.text
    vf = vf_resp.json()
    assert vf["status"] == "OK"
    assert len(vf["hull_vertices_px"]) >= 4


def test_spatial_baseline_linkage_unlocks_layer2_ml_mechanisms(client: TestClient):
    """Registering SpatialBaseline links baseline spectrum so subsequent faulty run emits Layer 2 candidate mechanisms."""
    asset_resp = client.post(
        "/api/v1/assets",
        json={
            "asset_id": "ast_pass_e_ml",
            "name": "Pass E ML Verification Rotor",
            "nominal_speed_rpm": 510.0,
            "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
            "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            "expected_fps": 60.0,
        },
    )
    assert asset_resp.status_code == 201, asset_resp.text

    good_cal = client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_pass_e_ml",
            "image_points_px": [[40.0, 40.0], [600.0, 40.0], [600.0, 440.0], [40.0, 440.0]],
            "world_points_mm": [[10.0, 10.0], [150.0, 10.0], [150.0, 110.0], [10.0, 110.0]],
        },
    )
    assert good_cal.status_code == 200, good_cal.text

    prop = client.post(
        "/api/automesh/propose",
        json={
            "preset_id": "portable_baseline",
            "max_targets": 5,
            "max_anchors": 2,
            "preview_frames": 24,
        },
    )
    assert prop.status_code == 200, prop.text
    prop_data = prop.json()
    sensors = [c["spec"] for c in prop_data["targets"]] + [
        {**c["spec"], "plane_relation": "COPLANAR_VERIFIED"} for c in prop_data["anchors"]
    ]

    base_run_resp = client.post(
        "/api/runs/mesh",
        json={
            "asset_id": "ast_pass_e_ml",
            "preset_id": "portable_baseline",
            "sensors": sensors,
            "calibration_id": "cal_pass_e_ml",
            "nominal_rpm": 510.0,
            "fps_override": 60.0,
            "nperseg": 128,
            "shutter_mode": "GLOBAL",
            "exposure_us": 1000.0,
        },
    )
    assert base_run_resp.status_code == 200, base_run_resp.text
    base_run = base_run_resp.json()
    assert base_run["validity"]["validity_state"] in ("VALID", "DEGRADED")

    sb_resp = client.post(
        "/api/baselines/spatial",
        json={
            "baseline_id": "sb_pass_e_ml",
            "asset_id": "ast_pass_e_ml",
            "run_id": base_run["run_id"],
        },
    )
    assert sb_resp.status_code == 200, sb_resp.text

    changed_run_resp = client.post(
        "/api/runs/mesh",
        json={
            "asset_id": "ast_pass_e_ml",
            "preset_id": "portable_changed",
            "sensors": sensors,
            "calibration_id": "cal_pass_e_ml",
            "spatial_baseline_id": "sb_pass_e_ml",
            "nominal_rpm": 510.0,
            "fps_override": 60.0,
            "nperseg": 128,
            "shutter_mode": "GLOBAL",
            "exposure_us": 1000.0,
        },
    )
    assert changed_run_resp.status_code == 200, changed_run_resp.text
    changed_run = changed_run_resp.json()
    assert changed_run["validity"]["validity_state"] in ("VALID", "DEGRADED")
    l2 = changed_run["diagnostics_v2"]["layer2_ml"]
    assert l2["status"] == "CANDIDATE_MECHANISMS", l2
    assert len(l2["model_evidence"]["candidate_mechanisms"]) >= 1
    assert l2["physical_evidence"]["delta_1x_db"] is not None
    assert l2["physical_evidence"]["delta_2x_db"] is not None


def test_hosted_samples_h264_codec_curated_presets_and_disturbance_valid(client: TestClient):
    """Pass H regressions: H.264 hosted clips, clean Kang 1000RPM diagnostics, and 0.0 Disturbance VALID."""
    import os
    import cv2

    hosted_dir = Path("data/hosted_samples")
    mp4s = sorted(hosted_dir.glob("*.mp4"))
    assert len(mp4s) == 5, f"Expected 5 hosted samples, found {mp4s}"
    total_bytes = 0
    for mp4 in mp4s:
        total_bytes += os.path.getsize(mp4)
        cap = cv2.VideoCapture(str(mp4))
        assert cap.isOpened(), f"Could not open {mp4}"
        fc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fcc = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()
        cap.release()
        assert fcc in {"h264", "avc1", "x264"}, f"{mp4.name} must be H.264, got {fcc!r}"
        raw = mp4.read_bytes()
        assert b"avc1" in raw, f"{mp4.name} missing avc1 box"
        moov_idx, mdat_idx = raw.find(b"moov"), raw.find(b"mdat")
        assert 0 < moov_idx < mdat_idx, f"{mp4.name} missing +faststart moov before mdat"
    assert total_bytes <= 8 * 1024 * 1024, f"Hosted samples exceed 8 MB ({total_bytes} B)"

    presets = client.get("/api/v1/videos/presets").json()
    by_id = {p["preset_id"]: p for p in presets}

    # Kang 1000 RPM curated sensors: zero contaminated anchor, zero unobservable aperture, zero misalignment
    kang = by_id["rotor_1000rpm_unb1"]
    kang_res = client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": kang["default_sensors"],
            "fps_override": kang["recommended_fps_override"],
            "nperseg": kang["recommended_nperseg"],
            "nominal_rpm": kang["recommended_nominal_rpm"],
            "shutter_mode": "GLOBAL",
            "exposure_us": kang["recommended_exposure_us"],
            "machine_type": "ROTATING",
        },
    )
    assert kang_res.status_code == 200, kang_res.text
    kd = kang_res.json()
    assert kd["validity"]["validity_state"] == "VALID", kd["validity"]
    reasons = set(kd["validity"]["reasons"])
    assert "CONTAMINATED_ANCHOR" not in reasons, reasons
    assert "UNOBSERVABLE_APERTURE" not in reasons, reasons
    assert "EXPOSURE_UNQUANTIFIED" not in reasons, reasons
    l1_labels = [h["label"] for h in kd["diagnostics_v2"]["layer1_physics"]["hypotheses"]]
    assert not any("Shaft Misalignment" in lbl for lbl in l1_labels), l1_labels

    # Kang 1000 RPM AutoMesh: anchors sit on lower static bench pedestals (y >= 0.84*H) and run stays VALID
    am_prop = client.post(
        "/api/automesh/propose",
        json={"preset_id": "rotor_1000rpm_unb1", "max_targets": 6, "max_anchors": 2},
    )
    assert am_prop.status_code == 200, am_prop.text
    am_data = am_prop.json()
    for anc in am_data["anchors"]:
        cy_norm = float(anc["spec"]["ref_center_px"][1]) / float(am_data["frame_height"])
        assert cy_norm >= 0.84, f"Expected rigid pedestal anchor >= 0.84H, got {anc['spec']}"
    am_sensors = [c["spec"] for c in am_data["targets"]] + [
        {**c["spec"], "plane_relation": "COPLANAR_VERIFIED"} for c in am_data["anchors"]
    ]
    kang_am_res = client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": am_sensors,
            "fps_override": kang["recommended_fps_override"],
            "nperseg": kang["recommended_nperseg"],
            "nominal_rpm": kang["recommended_nominal_rpm"],
            "shutter_mode": "GLOBAL",
            "exposure_us": kang["recommended_exposure_us"],
            "machine_type": "ROTATING",
        },
    )
    assert kang_am_res.status_code == 200, kang_am_res.text
    k_am = kang_am_res.json()
    assert k_am["validity"]["validity_state"] == "VALID", k_am["validity"]
    assert "CONTAMINATED_ANCHOR" not in set(k_am["validity"]["reasons"]), k_am["validity"]

    # Portable healthy baseline standalone never emits rotor cleaning buildup maintenance prompt
    pb_res = client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "portable_baseline",
            "sensors": [
                {
                    "sensor_id": "T1",
                    "label": "T1",
                    "role": "TARGET",
                    "asset_id": "preset_asset",
                    "bbox_xywh": [400, 150, 64, 64],
                    "ref_center_px": [432.0, 182.0],
                },
                {
                    "sensor_id": "A1",
                    "label": "A1",
                    "role": "STATIC_ANCHOR",
                    "asset_id": "preset_asset",
                    "bbox_xywh": [80, 60, 64, 64],
                    "ref_center_px": [112.0, 92.0],
                    "plane_relation": "COPLANAR_VERIFIED",
                },
            ],
            "fps_override": 60.0,
            "nperseg": 128,
            "nominal_rpm": 510.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 1000.0,
            "machine_type": "ROTATING",
        },
    )
    assert pb_res.status_code == 200, pb_res.text
    pb_text = str(pb_res.json()["diagnostics_v2"]["layer1_physics"])
    assert "Verify rotor cleanliness/buildup" not in pb_text, pb_text

    # Disturbance Lab on Steel Rotor 1000 RPM: 0.0 -> VALID (>=0.90 valid frames), blur+shake -> REJECTED + Hard AI lock
    ref_cal = {
        "calibration_id": "disturbance_lab_ref_planar",
        "level": "PLANAR_CALIBRATED",
        "homography_px_to_mm": [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 1.0]],
        "reprojection_rmse_px": 0.25,
        "physical_scale_rel_unc": 0.01,
    }
    clean_dist = client.post(
        "/api/disturbance-lab/run",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": kang["default_sensors"],
            "calibration": ref_cal,
            "fps_override": kang["recommended_fps_override"],
            "nominal_rpm": kang["recommended_nominal_rpm"],
            "exposure_us": kang["recommended_exposure_us"],
            "max_frames": 72,
            "nperseg": 64,
            "config": {"seed": 42},
        },
    )
    assert clean_dist.status_code == 200, clean_dist.text
    cr = clean_dist.json()["result"]
    assert cr["perturbed_validity_state"] == "VALID", cr
    assert cr["perturbed_valid_frame_fraction"] >= 0.90, cr

    rej_dist = client.post(
        "/api/disturbance-lab/run",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": kang["default_sensors"],
            "calibration": ref_cal,
            "fps_override": kang["recommended_fps_override"],
            "nominal_rpm": kang["recommended_nominal_rpm"],
            "exposure_us": kang["recommended_exposure_us"],
            "max_frames": 72,
            "nperseg": 64,
            "config": {
                "camera_shake_px": 10.0,
                "camera_roll_deg": 2.0,
                "blur_sigma_px": 5.5,
                "frame_drop_rate": 0.35,
                "rolling_shutter_row_us": 85.0,
                "seed": 42,
            },
        },
    )
    assert rej_dist.status_code == 200, rej_dist.text
    rr = rej_dist.json()["result"]
    assert rr["perturbed_validity_state"] == "REJECTED", rr
    assert rr["layer2_ml_status"] == "MEASUREMENT_REJECTED", rr


def test_clear_mesh_runs_history_preserves_pinned_baselines(client: TestClient, tmp_path: Path):
    """DELETE /api/runs/mesh deletes unpinned history runs while keeping SpatialBaseline source runs."""
    from phasesight.synthetic import generate_multipoint_ods_video

    client.post(
        "/api/v1/assets",
        json={
            "name": "History Clear Rig",
            "nominal_speed_rpm": 510.0,
            "target_roi": {"x": 80, "y": 120, "width": 41, "height": 41},
            "anchor_roi": {"x": 280, "y": 240, "width": 41, "height": 41},
            "expected_fps": 60.0,
            "asset_id": "ast_clear_hist",
        },
    )
    mp4_path = tmp_path / "hist_clear.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.5, -0.5, -1.0),
        fps=60.0,
        duration_s=2.0,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        include_static_anchor=True,
        output_path=mp4_path,
    )
    payload = {
        "asset_id": "ast_clear_hist",
        "video_path": str(mp4_path),
        "sensors": [sp.to_dict() for sp in scene.sensors],
        "fps_override": 60.0,
        "nperseg": 32,
        "shutter_mode": "GLOBAL",
        "exposure_us": 500.0,
    }
    r1 = client.post("/api/runs/mesh", json={**payload, "run_id": "run_pinned_base"}).json()
    r2 = client.post("/api/runs/mesh", json={**payload, "run_id": "run_scratch_1"}).json()
    assert r1["run_id"] == "run_pinned_base" and r2["run_id"] == "run_scratch_1"

    sb = client.post(
        "/api/baselines/spatial",
        json={"baseline_id": "sb_hist_keep", "asset_id": "ast_clear_hist", "run_id": "run_pinned_base"},
    )
    assert sb.status_code == 200

    clr = client.delete("/api/runs/mesh?asset_id=ast_clear_hist&preserve_pinned_baselines=true")
    assert clr.status_code == 200
    assert clr.json()["deleted_count"] == 1
    rem_ids = [r["run_id"] for r in client.get("/api/runs/mesh?asset_id=ast_clear_hist").json()]
    assert rem_ids == ["run_pinned_base"]


def test_nyquist_aliasing_gate_and_upload_guardrails(client: TestClient, tmp_path: Path, monkeypatch):
    """Entering nominal_rpm > usable Nyquist band flags FUNDAMENTAL_ABOVE_NYQUIST; upload size > limit returns 413."""
    from phasesight.metrology import ML_DIAGNOSTICS, REASON_FUNDAMENTAL_ABOVE_NYQUIST
    from phasesight.synthetic import generate_multipoint_ods_video

    # 1. Verify upload limit returns 413 without buffering arbitrarily huge videos
    monkeypatch.setenv("PHASESIGHT_MAX_UPLOAD_MB", "1")
    oversized = b"\x00" * (1024 * 1024 + 64)
    up_res = client.post(
        "/api/v1/videos/preview",
        files={"file": ("too_big.mp4", oversized, "video/mp4")},
    )
    assert up_res.status_code == 413, up_res.text

    # 2. Verify nominal_rpm > usable band triggers FUNDAMENTAL_ABOVE_NYQUIST & strips ML_DIAGNOSTICS
    mp4_30fps = tmp_path / "alias_30fps.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.5, -0.5, -1.0),
        fps=30.0,
        duration_s=3.0,
        frequency_hz=8.0,
        base_amplitude_px=0.45,
        include_static_anchor=True,
        output_path=mp4_30fps,
    )
    run_res = client.post(
        "/api/runs/mesh",
        json={
            "asset_id": None,
            "video_path": str(mp4_30fps),
            "sensors": [sp.to_dict() for sp in scene.sensors],
            "nominal_rpm": 1320.0,  # 22.0 Hz > 12.6 Hz usable max @ 30 FPS
            "nperseg": 32,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert run_res.status_code == 200, run_res.text
    val = run_res.json()["validity"]
    assert val["validity_state"] == "DEGRADED"
    assert REASON_FUNDAMENTAL_ABOVE_NYQUIST in val["reasons"]
    assert ML_DIAGNOSTICS not in val["permitted_analyses"]





