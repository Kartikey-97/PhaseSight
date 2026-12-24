"""Regression tests for multi-user workspace isolation, Live session pool, and API hardening."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.deps import reset_dependencies
from backend.main import create_app


@pytest.fixture
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("PHASESIGHT_DB_PATH", str(tmp_path / "phasesight.db"))
    monkeypatch.setenv("PHASESIGHT_DISABLE_AUTO_SEED", "1")
    reset_dependencies()
    app = create_app()
    with TestClient(app) as client:
        yield client
    reset_dependencies()


def _make_tiny_mp4(path: Path, n_frames: int = 40, w: int = 160, h: int = 120) -> Path:
    rng = np.random.default_rng(123)
    base = rng.integers(35, 220, size=(h, w), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (w, h))
    for k in range(n_frames):
        frame = np.roll(base, int(round(np.sin(2 * np.pi * k / 10))), axis=1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def _basic_sensors() -> list[dict]:
    return [
        {
            "sensor_id": "T1",
            "label": "T1",
            "role": "TARGET",
            "asset_id": "iso_asset",
            "bbox_xywh": [40, 40, 32, 32],
            "ref_center_px": [56.0, 56.0],
            "dof_mode": "2D_FULL",
            "plane_relation": "COPLANAR_VERIFIED",
        },
        {
            "sensor_id": "A1",
            "label": "A1",
            "role": "STATIC_ANCHOR",
            "asset_id": "iso_asset",
            "bbox_xywh": [100, 40, 32, 32],
            "ref_center_px": [116.0, 56.0],
            "dof_mode": "2D_FULL",
            "plane_relation": "COPLANAR_VERIFIED",
        },
    ]


def test_multiuser_mesh_runs_calibrations_uploads_and_clear_history_isolated(
    isolated_client: TestClient, tmp_path: Path
) -> None:
    hdr_a = {"X-PhaseSight-Client": "ps_user_alpha_001"}
    hdr_b = {"X-PhaseSight-Client": "ps_user_beta_002"}

    # Upload a private clip as User A
    clip_path = _make_tiny_mp4(tmp_path / "private_a.avi")
    with open(clip_path, "rb") as fh:
        up_a = isolated_client.post(
            "/api/v1/videos/preview",
            files={"file": ("private_a.avi", fh, "video/x-msvideo")},
            headers=hdr_a,
        )
    assert up_a.status_code == 200, up_a.text
    upload_id_a = up_a.json()["upload_id"]
    assert upload_id_a

    # User B cannot preview or stream User A's private upload
    prev_b = isolated_client.post(
        "/api/v1/videos/preview",
        json={"upload_id": upload_id_a},
        headers=hdr_b,
    )
    assert prev_b.status_code == 404
    stream_b = isolated_client.get(
        f"/api/v1/videos/stream?upload_id={upload_id_a}",
        headers=hdr_b,
    )
    assert stream_b.status_code == 404

    # User A runs mesh analysis on their private upload
    run_a = isolated_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": upload_id_a,
            "sensors": _basic_sensors(),
            "fps_override": 60.0,
            "nperseg": 32,
            "shutter_mode": "GLOBAL",
        },
        headers=hdr_a,
    )
    assert run_a.status_code == 200, run_a.text
    run_a_id = run_a.json()["run_id"]

    # User B runs mesh analysis on a bundled clip
    clip_b = _make_tiny_mp4(tmp_path / "private_b.avi")
    with open(clip_b, "rb") as fh:
        up_b = isolated_client.post(
            "/api/v1/videos/preview",
            files={"file": ("private_b.avi", fh, "video/x-msvideo")},
            headers=hdr_b,
        )
    assert up_b.status_code == 200
    run_b = isolated_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": up_b.json()["upload_id"],
            "sensors": _basic_sensors(),
            "fps_override": 60.0,
            "nperseg": 32,
            "shutter_mode": "GLOBAL",
        },
        headers=hdr_b,
    )
    assert run_b.status_code == 200, run_b.text
    run_b_id = run_b.json()["run_id"]

    # Listing & single-run fetches are strictly isolated
    list_a = isolated_client.get("/api/runs/mesh", headers=hdr_a).json()
    list_b = isolated_client.get("/api/runs/mesh", headers=hdr_b).json()
    assert [r["run_id"] for r in list_a] == [run_a_id]
    assert [r["run_id"] for r in list_b] == [run_b_id]
    assert isolated_client.get(f"/api/runs/mesh/{run_a_id}", headers=hdr_b).status_code == 404
    assert isolated_client.delete(f"/api/runs/mesh/{run_a_id}", headers=hdr_b).status_code == 404

    # User B clicking Clear History NEVER deletes User A's runs
    clr_b = isolated_client.delete("/api/runs/mesh", headers=hdr_b)
    assert clr_b.status_code == 200
    assert clr_b.json()["deleted_count"] == 1
    assert isolated_client.get("/api/runs/mesh", headers=hdr_b).json() == []
    assert [r["run_id"] for r in isolated_client.get("/api/runs/mesh", headers=hdr_a).json()] == [run_a_id]

    # Calibrations are scoped per workspace too
    cal_a = isolated_client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_user_alpha_001",
            "image_points_px": [[10, 10], [110, 10], [110, 110], [10, 110]],
            "world_points_mm": [[0, 0], [50, 0], [50, 50], [0, 50]],
            "plane_label": "user_a_plane",
        },
        headers=hdr_a,
    )
    assert cal_a.status_code == 200, cal_a.text
    cal_a_id = cal_a.json()["calibration"]["calibration_id"]
    cal_b_ids = [c["calibration_id"] for c in isolated_client.get("/api/calibrations", headers=hdr_b).json()]
    assert cal_a_id not in cal_b_ids
    assert "ladisk_view1_320" in cal_b_ids
    assert isolated_client.get(f"/api/calibrations/{cal_a_id}", headers=hdr_b).status_code == 404


def test_multiuser_live_sessions_run_concurrently_without_hijacking_or_spying(
    isolated_client: TestClient,
) -> None:
    hdr_a = {"X-PhaseSight-Client": "ps_live_alpha_001"}
    hdr_b = {"X-PhaseSight-Client": "ps_live_beta_002"}

    # User A starts a browser_webcam live session
    s_a = isolated_client.post(
        "/api/v1/sessions/mesh/start",
        json={
            "source_type": "browser_webcam",
            "sensors": _basic_sensors(),
            "expected_fps": 15.0,
            "force_replace": True,
        },
        headers=hdr_a,
    )
    assert s_a.status_code == 201, s_a.text
    sid_a = s_a.json()["session_id"]

    # User B must NOT see User A's active session or access its frames/stop endpoint
    act_b = isolated_client.get("/api/v1/sessions/active", headers=hdr_b)
    assert act_b.status_code == 200
    assert act_b.json()["active"] is False
    assert isolated_client.get(f"/api/v1/sessions/mesh/{sid_a}", headers=hdr_b).status_code == 404
    assert isolated_client.get(f"/api/v1/sessions/mesh/{sid_a}/frame.jpg", headers=hdr_b).status_code == 404
    assert isolated_client.post(f"/api/v1/sessions/mesh/{sid_a}/stop", headers=hdr_b).status_code == 404

    # User B starts their own concurrent live session with force_replace=True -> must NOT kill User A!
    s_b = isolated_client.post(
        "/api/v1/sessions/mesh/start",
        json={
            "source_type": "browser_webcam",
            "sensors": _basic_sensors(),
            "expected_fps": 15.0,
            "force_replace": True,
        },
        headers=hdr_b,
    )
    assert s_b.status_code == 201, s_b.text
    sid_b = s_b.json()["session_id"]
    assert sid_b != sid_a

    # Both sessions are simultaneously active for their respective owners
    assert isolated_client.get("/api/v1/sessions/active", headers=hdr_a).json()["session_id"] == sid_a
    assert isolated_client.get("/api/v1/sessions/active", headers=hdr_b).json()["session_id"] == sid_b

    # User B stopping their active session leaves User A untouched
    isolated_client.post("/api/v1/sessions/stop-active", headers=hdr_b)
    assert isolated_client.get("/api/v1/sessions/active", headers=hdr_b).json()["active"] is False
    assert isolated_client.get("/api/v1/sessions/active", headers=hdr_a).json()["session_id"] == sid_a

    # Clean up User A
    isolated_client.post(f"/api/v1/sessions/mesh/{sid_a}/stop", json={"persist_run": False}, headers=hdr_a)


def test_api_hardening_no_500s_and_automesh_camera_only_has_anchors(
    isolated_client: TestClient,
) -> None:
    # 1. Unknown asset_id on planar calibration returns clean 404 (not 500 SQLite FK error)
    cal_bad = isolated_client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "cal_bad_asset_001",
            "asset_id": "nonexistent_asset_xyz",
            "image_points_px": [[10, 10], [110, 10], [110, 110], [10, 110]],
            "world_points_mm": [[0, 0], [50, 0], [50, 50], [0, 50]],
        },
    )
    assert cal_bad.status_code == 404

    # 2. Protected system asset cannot be deleted
    del_sys = isolated_client.delete("/api/v1/assets/portable_rotor_bench")
    assert del_sys.status_code == 403

    # 3. GET /api/v1/runs rejects limit=-1 with 422
    bad_limit = isolated_client.get("/api/v1/runs?limit=-1")
    assert bad_limit.status_code == 422

    # 4. Disturbance Lab caps max_frames <= 300
    bad_dist = isolated_client.post(
        "/api/disturbance-lab/run",
        json={
            "preset_id": "portable_baseline",
            "sensors": _basic_sensors(),
            "max_frames": 9999,
        },
    )
    assert bad_dist.status_code == 422

    # 5. portable_camera_only preset includes default_sensors with a static anchor and triggers REJECTED Hard AI Interlock
    if Path("data/portable/camera_only.mp4").is_file():
        presets = isolated_client.get("/api/v1/videos/presets").json()
        cam_p = next(p for p in presets if p["preset_id"] == "portable_camera_only")
        assert cam_p.get("default_sensors"), "portable_camera_only must provide default_sensors"
        assert any(s["role"] == "STATIC_ANCHOR" for s in cam_p["default_sensors"])
        res_cam = isolated_client.post(
            "/api/runs/mesh",
            json={
                "preset_id": "portable_camera_only",
                "sensors": cam_p["default_sensors"],
                "fps_override": 60.0,
                "nominal_rpm": 510.0,
                "nperseg": 128,
                "shutter_mode": "GLOBAL",
                "exposure_us": 1000.0,
            },
        )
        assert res_cam.status_code == 200, res_cam.text
        body_cam = res_cam.json()
        assert body_cam["validity"]["validity_state"] == "REJECTED", body_cam["validity"]
        assert body_cam["diagnostics_v2"]["layer2_ml"]["status"] == "MEASUREMENT_REJECTED"

    # 6. Magnifier on ladisk_plate_2d succeeds cleanly instead of 422 ROI overlap
    if Path("data/hosted_samples/ladisk_plate_2d_demo.mp4").is_file() or Path(
        "data/ladisk_plate_2d/view1.mp4"
    ).is_file():
        mag = isolated_client.post(
            "/api/v1/diagnostics/magnify-preset",
            json={"preset_id": "ladisk_plate_2d", "target_freq_hz": 90.0, "gain": 12.0},
        )
        assert mag.status_code == 200, mag.text


def test_two_users_can_share_preset_calibration_without_403(isolated_client):
    """Built-in preset calibrations (ladisk_view1_320) must be readable by all workspaces."""
    presets = isolated_client.get("/api/v1/videos/presets").json()
    lad = next((p for p in presets if p["preset_id"] == "ladisk_plate_2d" and p.get("exists")), None)
    if lad is None or not lad.get("default_calibration"):
        pytest.skip("ladisk_plate_2d preset not available")

    cal = lad["default_calibration"]
    sensors = lad["default_sensors"][:3]

    # User A runs ladisk_plate_2d with inline preset calibration
    ra = isolated_client.post(
        "/api/runs/mesh",
        headers={"X-PhaseSight-Client": "judge-alpha"},
        json={
            "preset_id": "ladisk_plate_2d",
            "sensors": sensors,
            "calibration_id": cal["calibration_id"],
            "calibration": cal,
            "fps_override": 1000,
            "nperseg": 64,
            "shutter_mode": "GLOBAL",
            "machine_type": "STRUCTURAL",
        },
    )
    assert ra.status_code == 200, ra.text

    # User B runs ladisk_plate_2d with the same preset calibration -> must succeed (never 403)
    rb = isolated_client.post(
        "/api/runs/mesh",
        headers={"X-PhaseSight-Client": "judge-beta"},
        json={
            "preset_id": "ladisk_plate_2d",
            "sensors": sensors,
            "calibration_id": cal["calibration_id"],
            "calibration": cal,
            "fps_override": 1000,
            "nperseg": 64,
            "shutter_mode": "GLOBAL",
            "machine_type": "STRUCTURAL",
        },
    )
    assert rb.status_code == 200, rb.text
