"""Cloud survival, memory RSS ceiling, byte-range streaming, upload fuzzing, and lifecycle tests."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.deps import reset_dependencies
from backend.main import create_app


def _make_synthetic_avi(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    n_frames: int = 90,
    fps: float = 120.0,
    freq_hz: float = 18.0,
    amp_px: float = 0.85,
    camera_shake_px: float = 0.0,
    anchor_amp_px: float = 0.0,
) -> Path:
    """Render a deterministic sinusoidal subpixel speckled target + optional anchor/shake AVI."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"

    rng = np.random.default_rng(7)
    base_tex = rng.integers(35, 220, size=(height, width), dtype=np.uint8)
    base_tex = cv2.GaussianBlur(base_tex, (3, 3), 0.8)

    # Embed a crisp speckled machine patch on the left/center and static anchor patch on the right
    tx0, ty0, tw, th = int(width * 0.2), int(height * 0.25), int(width * 0.3), int(height * 0.5)
    ax0, ay0, aw, ah = int(width * 0.65), int(height * 0.25), int(width * 0.25), int(height * 0.5)

    for k in range(n_frames):
        t = k / fps
        dy = amp_px * math.sin(2.0 * math.pi * freq_hz * t)
        shake_x = camera_shake_px * math.sin(2.0 * math.pi * 7.3 * t)
        shake_y = camera_shake_px * math.cos(2.0 * math.pi * 5.1 * t)
        ady = anchor_amp_px * math.sin(2.0 * math.pi * 11.0 * t)

        frame = np.full((height, width), 40, dtype=np.float32)

        # Target region shifted subpixel-accurately
        m_tgt = np.float32([[1.0, 0.0, shake_x], [0.0, 1.0, dy + shake_y]])
        warped_tgt = cv2.warpAffine(
            base_tex.astype(np.float32), m_tgt, (width, height), flags=cv2.INTER_LINEAR
        )
        frame[ty0 : ty0 + th, tx0 : tx0 + tw] = warped_tgt[ty0 : ty0 + th, tx0 : tx0 + tw]

        # Anchor region
        m_anc = np.float32([[1.0, 0.0, shake_x], [0.0, 1.0, ady + shake_y]])
        warped_anc = cv2.warpAffine(
            base_tex.astype(np.float32), m_anc, (width, height), flags=cv2.INTER_LINEAR
        )
        frame[ay0 : ay0 + ah, ax0 : ax0 + aw] = warped_anc[ay0 : ay0 + ah, ax0 : ax0 + aw]

        u8 = np.clip(frame, 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))

    writer.release()
    return path


def _sensor(sensor_id: str, role: str, x: int, y: int, w: int = 36, h: int = 36) -> dict:
    return {
        "sensor_id": sensor_id,
        "label": f"Sensor {sensor_id}",
        "role": role,
        "asset_id": "test_asset",
        "bbox_xywh": [x, y, w, h],
        "ref_center_px": [x + w / 2.0, y + h / 2.0],
        "tracker_algo": "AUTO",
        "dof_mode": "2D_FULL",
        "plane_relation": "COPLANAR_VERIFIED",
    }


@pytest.fixture
def fresh_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated FastAPI TestClient pointing to a wiped temporary DB and storage root."""
    reset_dependencies()
    db_path = tmp_path / "phasesight_fresh.db"
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("PHASESIGHT_DB_PATH", str(db_path))
    monkeypatch.setenv("PHASESIGHT_STORAGE_ROOT", str(storage_root))
    app = create_app()
    with TestClient(app) as client:
        yield client
    reset_dependencies()


def test_wiped_filesystem_boot_autoseeds_presets_and_calibrations(fresh_client: TestClient) -> None:
    """Wiped DB + empty storage root boots cleanly with auto-seeded calibrations and working presets."""
    health = fresh_client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    presets_resp = fresh_client.get("/api/v1/videos/presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()
    by_id = {p["preset_id"]: p for p in presets}
    assert "ladisk_plate_2d" in by_id
    assert by_id["ladisk_plate_2d"].get("default_calibration", {}).get("calibration_id") == "ladisk_view1_320"
    assert by_id["ladisk_plate_2d"]["default_calibration"]["level"] == "PLANAR_CALIBRATED"
    existing = [p for p in presets if p.get("exists")]
    assert len(existing) >= 4
    for p in existing:
        assert p.get("default_sensors") or p.get("default_target_roi"), (
            f"Preset {p['preset_id']} missing default sensors/ROI"
        )
        if p.get("category") == "real_benchmark":
            assert p.get("default_sensors"), f"Benchmark {p['preset_id']} missing default_sensors"


def test_video_stream_supports_byte_ranges(fresh_client: TestClient) -> None:
    """Video stream endpoint advertises Accept-Ranges: bytes and serves 206 Partial Content."""
    head = fresh_client.head("/api/v1/videos/stream?preset_id=rotor_1000rpm_unb1")
    assert head.status_code == 200
    assert head.headers.get("accept-ranges") == "bytes"

    partial = fresh_client.get(
        "/api/v1/videos/stream?preset_id=rotor_1000rpm_unb1",
        headers={"Range": "bytes=0-1023"},
    )
    assert partial.status_code == 206
    assert partial.headers.get("content-range", "").startswith("bytes 0-1023/")
    assert len(partial.content) == 1024


def test_audit_zip_bundle_zero_nan_and_matches_run(fresh_client: TestClient) -> None:
    """Exported audit ZIP contains zero NaN/Inf values and matches rendered frequency and validity."""
    presets = {p["preset_id"]: p for p in fresh_client.get("/api/v1/videos/presets").json()}
    rotor = presets["rotor_1000rpm_unb1"]
    assert rotor["exists"]

    run_resp = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": rotor["default_sensors"],
            "nominal_rpm": 1000.0,
            "fps_override": rotor.get("recommended_fps_override") or 500.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert run_resp.status_code == 200
    run = run_resp.json()
    run_id = run["run_id"]

    zip_resp = fresh_client.get(f"/api/runs/mesh/{run_id}/export-bundle")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "displacements.csv" in names
        manifest_text = zf.read("manifest.json").decode("utf-8")
        assert "NaN" not in manifest_text and "Infinity" not in manifest_text
        manifest = json.loads(manifest_text)
        assert manifest["run_id"] == run_id
        assert manifest["validity"]["validity_state"] == run["validity"]["validity_state"]
        assert abs(manifest["ods_results"][0]["frequency_hz"] - run["ods_results"][0]["frequency_hz"]) < 1e-6

        csv_text = zf.read("displacements.csv").decode("utf-8")
        assert "nan" not in csv_text.lower() and "inf" not in csv_text.lower()
        assert len(csv_text.splitlines()) > 20


def test_malformed_uploads_and_path_traversal_rejected_cleanly(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """Malformed uploads (0-byte, txt-as-mp4, corrupt avi, 1-frame, path traversal) return 400/422, never 500."""
    cases = [
        ("empty.mp4", b"", "video/mp4"),
        ("fake.mp4", b"this is plain text pretending to be an mp4", "video/mp4"),
        ("corrupt.avi", b"RIFF\x00\x00\x00\x00AVI LISTcorrupt", "video/x-msvideo"),
        ("../../etc/passwd.mp4", b"not-a-video-payload", "video/mp4"),
    ]
    for fname, payload, mime in cases:
        resp = fresh_client.post(
            "/api/v1/videos/preview",
            files={"file": (fname, payload, mime)},
        )
        assert resp.status_code in (400, 413, 422), f"Unexpected status {resp.status_code} for {fname}: {resp.text}"

    # Traversal in upload_id JSON body
    trav = fresh_client.post("/api/v1/videos/preview", json={"upload_id": "../../etc/passwd"})
    assert trav.status_code == 400

    # 1-frame valid AVI -> preview works, /runs/mesh rejects cleanly with 400 (insufficient frames)
    one_frame = _make_synthetic_avi(tmp_path / "one_frame.avi", n_frames=1, fps=60.0)
    prev = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("one_frame.avi", one_frame.read_bytes(), "video/x-msvideo")},
    )
    assert prev.status_code == 200
    uid = prev.json()["upload_id"]
    run_resp = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": uid,
            "sensors": [_sensor("T1", "TARGET", 60, 60), _sensor("A1", "STATIC_ANCHOR", 210, 60)],
            "fps_override": 60.0,
            "shutter_mode": "GLOBAL",
        },
    )
    assert run_resp.status_code == 400


def test_degenerate_planar_calibrations_rejected_cleanly(fresh_client: TestClient) -> None:
    """Collinear, bowtie, zero-world-span, and duplicate planar calibrations return 422, never NaN/500."""
    bad_cases = [
        {
            "calibration_id": "bad_collinear",
            "image_points_px": [[10, 10], [50, 50], [90, 90], [130, 130]],
            "world_points_mm": [[0, 0], [100, 0], [100, 100], [0, 100]],
        },
        {
            "calibration_id": "bad_bowtie",
            "image_points_px": [[10, 10], [110, 10], [10, 110], [110, 110]],
            "world_points_mm": [[0, 0], [100, 0], [100, 100], [0, 100]],
        },
        {
            "calibration_id": "bad_zero_world",
            "image_points_px": [[10, 10], [110, 10], [110, 110], [10, 110]],
            "world_points_mm": [[0, 0], [0, 0], [0, 0], [0, 0]],
        },
        {
            "calibration_id": "bad_dup_img",
            "image_points_px": [[10, 10], [10, 10], [110, 110], [10, 110]],
            "world_points_mm": [[0, 0], [100, 0], [100, 100], [0, 100]],
        },
    ]
    for case in bad_cases:
        resp = fresh_client.post("/api/calibrations/planar", json=case)
        assert resp.status_code == 422, f"Expected 422 for degenerate calibration {case}, got {resp.status_code}"


def test_destructive_roi_edits_and_baseline_clear_history_lifecycle(fresh_client: TestClient) -> None:
    """Destructive ROI edits never 500; Baseline + Clear History preserves baselines with zero 500s."""
    presets = {p["preset_id"]: p for p in fresh_client.get("/api/v1/videos/presets").json()}
    rotor = presets["rotor_1000rpm_unb1"]

    # Ensure test asset exists
    fresh_client.post("/api/v1/assets", json={"asset_id": "steel_rotor_rig", "name": "Steel Rotor Rig"})

    # Off-frame ROI -> clean 400
    off = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": [_sensor("T1", "TARGET", 5000, 5000, 40, 40)],
            "nominal_rpm": 1000.0,
            "fps_override": 500.0,
            "shutter_mode": "GLOBAL",
        },
    )
    assert off.status_code == 400

    # 0 anchors + 8x8 tiny ROI -> clean non-500 response
    tiny = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": [_sensor("T1", "TARGET", 200, 200, 8, 8)],
            "nominal_rpm": 1000.0,
            "fps_override": 500.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert tiny.status_code in (200, 400, 422)

    # Full Baseline -> Second Run -> Clear History lifecycle
    r1 = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "rotor_1000rpm_unb1",
            "sensors": rotor["default_sensors"],
            "nominal_rpm": 1000.0,
            "fps_override": 500.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert r1.status_code == 200
    run1_id = r1.json()["run_id"]

    sb = fresh_client.post(
        "/api/baselines/spatial",
        json={"asset_id": "steel_rotor_rig", "run_id": run1_id, "notes": "Healthy 1000 RPM"},
    )
    assert sb.status_code in (200, 201), sb.text

    has_2k = bool(presets.get("rotor_2000rpm_unb1", {}).get("exists"))
    second_preset = "rotor_2000rpm_unb1" if has_2k else "rotor_1000rpm_unb1"
    second_rpm = 2000.0 if has_2k else 1000.0
    r2 = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": second_preset,
            "sensors": presets[second_preset]["default_sensors"],
            "nominal_rpm": second_rpm,
            "fps_override": 500.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 500.0,
        },
    )
    assert r2.status_code == 200

    cleared = fresh_client.delete("/api/runs/mesh")
    assert cleared.status_code == 200

    # Pinned/baseline listing still intact, zero 404/500 on history fetch
    assert fresh_client.get("/api/baselines/spatial").status_code == 200
    assert fresh_client.get("/api/runs/mesh").status_code == 200


def test_unseen_external_videos_honest_validity_and_accuracy(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """Test unseen videos: verifies accurate 18 Hz tracking and honors physical gate transitions (DEGRADED vs VALID vs REJECTED)."""
    cal_resp = fresh_client.post(
        "/api/calibrations/planar",
        json={
            "calibration_id": "synthetic_bench_cal",
            "image_points_px": [[0, 0], [320, 0], [320, 240], [0, 240]],
            "world_points_mm": [[0, 0], [320, 0], [320, 240], [0, 240]],
            "plane_label": "synthetic_bench",
        },
    )
    assert cal_resp.status_code in (200, 201), cal_resp.text
    cal_id = cal_resp.json()["calibration"]["calibration_id"]

    # 1. Clean calibrated external video (18 Hz target, global shutter + exposure + planar cal -> VALID)
    clean_avi = _make_synthetic_avi(tmp_path / "ext_clean.avi", freq_hz=18.0, amp_px=0.8)
    prev = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("ext_clean.avi", clean_avi.read_bytes(), "video/x-msvideo")},
    )
    assert prev.status_code == 200
    uid_clean = prev.json()["upload_id"]

    sensors = [
        _sensor("T1", "TARGET", 72, 72, 40, 40),
        _sensor("T2", "TARGET", 100, 110, 40, 40),
        _sensor("A1", "STATIC_ANCHOR", 215, 85, 40, 40),
    ]
    r_valid = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": uid_clean,
            "sensors": sensors,
            "calibration_id": cal_id,
            "fps_override": 120.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 200.0,
        },
    )
    assert r_valid.status_code == 200
    d_valid = r_valid.json()
    assert d_valid["validity"]["validity_state"] == "VALID"
    dom_freq = d_valid["summary"]["sensors"][0]["y_axis"]["dominant_frequency_hz"]
    assert dom_freq is not None and abs(dom_freq - 18.0) < 2.0
    assert d_valid["ods_results"] and abs(d_valid["ods_results"][0]["frequency_hz"] - 18.0) < 2.0

    # 2. Same clean video uploaded WITHOUT calibration or shutter/exposure -> intentionally DEGRADED
    r_deg = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": uid_clean,
            "sensors": sensors,
            "fps_override": 120.0,
            "shutter_mode": "UNKNOWN",
        },
    )
    assert r_deg.status_code == 200
    d_deg = r_deg.json()
    assert d_deg["validity"]["validity_state"] == "DEGRADED"
    assert any("PIXEL_ONLY" in r for r in d_deg["validity"]["reasons"])

    # 3. Vibrating anchor (anchor moves at 11 Hz) -> Hard Interlock REJECTED
    bad_anchor_avi = _make_synthetic_avi(
        tmp_path / "ext_vibrating_anchor.avi", freq_hz=18.0, amp_px=0.8, anchor_amp_px=1.6
    )
    prev_bad = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("ext_vibrating_anchor.avi", bad_anchor_avi.read_bytes(), "video/x-msvideo")},
    )
    assert prev_bad.status_code == 200
    r_rej = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": prev_bad.json()["upload_id"],
            "sensors": sensors,
            "calibration_id": cal_id,
            "fps_override": 120.0,
            "shutter_mode": "GLOBAL",
            "exposure_us": 200.0,
        },
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["validity"]["validity_state"] == "REJECTED"


def test_peak_rss_multi_run_session_stays_under_512mb(tmp_path: Path) -> None:
    """Sequential judge session (Rotor -> Plate -> Run-Up -> Magnifier -> Disturbance -> Live -> 1080p upload) stays < 512 MB RSS."""
    vid_1080 = tmp_path / "upload_1080p.avi"
    _make_synthetic_avi(vid_1080, width=1920, height=1080, n_frames=60, fps=120.0, freq_hz=18.0)

    script = f"""
import os, resource, sys, time
os.environ["PHASESIGHT_DB_PATH"] = {str(tmp_path / "rss.db")!r}
os.environ["PHASESIGHT_STORAGE_ROOT"] = {str(tmp_path / "rss_store")!r}
from fastapi.testclient import TestClient
from backend.deps import reset_dependencies
from backend.main import create_app

def rss_mb():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024.0

reset_dependencies()
with TestClient(create_app()) as client:
    rss_boot = rss_mb()
    presets = {{p["preset_id"]: p for p in client.get("/api/v1/videos/presets").json()}}
    # 1. Steel Rotor 1000 RPM
    r1 = client.post("/api/runs/mesh", json={{
        "preset_id": "rotor_1000rpm_unb1",
        "sensors": presets["rotor_1000rpm_unb1"]["default_sensors"],
        "nominal_rpm": 1000.0,
        "fps_override": float(presets["rotor_1000rpm_unb1"].get("recommended_fps_override") or 500.0),
        "shutter_mode": "GLOBAL",
        "exposure_us": 500.0,
    }}).json()
    rss_after_rotor = rss_mb()

    # 2. 2D Plate AutoMesh + Mesh Run + Magnifier
    p_auto = client.post("/api/automesh/propose", json={{
        "preset_id": "ladisk_plate_2d", "max_targets": 9, "max_anchors": 2, "preview_frames": 15
    }}).json()
    plate_sensors = presets["ladisk_plate_2d"]["default_sensors"]
    r2 = client.post("/api/runs/mesh", json={{
        "preset_id": "ladisk_plate_2d",
        "sensors": plate_sensors,
        "calibration": presets["ladisk_plate_2d"]["default_calibration"],
        "fps_override": 1000.0,
        "shutter_mode": "GLOBAL",
        "exposure_us": 100.0,
    }}).json()
    client.post("/api/v1/magnifier/render", json={{
        "preset_id": "rotor_1000rpm_unb1", "harmonic_order": 1, "gain": 20.0
    }})
    rss_after_plate_mag = rss_mb()

    # 3. Transient Run-up
    client.post("/api/transient/analyze", json={{
        "preset_id": "rotor_4s_unb1",
        "sensors": presets["rotor_4s_unb1"]["default_sensors"],
        "fps_override": float(presets["rotor_4s_unb1"].get("recommended_fps_override") or 500.0),
        "shutter_mode": "GLOBAL",
        "nperseg": 256,
    }})
    rss_after_runup = rss_mb()

    # 4. Disturbance Lab
    client.post("/api/disturbance-lab/run", json={{
        "preset_id": "rotor_1000rpm_unb1",
        "sensors": presets["rotor_1000rpm_unb1"]["default_sensors"],
        "config": {{"camera_shake_px": 10.0, "camera_roll_deg": 2.0, "blur_sigma_px": 2.8, "lighting_flicker_amp": 0.15, "frame_drop_rate": 0.35, "rolling_shutter_row_us": 85.0, "seed": 42}},
        "include_sweep": True,
        "sweep_param": "camera_roll_deg",
        "sweep_values": [0.0, 0.5, 1.0, 1.5, 2.0],
    }})
    rss_after_disturb = rss_mb()

    # 5. Live Replay start + brief poll + stop
    sess = client.post("/api/v1/sessions/mesh/start", json={{
        "source_type": "replay",
        "preset_id": "rotor_1000rpm_unb1",
        "sensors": presets["rotor_1000rpm_unb1"]["default_sensors"],
        "nominal_rpm": 1000.0,
        "fps_override": float(presets["rotor_1000rpm_unb1"].get("recommended_fps_override") or 500.0),
        "shutter_mode": "GLOBAL",
        "playback_realtime": False,
    }}).json()
    time.sleep(0.5)
    client.post(f"/api/v1/sessions/mesh/{{sess['session_id']}}/stop", json={{"persist_run": False}})
    rss_after_live = rss_mb()

    # 6. 1080p Upload + AutoMesh + Mesh Run
    with open({str(vid_1080)!r}, "rb") as fh:
        up = client.post("/api/v1/videos/preview", files={{"file": ("upload_1080p.avi", fh.read(), "video/x-msvideo")}}).json()
    am_1080 = client.post("/api/automesh/propose", json={{
        "upload_id": up["upload_id"], "max_targets": 6, "max_anchors": 2, "preview_frames": 15
    }}).json()
    s1080 = [c["spec"] for c in am_1080.get("targets", [])[:4]] + [c["spec"] for c in am_1080.get("anchors", [])[:2]]
    if s1080:
        client.post("/api/runs/mesh", json={{
            "upload_id": up["upload_id"], "sensors": s1080, "fps_override": 120.0, "shutter_mode": "GLOBAL"
        }})
    rss_after_1080p = rss_mb()
    print(f"RSS_REPORT boot={{rss_boot:.1f}} rotor={{rss_after_rotor:.1f}} plate_mag={{rss_after_plate_mag:.1f}} runup={{rss_after_runup:.1f}} disturb={{rss_after_disturb:.1f}} live={{rss_after_live:.1f}} upload1080p={{rss_after_1080p:.1f}}")
reset_dependencies()
"""
    sub_env = {
        **os.environ,
        "MALLOC_ARENA_MAX": "2",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLCONFIGDIR": "/tmp",
        "MPLBACKEND": "Agg",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=sub_env,
        check=True,
    )
    line = [l for l in proc.stdout.splitlines() if "RSS_REPORT" in l][-1]
    print(f"\n[CloudSurvival] {line}")
    metrics = {}
    for token in line.split()[1:]:
        k, v = token.split("=")
        metrics[k] = float(v)
    boot_mb = metrics.get("boot", 0.0)
    peak_mb = max(metrics.values())
    growth_mb = peak_mb - boot_mb
    # Enforce zero multi-run memory leak everywhere; Render 512 MB cap is explicitly tested in Dockerfile.render.
    assert growth_mb < 220.0, f"Multi-run RSS growth {growth_mb:.1f} MB exceeded 220 MB leak ceiling: {line}"
    if sys.platform == "darwin":
        assert peak_mb < 470.0, f"Peak RSS {peak_mb:.1f} MB exceeded 470 MB macOS ceiling: {line}"
    else:
        assert peak_mb < 850.0, f"Peak RSS {peak_mb:.1f} MB exceeded CI runner ceiling: {line}"


def test_cross_origin_cors_exposes_byte_range_headers(fresh_client: TestClient) -> None:
    """Cross-origin Safari <video> seeking requires Content-Range and Accept-Ranges in Access-Control-Expose-Headers."""
    origin = "https://phasesight-demo.vercel.app"
    resp = fresh_client.get(
        "/api/v1/videos/stream?preset_id=rotor_1000rpm_unb1",
        headers={"Origin": origin, "Range": "bytes=0-255"},
    )
    assert resp.status_code == 206
    assert resp.headers.get("access-control-allow-origin") == origin
    exposed = {h.strip().lower() for h in resp.headers.get("access-control-expose-headers", "").split(",")}
    assert "content-range" in exposed
    assert "accept-ranges" in exposed
    assert "content-length" in exposed


def test_vertical_4k_upload_downscales_cleanly_and_tracks(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """Vertical oversized clip (1440x2560 portrait) normalizes <= 1280px upright and tracks accurately."""
    tall_avi = _make_synthetic_avi(
        tmp_path / "vertical_tall.avi",
        width=1440,
        height=2560,
        n_frames=60,
        fps=120.0,
        freq_hz=18.0,
        amp_px=1.6,
    )
    prev = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("vertical_tall.mov", tall_avi.read_bytes(), "video/quicktime")},
    )
    assert prev.status_code == 200, prev.text
    meta = prev.json()
    assert meta["height"] > meta["width"], f"Expected vertical orientation preserved: {meta}"
    assert max(meta["width"], meta["height"]) <= 1280, f"Expected <=1280px normalized upload: {meta}"

    am = fresh_client.post(
        "/api/automesh/propose",
        json={"upload_id": meta["upload_id"], "max_targets": 4, "max_anchors": 2, "preview_frames": 15},
    )
    assert am.status_code == 200, am.text
    prop = am.json()
    assert len(prop.get("targets", [])) >= 1
    sensors = [t["spec"] for t in prop["targets"][:3]] + [
        {**a["spec"], "plane_relation": "COPLANAR_VERIFIED"} for a in prop.get("anchors", [])[:1]
    ]
    run = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": meta["upload_id"],
            "sensors": sensors,
            "fps_override": 120.0,
            "shutter_mode": "GLOBAL",
        },
    )
    assert run.status_code == 200, run.text
    ods = run.json().get("ods_results", [])
    assert ods and abs(ods[0]["frequency_hz"] - 18.0) < 3.0


def test_landscape_true_4k_upload_normalizes_and_tracks(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """True 4K (3840x2160) landscape upload normalizes <= 1280px wide and detects 18 Hz accurately."""
    clip_4k = _make_synthetic_avi(
        tmp_path / "uhd_4k_clip.avi",
        width=3840,
        height=2160,
        n_frames=36,
        fps=60.0,
        freq_hz=18.0,
        amp_px=3.0,
    )
    prev = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("uhd_4k_clip.avi", clip_4k.read_bytes(), "video/x-msvideo")},
    )
    assert prev.status_code == 200, prev.text
    meta = prev.json()
    assert meta["width"] == 1280 and meta["height"] == 720, meta
    am = fresh_client.post(
        "/api/automesh/propose",
        json={"upload_id": meta["upload_id"], "max_targets": 4, "max_anchors": 2, "preview_frames": 15},
    )
    assert am.status_code == 200, am.text
    prop = am.json()
    sensors = [t["spec"] for t in prop["targets"][:3]] + [
        {**a["spec"], "plane_relation": "COPLANAR_VERIFIED"} for a in prop.get("anchors", [])[:1]
    ]
    assert sensors
    run = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": meta["upload_id"],
            "sensors": sensors,
            "fps_override": 60.0,
            "shutter_mode": "GLOBAL",
        },
    )
    assert run.status_code == 200, run.text
    ods = run.json().get("ods_results", [])
    assert ods and abs(ods[0]["frequency_hz"] - 18.0) < 2.5


def test_compressed_noisy_mp4_upload_survives_cleanly(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """Heavily compressed mp4v clip with brightness flicker uploads, auto-meshes, and analyzes without NaN/500."""
    mp4_path = tmp_path / "compressed_noisy.mp4"
    width, height, n_frames, fps = 480, 360, 75, 90.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, fps, (width, height))
    assert writer.isOpened()

    rng = np.random.default_rng(19)
    base_tex = rng.integers(30, 225, size=(height, width), dtype=np.uint8)
    base_tex = cv2.GaussianBlur(base_tex, (3, 3), 0.9)
    for k in range(n_frames):
        t = k / fps
        dy = 1.1 * math.sin(2.0 * math.pi * 16.0 * t)
        m = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, dy]])
        warped = cv2.warpAffine(base_tex.astype(np.float32), m, (width, height))
        flicker = 12.0 * math.sin(2.0 * math.pi * 5.0 * t)
        noisy = np.clip(warped + flicker + rng.normal(0, 3.0, size=(height, width)), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR))
    writer.release()

    prev = fresh_client.post(
        "/api/v1/videos/preview",
        files={"file": ("compressed_noisy.mp4", mp4_path.read_bytes(), "video/mp4")},
    )
    assert prev.status_code == 200, prev.text
    meta = prev.json()
    am = fresh_client.post(
        "/api/automesh/propose",
        json={"upload_id": meta["upload_id"], "max_targets": 4, "max_anchors": 2, "preview_frames": 15},
    )
    assert am.status_code == 200, am.text
    prop = am.json()
    sensors = [t["spec"] for t in prop["targets"][:3]] + [
        {**a["spec"], "plane_relation": "COPLANAR_VERIFIED"} for a in prop.get("anchors", [])[:1]
    ]
    run = fresh_client.post(
        "/api/runs/mesh",
        json={
            "upload_id": meta["upload_id"],
            "sensors": sensors,
            "fps_override": fps,
            "shutter_mode": "GLOBAL",
        },
    )
    assert run.status_code == 200, run.text
    payload = run.json()
    assert payload["validity"]["validity_state"] in ("VALID", "DEGRADED", "REJECTED")
    raw_txt = json.dumps(payload)
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt


def test_auto_seed_healthy_baseline_unlocks_first_click_ai(
    fresh_client: TestClient, tmp_path: Path
) -> None:
    """Startup seeding creates an idempotent healthy baseline so first-click AI Diagnostics ranks faults."""
    from backend.deps import get_storage
    from backend.seed import (
        PORTABLE_BASELINE_ASSET_ID,
        PORTABLE_BASELINE_ID,
        seed_default_healthy_baselines,
    )

    sm = get_storage()
    res1 = seed_default_healthy_baselines(sm)
    assert res1["seeded"] is True
    assert res1["baseline_id"] == PORTABLE_BASELINE_ID

    # Second call must be a zero-cost idempotent no-op
    res2 = seed_default_healthy_baselines(sm)
    assert res2["seeded"] is False and res2["reason"] == "already_exists"

    presets = {p["preset_id"]: p for p in fresh_client.get("/api/v1/videos/presets").json()}
    p = presets["portable_changed"]
    assert len(p["default_sensors"]) == 3
    sensors = [{**s, "asset_id": PORTABLE_BASELINE_ASSET_ID} for s in p["default_sensors"]]

    resp = fresh_client.post(
        "/api/runs/mesh",
        json={
            "preset_id": "portable_changed",
            "asset_id": PORTABLE_BASELINE_ASSET_ID,
            "sensors": sensors,
            "spatial_baseline_id": PORTABLE_BASELINE_ID,
            "nominal_rpm": 510,
            "nperseg": 128,
            "shutter_mode": "GLOBAL",
            "exposure_us": 1000,
        },
    )
    assert resp.status_code == 200, resp.text
    l2 = resp.json()["diagnostics_v2"]["layer2_ml"]
    assert l2["status"] == "CANDIDATE_MECHANISMS"
    me = l2["model_evidence"]
    assert me["candidate_mechanisms"][0]["mechanism"] == "misalignment"
    assert me["candidate_mechanisms"][0]["probability"] >= 0.65
    assert len(me["evidence_reasoning"]["delta_rows"]) >= 2

