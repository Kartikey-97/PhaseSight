"""Tests for AI-guided band-selective motion magnification & Nyquist/stabilization guards."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Generator

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from backend.deps import get_manager, get_storage
from backend.main import app
from backend.manager import MonitoringManager
from phasesight.magnifier import magnify_motion_frames, magnify_video_roi
from phasesight.storage import StorageManager
from phasesight.tracker import ROI


def _make_textured_patch(height: int, width: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 48.0, size=(height, width)).astype(np.float32)
    # Realistic camera texture (band-limited speckle, free of Nyquist pixel checkerboard)
    smooth = cv2.GaussianBlur(base, (0, 0), sigmaX=1.8) + 128.0
    ys, xs = np.mgrid[0:height, 0:width]
    smooth += 28.0 * np.sin(2.0 * np.pi * xs / 24.0) * np.cos(2.0 * np.pi * ys / 24.0)
    gray = np.clip(smooth, 10.0, 245.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _fft_shift_bgr(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Exact sub-pixel Fourier shift on uint8 BGR frame."""
    h, w = img.shape[:2]
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    phase = np.exp(-2j * np.pi * (kx * dx + ky * dy))
    out = np.empty_like(img)
    for ch in range(3):
        f = np.fft.fft2(img[:, :, ch].astype(np.float64))
        shifted = np.fft.ifft2(f * phase).real
        out[:, :, ch] = np.clip(shifted, 0.0, 255.0).astype(np.uint8)
    return out


def test_magnifier_portable_video_runtime_and_valid_animated_webp():
    """Verify < 2.5s CPU runtime on data/portable/changed.mp4 and valid animated WebP bytes."""
    v_path = Path("data/portable/changed.mp4")
    if not v_path.is_file():
        pytest.skip("data/portable/changed.mp4 missing")

    t0 = time.perf_counter()
    res = magnify_video_roi(
        v_path,
        target_roi=ROI(360, 110, 160, 160),
        anchor_roi=ROI(60, 100, 160, 160),
        target_freq_hz=17.0,
        harmonic_order=2,
        fps_override=60.0,
        gain=20.0,
        max_frames=120,
    )
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 2.5
    assert res.mime_type == "image/webp"
    assert res.media_data_url.startswith("data:image/webp;base64,")
    assert res.stabilized is True
    assert res.frames_rendered >= 20
    assert "quarantined" in res.quarantine_note.lower()

    decoded = base64.b64decode(res.media_data_url.split(",", 1)[1])
    assert decoded[:4] == b"RIFF"
    with Image.open(io.BytesIO(decoded)) as im:
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 0) == res.frames_rendered


def test_magnifier_nyquist_guard_rejects_above_043_fps():
    """Verify safe rejection when harmonic_order * f1 exceeds 0.43 * fps."""
    with pytest.raises(ValueError, match="0.43 \\* FPS"):
        magnify_video_roi(
            Path("data/portable/changed.mp4"),
            target_roi=ROI(360, 110, 160, 160),
            anchor_roi=ROI(60, 100, 160, 160),
            target_freq_hz=34.0,  # 4X of 8.5 Hz exceeds 0.43 * 60 = 25.8 Hz
            harmonic_order=4,
            fps_override=60.0,
            gain=20.0,
            max_frames=90,
        )


def test_magnifier_anchor_stabilization_cancels_pure_camera_shake():
    """Verify pure camera shake with zero true relative target motion stays quiet on both panes."""
    base_frame = _make_textured_patch(240, 480, seed=7)
    fps = 60.0
    n_frames = 90
    t = np.arange(n_frames, dtype=np.float64) / fps
    # Pure global camera shake at 8.5 Hz affecting BOTH anchor and target identically
    shake_x = 0.85 * np.sin(2.0 * np.pi * 8.5 * t)
    shake_y = -0.55 * np.sin(2.0 * np.pi * 8.5 * t)

    frames = [_fft_shift_bgr(base_frame, float(shake_x[i]), float(shake_y[i])) for i in range(n_frames)]
    tgt_roi = ROI(270, 40, 140, 140)
    anc_roi = ROI(40, 40, 140, 140)

    res_stab = magnify_motion_frames(
        frames,
        tgt_roi,
        anc_roi,
        fps=fps,
        target_freq_hz=8.5,
        harmonic_order=1,
        gain=25.0,
        max_output_frames=30,
    )
    res_unstab = magnify_motion_frames(
        frames,
        tgt_roi,
        None,
        fps=fps,
        target_freq_hz=8.5,
        harmonic_order=1,
        gain=25.0,
        max_output_frames=30,
    )

    res_stab_zero = magnify_motion_frames(
        frames,
        tgt_roi,
        anc_roi,
        fps=fps,
        target_freq_hz=8.5,
        harmonic_order=1,
        gain=0.01,
        max_output_frames=30,
    )

    def _measure_pane_metrics(webp_bytes: bytes) -> tuple[float, float]:
        diffs = []
        right_seq = []
        with Image.open(io.BytesIO(webp_bytes)) as im:
            for idx in range(im.n_frames):
                im.seek(idx)
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                _h, w, _ = arr.shape
                mid = w // 2
                # Interior crops strictly inside both imagery panes (avoiding borders & header)
                left = arr[38:-12, 12 : mid - 14]
                right = arr[38:-12, w - left.shape[1] - 12 : w - 12]
                if left.shape == right.shape:
                    diffs.append(float(np.sqrt(np.mean((left - right) ** 2))))
                    right_seq.append(right)
        stack = np.stack(right_seq, axis=0)
        temporal_std = float(np.sqrt(np.mean(np.var(stack, axis=0))))
        return float(np.mean(diffs)), temporal_std

    stab_zero_lr, stab_zero_t = _measure_pane_metrics(res_stab_zero.webp_bytes)
    stab_lr, stab_t = _measure_pane_metrics(res_stab.webp_bytes)
    unstab_lr, unstab_t = _measure_pane_metrics(res_unstab.webp_bytes)

    assert res_stab.stabilized is True
    assert stab_lr < unstab_lr * 0.30
    assert abs(stab_lr - stab_zero_lr) < 2.5
    assert stab_t < unstab_t * 0.20
    assert abs(stab_t - stab_zero_t) < 3.0


@pytest.fixture
def api_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI client for magnifier & 1-click demo endpoints."""
    temp_storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    temp_manager = MonitoringManager(uploads_dir=tmp_path / "uploads")

    app.dependency_overrides[get_storage] = lambda: temp_storage
    app.dependency_overrides[get_manager] = lambda: temp_manager

    with TestClient(app) as test_client:
        yield test_client

    temp_manager.shutdown()
    temp_storage.close()
    app.dependency_overrides.clear()


def test_api_analyze_demo_preset_misalignment_and_magnify_2x(api_client: TestClient):
    """End-to-end Case 1 backend test: 1-click misalignment analysis + 2X WebP magnification + 4X Nyquist 422."""
    if not (Path("data/portable/baseline.mp4").is_file() and Path("data/portable/changed.mp4").is_file()):
        pytest.skip("data/portable videos missing")

    resp = api_client.post(
        "/api/v1/runs/analyze-demo-preset",
        json={"preset_id": "misalignment_fault"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["demo_preset_id"] == "misalignment_fault"
    assert payload["recommended_harmonic_order"] == 2
    diag = payload["diagnostic"]
    assert diag["status"] == "CANDIDATE_MECHANISMS"
    cands = diag["model_evidence"]["candidate_mechanisms"]
    assert len(cands) >= 1
    assert cands[0]["mechanism"] == "misalignment"

    mag_resp = api_client.post(
        "/api/v1/diagnostics/magnify",
        json={"run_id": payload["run_id"], "harmonic_order": 2, "gain": 20.0},
    )
    assert mag_resp.status_code == 200
    mag = mag_resp.json()
    assert mag["mime_type"] == "image/webp"
    assert mag["media_data_url"].startswith("data:image/webp;base64,")
    assert mag["harmonic_order"] == 2
    assert mag["stabilized"] is True

    # 4X of 8.5 Hz = 34.0 Hz exceeds 0.43 * 60 = 25.8 Hz -> HTTP 422
    nyq_resp = api_client.post(
        "/api/v1/diagnostics/magnify",
        json={"run_id": payload["run_id"], "harmonic_order": 4, "gain": 20.0},
    )
    assert nyq_resp.status_code == 422
    assert "0.43" in nyq_resp.json()["detail"]


def test_api_analyze_demo_preset_camera_shake_refusal(api_client: TestClient):
    """End-to-end Case 2 backend test: camera shake clip triggers physics gate refusal."""
    if not (Path("data/portable/baseline.mp4").is_file() and Path("data/portable/camera_only.mp4").is_file()):
        pytest.skip("data/portable videos missing")

    resp = api_client.post(
        "/api/v1/runs/analyze-demo-preset",
        json={"preset_id": "camera_shake_refusal"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    diag = payload["diagnostic"]
    assert diag["status"] == "MEASUREMENT_REJECTED"
    assert diag["physical_evidence"]["anchor_status"] == "CONTAMINATED"
    assert diag["model_evidence"]["candidate_mechanisms"] == []


def test_api_magnify_preset_and_nyquist_guard(api_client: TestClient):
    """Verify /api/v1/diagnostics/magnify-preset returns WebP for 2X and rejects 4X cleanly."""
    if not Path("data/portable/changed.mp4").is_file():
        pytest.skip("data/portable/changed.mp4 missing")

    ok_resp = api_client.post(
        "/api/v1/diagnostics/magnify-preset",
        json={"preset_id": "portable_changed", "harmonic_order": 2, "gain": 20.0},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["media_data_url"].startswith("data:image/webp;base64,")

    bad_resp = api_client.post(
        "/api/v1/diagnostics/magnify-preset",
        json={"preset_id": "portable_changed", "harmonic_order": 4, "gain": 20.0},
    )
    assert bad_resp.status_code == 422


def test_hosted_demo_mode_caps_magnifier_and_reports_health(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Verify PHASESIGHT_HOSTED_DEMO=true caps magnification memory bounds and reports in /health."""
    monkeypatch.setenv("PHASESIGHT_HOSTED_DEMO", "true")
    h_resp = api_client.get("/api/v1/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["hosted_demo_mode"] is True

    v_path = Path("data/portable/changed.mp4")
    if v_path.is_file():
        res = magnify_video_roi(
            v_path,
            target_roi=ROI(360, 110, 160, 160),
            anchor_roi=ROI(60, 100, 160, 160),
            target_freq_hz=17.0,
            harmonic_order=2,
            fps_override=60.0,
            gain=20.0,
            max_frames=180,
            max_dim=224,
        )
        assert res.frames_rendered <= 36
        assert res.mime_type == "image/webp"


def test_api_magnifier_direct_target_freq_and_video_stream_range(api_client: TestClient):
    """Verify direct target_freq_hz works without RPM and /videos/stream supports Byte-Range requests."""
    if not Path("data/portable/changed.mp4").is_file():
        pytest.skip("data/portable/changed.mp4 missing")

    # Direct frequency magnification via /api/v1/diagnostics/magnify-preset without RPM
    r_preset = api_client.post(
        "/api/v1/diagnostics/magnify-preset",
        json={
            "preset_id": "portable_changed",
            "harmonic_order": 0,
            "target_freq_hz": 17.0,
            "gain": 20.0,
        },
    )
    assert r_preset.status_code == 200, r_preset.text
    p_json = r_preset.json()
    assert p_json["harmonic_order"] == 0
    assert abs(float(p_json["target_freq_hz"]) - 17.0) < 1e-6
    assert p_json["media_data_url"].startswith("data:image/webp;base64,")

    # Unified /api/v1/magnifier/render alias (supporting direct Hz & order alias)
    r_alias = api_client.post(
        "/api/v1/magnifier/render",
        json={
            "preset_id": "portable_changed",
            "target_freq_hz": 17.0,
            "gain": 15.0,
        },
    )
    assert r_alias.status_code == 200, r_alias.text
    assert r_alias.json()["media_data_url"].startswith("data:image/webp;base64,")

    # Stream endpoint supports GET, HEAD, and Byte-Range 206 responses
    r_head = api_client.head("/api/v1/videos/stream", params={"preset_id": "portable_changed"})
    assert r_head.status_code == 200
    assert r_head.headers.get("accept-ranges") == "bytes"
    assert int(r_head.headers.get("content-length", "0")) > 1000

    r_range = api_client.get(
        "/api/v1/videos/stream",
        params={"preset_id": "portable_changed"},
        headers={"Range": "bytes=0-1023"},
    )
    assert r_range.status_code == 206
    assert r_range.headers.get("content-range", "").startswith("bytes 0-1023/")
    assert len(r_range.content) == 1024
