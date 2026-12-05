"""Unit tests for PhaseSight V2 structure-tensor selector and fixed-reference DIC trackers."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

from phasesight.synthetic import generate_directional_edge_scene, generate_occlusion_scene
from phasesight.virtual_sensors import (
    TEXTURE_DIRECTIONAL_1D,
    TEXTURE_ICGN_2D,
    TEXTURE_REJECTED_LOW_TEXTURE,
    TEXTURE_REJECTED_SATURATED,
    UNOBSERVABLE_APERTURE,
    Directional1DDICTracker,
    ICGNDICTracker,
    PyrLKTemplateTracker,
    UpsampledZNCCTemplateTracker,
    VirtualSensorMeshTracker,
    score_patch_texture,
)


def _make_textured_frame(height: int = 240, width: int = 240, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(127.0, 48.0, (height, width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    return np.clip(base, 10.0, 245.0).astype(np.float32)


def test_score_patch_texture_regimes():
    """Structure tensor classifies 2D texture, 1D edge, low texture, and saturation."""
    rng = np.random.default_rng(7)

    tex_2d = _make_textured_frame(96, 96, seed=7)[20:61, 20:61]
    s_2d = score_patch_texture(tex_2d)
    assert s_2d.classification == TEXTURE_ICGN_2D
    assert s_2d.dof_mode == "2D_FULL"
    assert s_2d.lambda_2 >= s_2d.tau_2d
    assert s_2d.kappa <= 10.0
    assert s_2d.unobservable_axis_reason is None

    # Oblique 1D sinusoidal grating at 35 deg
    yy, xx = np.mgrid[0:41, 0:41].astype(np.float32)
    theta = math.radians(35.0)
    proj = xx * math.cos(theta) + yy * math.sin(theta)
    edge_1d = 127.0 + 60.0 * np.sin((2.0 * math.pi / 16.0) * proj)
    s_1d = score_patch_texture(edge_1d)
    assert s_1d.classification == TEXTURE_DIRECTIONAL_1D
    assert s_1d.dof_mode == "1D_DIRECTIONAL"
    assert s_1d.kappa > 10.0
    assert s_1d.e1 is not None
    assert abs(abs(s_1d.e1[0] * math.cos(theta) + s_1d.e1[1] * math.sin(theta)) - 1.0) < 0.02
    assert s_1d.unobservable_axis_reason == UNOBSERVABLE_APERTURE

    # Flat and sigma_I=2 pure white noise must both reject as low texture
    flat = np.full((31, 31), 128.0, dtype=np.float32)
    s_flat = score_patch_texture(flat)
    assert s_flat.classification == TEXTURE_REJECTED_LOW_TEXTURE
    assert s_flat.dof_mode == "REJECTED"

    pure_noise = 127.0 + rng.normal(0.0, 2.0, (31, 31)).astype(np.float32)
    s_noise = score_patch_texture(pure_noise)
    assert s_noise.classification == TEXTURE_REJECTED_LOW_TEXTURE
    assert s_noise.dof_mode == "REJECTED"

    # >10% saturated pixels must reject as saturated
    sat = tex_2d.copy()
    sat[:10, :] = 255.0  # ~24% of 41x41 rows
    s_sat = score_patch_texture(sat)
    assert s_sat.classification == TEXTURE_REJECTED_SATURATED
    assert s_sat.dof_mode == "REJECTED"
    assert s_sat.saturation_fraction > 0.10


@pytest.mark.parametrize("amplitude_px", [0.02, 0.1, 0.5, 2.0])
def test_icgn_2d_subpixel_accuracy_across_amplitudes(amplitude_px: float):
    """IC-GN 2D DIC achieves RMSE <= 0.015 px across A in {0.02, 0.1, 0.5, 2.0} px at SNR >= 35 dB."""
    base = _make_textured_frame(200, 200, seed=42)
    bbox = (70, 70, 41, 41)
    tracker = ICGNDICTracker(base, bbox)

    rng = np.random.default_rng(100 + int(amplitude_px * 100))
    # Patch std ~ 15; sigma=0.15 yields SNR ~ 40 dB (>= 35 dB)
    noise_sigma = 0.15
    errs_x: list[float] = []
    errs_y: list[float] = []

    n_frames = 40
    for k in range(n_frames):
        dx_true = amplitude_px * math.sin(2.0 * math.pi * k / 20.0)
        dy_true = 0.6 * amplitude_px * math.cos(2.0 * math.pi * k / 20.0)
        warped = ndi.shift(
            base,
            (dy_true, dx_true),
            order=3,
            mode="reflect",
            prefilter=True,
        )
        noisy = warped + rng.normal(0.0, noise_sigma, warped.shape).astype(np.float32)
        sample = tracker.track(noisy)
        assert sample.valid is True
        assert sample.zncc >= 0.90
        errs_x.append(sample.dx_px - dx_true)
        errs_y.append(sample.dy_px - dy_true)

    rmse_x = float(np.sqrt(np.mean(np.square(errs_x))))
    rmse_y = float(np.sqrt(np.mean(np.square(errs_y))))
    assert rmse_x <= 0.015
    assert rmse_y <= 0.015


def test_icgn_2d_zero_drift_1000_frames_stationary_noise():
    """1,000-frame stationary Gaussian noise (sigma_I=2) shows zero cumulative drift <= 0.05 px."""
    base = _make_textured_frame(160, 160, seed=5)
    bbox = (55, 55, 41, 41)
    tracker = ICGNDICTracker(base, bbox)
    rng = np.random.default_rng(2026)

    dx_series = np.empty(1000, dtype=np.float64)
    dy_series = np.empty(1000, dtype=np.float64)
    for k in range(1000):
        noisy = np.clip(
            base + rng.normal(0.0, 2.0, base.shape).astype(np.float32),
            0.0,
            255.0,
        )
        sample = tracker.track(noisy)
        assert sample.valid is True
        dx_series[k] = sample.dx_px
        dy_series[k] = sample.dy_px

    # Check both end-to-end window drift and max excursion remain <= 0.05 px
    drift_x = abs(float(np.mean(dx_series[-100:])) - float(np.mean(dx_series[:100])))
    drift_y = abs(float(np.mean(dy_series[-100:])) - float(np.mean(dy_series[:100])))
    assert drift_x <= 0.05
    assert drift_y <= 0.05
    assert float(np.max(np.abs(dx_series))) <= 0.05
    assert float(np.max(np.abs(dy_series))) <= 0.05


def test_directional_1d_edge_aperture_tracking():
    """1D oblique edge auto-selects DIRECTIONAL_1D, tracks normal <= 0.02 px, flags tangent."""
    scene = generate_directional_edge_scene(
        edge_angle_deg=30.0,
        normal_amplitude_px=0.6,
        tangent_amplitude_px=1.2,
        noise_sigma=0.25,
        duration_s=1.0,
    )
    mesh = VirtualSensorMeshTracker(scene.frames[0], [scene.sensor])
    assert mesh.sensors[0].dof_mode == "1D_DIRECTIONAL"
    assert mesh.texture_scores[0].classification == TEXTURE_DIRECTIONAL_1D
    assert mesh.sensors[0].valid_axis_unit is not None

    nx, ny = scene.normal_unit
    proj_errs: list[float] = []
    for k in range(len(scene.frames)):
        res = mesh.process_frame(scene.frames[k], float(scene.timestamps_s[k]))
        dx, dy, zncc, valid = res[0]
        assert valid is True
        assert zncc >= 0.90
        # Normal projection is sign-invariant w.r.t. e1 orientation since dx,dy = s*e1
        measured_normal = dx * nx + dy * ny
        proj_errs.append(measured_normal - float(scene.expected_normal_disp_px[k]))

    ts = mesh.to_timeseries()
    assert ts.unobservable_axis_reasons[0] == UNOBSERVABLE_APERTURE
    normal_rmse = float(np.sqrt(np.mean(np.square(proj_errs))))
    assert normal_rmse <= 0.02

    # Direct Directional1DDICTracker check
    d1 = Directional1DDICTracker(scene.frames[0], scene.sensor.bbox_xywh, scene.normal_unit)
    s_direct = d1.track(scene.frames[15])
    assert s_direct.valid is True
    assert s_direct.unobservable_axis_reason == UNOBSERVABLE_APERTURE
    assert abs(s_direct.scalar_disp_px - float(scene.expected_normal_disp_px[15])) <= 0.02


def test_icgn_and_mesh_occlusion_flagging_and_recovery():
    """10-frame occlusion bar sets valid=False and NaN during occlusion, then recovers cleanly."""
    scene = generate_occlusion_scene(
        duration_s=1.5,
        occlusion_sensor_idx=0,
        occlusion_frame_range=(40, 50),
    )
    mesh = VirtualSensorMeshTracker(scene.frames[0], scene.sensors)

    for k in range(len(scene.frames)):
        mesh.process_frame(scene.frames[k], float(scene.timestamps_s[k]))

    ts = mesh.to_timeseries()
    # Sensor 0 occluded in frames [40, 50)
    assert np.all(ts.valid_mask[0, :40])
    assert not np.any(ts.valid_mask[0, 40:50])
    assert np.all(np.isnan(ts.raw_px[0, 40:50, :]))
    assert np.all(ts.zncc[0, 40:50] < 0.85)
    assert np.all(ts.valid_mask[0, 50:])

    # Post-occlusion frames recover clean ground truth
    post_err = ts.raw_px[0, 50:, 0] - scene.ground_truth_px[0, 50:, 0]
    assert float(np.sqrt(np.mean(np.square(post_err)))) <= 0.015

    # Unoccluded sensors 1..3 remain 100% valid through frames 40..50
    assert np.all(ts.valid_mask[1:, :])


def test_optional_upsampled_zncc_and_pyrlk_modes():
    """UPSAMPLED_ZNCC and PYRLK modes track sub-pixel shifts against fixed T0."""
    base = _make_textured_frame(180, 180, seed=77)
    bbox = (65, 65, 41, 41)

    zncc_tr = UpsampledZNCCTemplateTracker(base, bbox)
    pyrlk_tr = PyrLKTemplateTracker(base, bbox)

    dx_true, dy_true = 0.65, -0.45
    shifted = cv2.warpAffine(
        base,
        np.float32([[1.0, 0.0, dx_true], [0.0, 1.0, dy_true]]),
        (base.shape[1], base.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )

    s_zncc = zncc_tr.track(shifted)
    assert s_zncc.valid is True
    assert s_zncc.zncc >= 0.85
    assert abs(s_zncc.dx_px - dx_true) <= 0.03
    assert abs(s_zncc.dy_px - dy_true) <= 0.03

    s_lk = pyrlk_tr.track(shifted)
    assert s_lk.valid is True
    assert s_lk.zncc >= 0.85
    assert abs(s_lk.dx_px - dx_true) <= 0.08
    assert abs(s_lk.dy_px - dy_true) <= 0.08

    # Occluded frame rejects cleanly in both modes
    occluded = shifted.copy()
    occluded[bbox[1] : bbox[1] + bbox[3], bbox[0] : bbox[0] + bbox[2]] = 250.0
    assert zncc_tr.track(occluded).valid is False
    assert math.isnan(zncc_tr.track(occluded).dx_px)
    assert pyrlk_tr.track(occluded).valid is False
    assert math.isnan(pyrlk_tr.track(occluded).dx_px)


def test_directional_1d_vertical_edge_video_routes_to_y_axis(tmp_path):
    """Vertical-normal (e1 ~ [0, +/-1]) 1D_DIRECTIONAL edge in analyse_video_mesh reports full y_axis RMS."""
    from phasesight.video import analyse_video_mesh

    scene = generate_directional_edge_scene(
        edge_angle_deg=90.0,
        normal_amplitude_px=0.6,
        tangent_amplitude_px=0.0,
        frequency_hz=8.5,
        fps=60.0,
        noise_sigma=0.2,
        duration_s=2.0,
    )
    h, w = scene.frames[0].shape[:2]
    mp4 = tmp_path / "vert_1d.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (w, h))
    for fr in scene.frames:
        u8 = np.clip(fr, 0, 255).astype(np.uint8)
        writer.write(u8 if u8.ndim == 3 else cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))
    writer.release()

    report = analyse_video_mesh(
        mp4,
        [scene.sensor],
        fps_override=60.0,
        nperseg=64,
        min_zncc=0.75,
        shutter_mode="GLOBAL",
    )
    s_info = report["sensors"][0]
    assert s_info["spec"]["dof_mode"] == "1D_DIRECTIONAL"
    assert s_info["x_axis"] is None
    assert s_info["y_axis"] is not None
    assert s_info["y_axis"]["signal_quality"] == "VALID"
    assert abs(s_info["y_axis"]["dominant_frequency_hz"] - 8.5) <= 1.0
    assert s_info["y_axis"]["rms_displacement_px"] == pytest.approx(0.6 / np.sqrt(2.0), abs=0.08)


def test_icgn_default_max_iters_converges_on_portable_noise():
    """Default max_iters=25 converges cleanly on noisy H.264 texture where 12 iters fell short."""
    from pathlib import Path

    assert ICGNDICTracker(_make_textured_frame(120, 120), (30, 30, 32, 32)).max_iters >= 25
    baseline = Path("data/portable/baseline.mp4")
    if not baseline.is_file():
        pytest.skip("data/portable/baseline.mp4 missing")
    cap = cv2.VideoCapture(str(baseline))
    ok, f0 = cap.read()
    assert ok and f0 is not None
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    tr = ICGNDICTracker(g0, (360, 110, 80, 80), min_zncc=0.75)
    valid_count = 0
    total = 0
    while total < 180:
        ok, fr = cap.read()
        if not ok:
            break
        total += 1
        if tr.track(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)).valid:
            valid_count += 1
    cap.release()
    assert total == 180
    assert valid_count / total >= 0.98


def test_default_min_zncc_calibrated_075():
    """Default min_zncc is 0.75 across V2 trackers, mesh pipeline, and analyse_video_mesh."""
    import inspect
    from phasesight.video import analyse_video_mesh
    from phasesight.virtual_sensors import (
        Directional1DDICTracker,
        ICGNDICTracker,
        PyrLKTemplateTracker,
        UpsampledZNCCTemplateTracker,
        VirtualSensorMeshTracker,
    )

    frame = _make_textured_frame(120, 120, seed=11)
    assert ICGNDICTracker(frame, (30, 30, 32, 32)).min_zncc == pytest.approx(0.75)
    assert Directional1DDICTracker(frame, (30, 30, 32, 32), (1.0, 0.0)).min_zncc == pytest.approx(0.75)
    assert UpsampledZNCCTemplateTracker(frame, (30, 30, 32, 32)).min_zncc == pytest.approx(0.75)
    assert PyrLKTemplateTracker(frame, (30, 30, 32, 32)).min_zncc == pytest.approx(0.75)
    assert inspect.signature(VirtualSensorMeshTracker.__init__).parameters["min_zncc"].default == pytest.approx(0.75)
    assert inspect.signature(analyse_video_mesh).parameters["min_zncc"].default == pytest.approx(0.75)


def test_select_best_texture_core_caps_oversized_bbox():
    """Oversized IC-GN sensor boxes (>64px) shrink to a high-energy 49x49 core."""
    from phasesight.virtual_sensors import VirtualSensorSpec, select_best_texture_core

    rng = np.random.default_rng(42)
    frame = np.full((240, 240), 128.0, dtype=np.float32)
    # Place high-contrast 2D texture in bottom-right sub-region of an oversized box
    tex = rng.normal(128.0, 50.0, (40, 40)).astype(np.float32)
    frame[130:170, 130:170] = np.clip(tex, 15.0, 240.0)

    # Already compact bbox is left untouched
    assert select_best_texture_core(frame, (60, 60, 48, 48), max_core_size=49) == (60, 60, 48, 48)

    # Oversized 120x120 box snaps to a 49x49 core covering the textured island
    cx, cy, cw, ch = select_best_texture_core(frame, (60, 60, 120, 120), max_core_size=49)
    assert cw == 49 and ch == 49
    assert cx >= 100 and cy >= 100  # shifted toward the high-energy (130..170) island

    # Mesh tracker applies 49x49 cap for ICGN_2D / AUTO and updates ref_center_px, not UPSAMPLED_ZNCC
    sp_icgn = VirtualSensorSpec(
        sensor_id="T_big",
        label="Oversized IC-GN",
        role="TARGET",
        asset_id="a",
        bbox_xywh=(60, 60, 120, 120),
        ref_center_px=(120.0, 120.0),
        tracker_algo="ICGN_2D",
    )
    sp_zncc = VirtualSensorSpec(
        sensor_id="T_zncc",
        label="Oversized ZNCC",
        role="TARGET",
        asset_id="a",
        bbox_xywh=(60, 60, 120, 120),
        ref_center_px=(120.0, 120.0),
        tracker_algo="UPSAMPLED_ZNCC",
    )
    mesh = VirtualSensorMeshTracker(frame, [sp_icgn, sp_zncc])
    assert mesh.sensors[0].bbox_xywh[2:] == (49, 49)
    assert mesh.sensors[0].ref_center_px == pytest.approx(
        (mesh.sensors[0].bbox_xywh[0] + 49 / 2.0, mesh.sensors[0].bbox_xywh[1] + 49 / 2.0)
    )
    assert mesh.sensors[1].bbox_xywh == (60, 60, 120, 120)
