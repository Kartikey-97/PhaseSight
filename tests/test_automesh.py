"""Tests and negative controls for physics-based AutoMesh virtual sensor proposal engine."""

from __future__ import annotations

import math

import numpy as np

from phasesight.virtual_sensors.automesh import propose_virtual_sensor_mesh


def _make_automesh_test_frames(
    n_frames: int = 24,
    width: int = 640,
    height: int = 420,
) -> list[np.ndarray]:
    """Synthetic grayscale sequence with flat regions, saturated patch, oscillating blobs, and static corners."""
    rng = np.random.default_rng(7)
    base = np.full((height, width), 120.0, dtype=np.float32)

    # Fine broadband speckle corners for stationary anchors
    stationary_boxes = [
        (30, 30, 80, 80),
        (width - 110, 30, 80, 80),
        (30, height - 110, 80, 80),
        (width - 110, height - 110, 80, 80),
    ]
    for x0, y0, bw, bh in stationary_boxes:
        tex = rng.normal(0.0, 26.0, (bh, bw)).astype(np.float32)
        base[y0 : y0 + bh, x0 : x0 + bw] = np.clip(125.0 + tex, 10.0, 235.0)

    # Saturated white square near center-top (must be rejected)
    base[40:120, 260:340] = 255.0

    # Three oscillating textured blocks inside frame interior
    movers = [
        (160, 190, 76, 76, 22.0, 1.3),
        (320, 210, 76, 76, 35.0, 1.6),
        (460, 180, 76, 76, 38.0, 1.4),
    ]
    mover_textures = [
        rng.normal(0.0, contrast, (mh, mw)).astype(np.float32)
        for (_, _, mw, mh, contrast, _) in movers
    ]

    frames: list[np.ndarray] = []
    for k in range(n_frames):
        fr = base.copy()
        for (mx, my, mw, mh, _, amp), tex in zip(movers, mover_textures):
            dy = int(round(amp * math.sin(2.0 * math.pi * 0.25 * k)))
            sub_y = max(0, min(height - mh, my + dy))
            fr[sub_y : sub_y + mh, mx : mx + mw] = np.clip(125.0 + tex, 10.0, 240.0)
        frames.append(np.clip(np.rint(fr), 0, 255).astype(np.uint8))
    return frames


def test_automesh_proposes_spread_targets_and_confirmation_gated_anchors() -> None:
    frames = _make_automesh_test_frames()
    prop = propose_virtual_sensor_mesh(
        frames,
        max_targets=6,
        max_anchors=4,
        min_spacing_px=60,
        candidate_subset_sizes=(21, 31, 45),
    )

    assert prop.frame_width == 640
    assert prop.frame_height == 420
    assert prop.preview_frames_used == len(frames)
    assert len(prop.targets) >= 2
    assert len(prop.anchors) >= 1
    assert prop.rejected_count > 0

    for cand in prop.targets + prop.anchors:
        assert cand.spec.dof_mode != "REJECTED"
        assert cand.texture_score.saturation_fraction <= 0.10
        assert cand.chosen_subset_size in (21, 31, 45)
        cx, cy = cand.spec.ref_center_px
        assert not (260 <= cx <= 340 and 40 <= cy <= 120)

    centers = [t.spec.ref_center_px for t in prop.targets]
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1])
            assert dist >= 60.0

    for anc in prop.anchors:
        assert anc.spec.role == "STATIC_ANCHOR"
        assert anc.spec.dof_mode == "2D_FULL"
        assert anc.spec.plane_relation == "UNKNOWN_DEPTH"
        assert anc.requires_user_confirmation is True
        assert anc.preview_rms_px is not None and anc.preview_rms_px <= 0.08

    max_target_rms = max((t.preview_rms_px or 0.0) for t in prop.targets)
    assert max_target_rms > 0.25


def test_automesh_separates_vibrating_target_under_camera_shake() -> None:
    """Under uniform camera shake everywhere, common-mode subtraction still isolates the true vibrating target."""
    rng = np.random.default_rng(19)
    h, w, n = 360, 480, 24
    bg = np.clip(125.0 + rng.normal(0.0, 28.0, (h, w)), 15.0, 235.0).astype(np.float32)
    # Vibrating target block in the interior moving horizontally by +/- 1.8 px
    tx, ty, tw, th = 220, 140, 80, 80
    target_patch = np.clip(125.0 + rng.normal(0.0, 34.0, (th, tw)), 15.0, 235.0).astype(np.float32)

    import cv2

    frames: list[np.ndarray] = []
    for k in range(n):
        fr = bg.copy()
        dx_t = 1.8 * math.sin(2.0 * math.pi * 0.25 * k)
        shifted_t = cv2.warpAffine(
            target_patch,
            np.array([[1.0, 0.0, dx_t], [0.0, 1.0, 0.0]], dtype=np.float32),
            (tw, th),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        fr[ty : ty + th, tx : tx + tw] = shifted_t
        # Global rigid camera shake affecting every pixel equally
        cam_dx = 1.1 * math.sin(2.0 * math.pi * 0.37 * k)
        cam_dy = 0.9 * math.cos(2.0 * math.pi * 0.41 * k)
        fr_cam = cv2.warpAffine(
            fr,
            np.array([[1.0, 0.0, cam_dx], [0.0, 1.0, cam_dy]], dtype=np.float32),
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frames.append(np.clip(np.rint(fr_cam), 0, 255).astype(np.uint8))

    prop = propose_virtual_sensor_mesh(frames, max_targets=3, max_anchors=2, min_spacing_px=55)
    assert prop.targets
    top_target = max(prop.targets, key=lambda t: t.preview_rms_px or 0.0)
    cx0, cy0 = top_target.spec.ref_center_px
    # Highest-motion target MUST land inside the differentially oscillating [220..300, 140..220] block
    assert tx - 5 <= cx0 <= tx + tw + 5 and ty - 5 <= cy0 <= ty + th + 5
    # No anchor may fall inside the vibrating target block
    for anc in prop.anchors:
        acx, acy = anc.spec.ref_center_px
        assert not (tx <= acx <= tx + tw and ty <= acy <= ty + th)


def test_automesh_adaptive_subset_selects_45_on_moderate_and_21_on_sharp_texture() -> None:
    """Strictly verify adaptive CRLB picks larger 45x45 subset on gentle texture and 21x21 on sharp texture."""
    rng = np.random.default_rng(101)
    h, w = 360, 520
    frame0 = np.full((h, w), 128.0, dtype=np.float32)

    # Left half region (x=60..200, y=100..260): low-gradient gentle texture (sigma=10 smoothed) -> needs 45x45
    import cv2

    low_tex = rng.normal(0.0, 16.0, (160, 140)).astype(np.float32)
    low_tex = cv2.GaussianBlur(low_tex, (5, 5), sigmaX=1.3)
    frame0[100:260, 60:200] = np.clip(128.0 + low_tex, 20.0, 235.0)

    # Right half region (x=320..460, y=100..260): high-frequency razor-sharp speckle (sigma=45) -> passes 21x21
    sharp_tex = rng.normal(0.0, 48.0, (160, 140)).astype(np.float32)
    frame0[100:260, 320:460] = np.clip(128.0 + sharp_tex, 15.0, 240.0)

    u8 = np.clip(np.rint(frame0), 0, 255).astype(np.uint8)
    prop = propose_virtual_sensor_mesh(
        [u8],
        max_targets=8,
        max_anchors=0,
        min_spacing_px=55,
        candidate_subset_sizes=(21, 31, 45),
        crlb_target_px=0.012,
        sigma_intensity=1.5,
    )
    left_sizes = [t.chosen_subset_size for t in prop.targets if t.spec.ref_center_px[0] < 240]
    right_sizes = [t.chosen_subset_size for t in prop.targets if t.spec.ref_center_px[0] >= 300]
    assert left_sizes and right_sizes
    assert max(left_sizes) == 45
    assert min(right_sizes) == 21


def test_automesh_rejects_vibrating_2d_plate_borders_as_anchors() -> None:
    """When an entire 2D speckled plate flexes with no stationary corners, AutoMesh must return 0 anchors."""
    from pathlib import Path

    import cv2

    rng = np.random.default_rng(31)
    h, w, n = 280, 280, 24
    plate_tex = np.clip(128.0 + rng.normal(0.0, 38.0, (h, w)), 15.0, 240.0).astype(np.float32)

    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for k in range(n):
        phase = math.sin(2.0 * math.pi * 0.20 * k)
        # Non-rigid continuous plate bending everywhere inside frame
        map_x = xx + (0.045 + 0.12 * np.sin(math.pi * xx / w)) * phase
        map_y = yy + (0.045 + 0.12 * np.sin(math.pi * yy / h)) * phase
        warped = cv2.remap(plate_tex, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        frames.append(np.clip(np.rint(warped), 0, 255).astype(np.uint8))

    prop = propose_virtual_sensor_mesh(frames, max_targets=6, max_anchors=2)
    assert len(prop.targets) >= 2
    assert prop.anchors == []

    ladisk_path = Path("data/hosted_samples/ladisk_plate_demo.mp4")
    if ladisk_path.is_file():
        cap = cv2.VideoCapture(str(ladisk_path))
        l_frames: list[np.ndarray] = []
        while len(l_frames) < 30:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            l_frames.append(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY))
        cap.release()
        prop_l = propose_virtual_sensor_mesh(l_frames, max_targets=6, max_anchors=2)
        assert len(prop_l.targets) >= 3
        assert prop_l.anchors == []


def test_automesh_target_y_range_norm_keeps_1d_shaft_targets_collinear() -> None:
    """Constraining target_y_range_norm must keep rotor targets along the shaft band without gripping bench anchors."""
    frames = _make_automesh_test_frames()
    prop = propose_virtual_sensor_mesh(
        frames,
        max_targets=6,
        max_anchors=2,
        target_y_range_norm=(0.45, 0.58),
    )
    assert len(prop.targets) >= 2
    for t in prop.targets:
        y_norm = t.spec.ref_center_px[1] / float(prop.frame_height)
        assert 0.45 <= y_norm <= 0.58
    for anc in prop.anchors:
        anc_y_norm = anc.spec.ref_center_px[1] / float(prop.frame_height)
        assert anc_y_norm < 0.45 or anc_y_norm > 0.58


def test_automesh_rotor_1000rpm_stays_on_shaft_with_high_1x_snr(tmp_path) -> None:
    """Steel Rotor 1,000 RPM AutoMesh must place targets strictly on horizontal shaft spans with radial DOF and high 1X SNR."""
    from pathlib import Path

    import pytest
    from fastapi.testclient import TestClient

    from backend.deps import get_manager, get_storage
    from backend.main import app
    from backend.manager import MonitoringManager
    from phasesight.storage import StorageManager

    rotor_path = Path("data/rotor_dataset/Raw videos/1000rpm-Unb1.avi")
    if not rotor_path.is_file():
        pytest.skip("data/rotor_dataset/Raw videos/1000rpm-Unb1.avi not present")

    temp_storage = StorageManager(db_path=":memory:", storage_root=tmp_path)
    temp_manager = MonitoringManager(uploads_dir=tmp_path / "uploads")
    app.dependency_overrides[get_storage] = lambda: temp_storage
    app.dependency_overrides[get_manager] = lambda: temp_manager
    try:
        with TestClient(app) as client:
            prop_res = client.post(
                "/api/automesh/propose",
                json={
                    "preset_id": "rotor_1000rpm_unb1",
                    "max_targets": 6,
                    "max_anchors": 2,
                    "preview_frames": 24,
                },
            )
            assert prop_res.status_code == 200, prop_res.text
            prop = prop_res.json()
            w = float(prop["frame_width"])
            h = float(prop["frame_height"])
            targets = prop["targets"]
            assert len(targets) >= 2
            for entry in targets:
                spec = entry["spec"]
                cx_norm = spec["ref_center_px"][0] / w
                cy_norm = spec["ref_center_px"][1] / h
                # Strictly along straight horizontal shaft band; never bottom bench clamps or upper flywheel disc rim
                assert 0.55 <= cy_norm <= 0.66, f"Target {spec['sensor_id']} drifted off shaft: cy_norm={cy_norm:.3f}"
                assert not (0.10 <= cx_norm <= 0.22), f"Target {spec['sensor_id']} hit flywheel disc: cx_norm={cx_norm:.3f}"
                assert spec["dof_mode"] == "1D_DIRECTIONAL"
                assert abs(float(spec["valid_axis_unit"][1])) > 0.9

            sensors = [t["spec"] for t in targets] + [
                {**a["spec"], "plane_relation": "COPLANAR_VERIFIED"} for a in prop["anchors"]
            ]
            run_res = client.post(
                "/api/runs/mesh",
                json={
                    "preset_id": "rotor_1000rpm_unb1",
                    "sensors": sensors,
                    "nominal_rpm": 1000,
                    "nperseg": 128,
                    "shutter_mode": "GLOBAL",
                    "exposure_us": 2000,
                    "machine_type": "ROTATING",
                },
            )
            assert run_res.status_code == 200, run_res.text
            run = run_res.json()
            target_entries = [
                s for s in (run.get("summary") or {}).get("sensors", []) if s["spec"]["role"] == "TARGET"
            ]
            assert target_entries
            max_rms = max(
                float((s.get("y_axis") or {}).get("rms_displacement_px") or 0.0)
                for s in target_entries
            )
            assert max_rms < 0.5, f"Unexpected radial shaft drift/glare RMS: {max_rms}"
            inds = {
                ind["indicator_name"]: ind["value"]
                for ind in ((run.get("diagnostics_v2") or {}).get("layer1_physics") or {}).get("indicators", [])
            }
            assert (inds.get("order_1x_prominence_db") or 0.0) >= 10.0, f"Low 1X prominence: {inds}"
            # Magnifier render on <32x32 AutoMesh target box must auto-pad and succeed cleanly
            mag_res = client.post(
                "/api/v1/diagnostics/magnify-preset",
                json={
                    "preset_id": "rotor_1000rpm_unb1",
                    "fps_override": 500.0,
                    "target_roi": {
                        "x": targets[0]["spec"]["bbox_xywh"][0],
                        "y": targets[0]["spec"]["bbox_xywh"][1],
                        "width": targets[0]["spec"]["bbox_xywh"][2],
                        "height": targets[0]["spec"]["bbox_xywh"][3],
                    },
                    "anchor_roi": (
                        {
                            "x": prop["anchors"][0]["spec"]["bbox_xywh"][0],
                            "y": prop["anchors"][0]["spec"]["bbox_xywh"][1],
                            "width": prop["anchors"][0]["spec"]["bbox_xywh"][2],
                            "height": prop["anchors"][0]["spec"]["bbox_xywh"][3],
                        }
                        if prop.get("anchors")
                        else None
                    ),
                    "target_freq_hz": 16.67,
                    "harmonic_order": 1,
                    "gain": 15.0,
                },
            )
            assert mag_res.status_code == 200, mag_res.text
    finally:
        temp_manager.shutdown()
        temp_storage.close()
        app.dependency_overrides.clear()


def test_automesh_1080p_reserves_peripheral_anchors_on_static_background() -> None:
    """1080p HD frames with higher-contrast central machinery must still reserve peripheral background anchors."""
    import math
    import cv2

    from phasesight.virtual_sensors import propose_virtual_sensor_mesh

    rng = np.random.default_rng(7)
    w, h = 1920, 1080
    bg = cv2.GaussianBlur(rng.normal(120, 42, (h, w)).astype(np.float32), (3, 3), 0.8).clip(15, 240)
    obj = cv2.GaussianBlur(rng.normal(140, 58, (h, w)).astype(np.float32), (3, 3), 0.7).clip(20, 245)
    x0, x1 = int(w * 0.28), int(w * 0.72)
    y0, y1 = int(h * 0.25), int(h * 0.75)

    frames = []
    for i in range(24):
        t = i / 60.0
        dx = 0.55 * math.sin(2.0 * math.pi * 10.0 * t)
        frame = bg.copy()
        obj_shifted = cv2.warpAffine(
            obj,
            np.float32([[1, 0, dx], [0, 1, 0.0]]),
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )
        frame[y0:y1, x0:x1] = obj_shifted[y0:y1, x0:x1]
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))

    prop = propose_virtual_sensor_mesh(frames, max_targets=6, max_anchors=2, preview_frame_limit=24)
    assert len(prop.targets) >= 2
    assert len(prop.anchors) >= 1
    for anc in prop.anchors:
        cx, cy = anc.spec.ref_center_px
        on_center_machine = (x0 <= cx <= x1) and (y0 <= cy <= y1)
        assert not on_center_machine, f"Anchor {anc.spec.sensor_id} landed on vibrating motor at ({cx}, {cy})"
        assert (anc.preview_rms_px or 0.0) < 0.05

