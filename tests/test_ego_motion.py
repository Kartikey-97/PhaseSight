"""Tests for multi-anchor ego-motion compensation, contaminated anchors, and parallax gating."""

from __future__ import annotations

import json

import numpy as np
import pytest

from phasesight.ego_motion import compensate_ego_motion
from phasesight.synthetic import generate_camera_shake_mesh_scene
from phasesight.virtual_sensors.models import VirtualSensorSpec


def _rms_2d(arr: np.ndarray) -> float:
    valid = np.all(np.isfinite(arr), axis=1)
    centered = arr[valid] - np.mean(arr[valid], axis=0)
    return float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))


def test_tier3_homography_attenuates_roll_and_beats_tier1():
    """Tier 3 5-anchor homography cuts roll+perspective+translation shake >= 90% and beats Tier 1 >= 50%."""
    scene = generate_camera_shake_mesh_scene(
        mode="clean_coplanar",
        roll_deg=0.3,
        translation_amp_px=(0.8, 0.5),
        target_vib_amp_px=0.0,
        n_anchors=5,
        perspective_shake=(1.2e-5, -9.0e-6),
    )

    res_t3 = compensate_ego_motion(scene.timeseries, scene.sensors)
    assert res_t3.tier_used == "TIER3_HOMOGRAPHY"
    assert len(res_t3.used_anchor_ids) == 5
    assert res_t3.contaminated_anchor_ids == []
    assert res_t3.parallax_assessment.status == "OK_COPLANAR"
    assert res_t3.parallax_assessment.parallax_bound_kind == "MEASURED_COPLANAR"
    assert res_t3.parallax_assessment.u_parallax_px == 0.0
    assert res_t3.loao_rmse_px is not None and res_t3.loao_rmse_px < 0.10

    # Tier 1 with only 1 anchor
    raw_t0 = np.asarray(scene.timeseries.raw_px[0], dtype=np.float64)
    uncomp_rms = _rms_2d(raw_t0)
    comp_t3_rms = _rms_2d(res_t3.compensated_px[0])

    # Single-anchor comparison (only target_0, target_1, anchor_0)
    single_anchor_specs = scene.sensors[:3]
    ts_single = scene.timeseries
    from dataclasses import replace

    ts_1 = replace(
        ts_single,
        sensor_ids=ts_single.sensor_ids[:3],
        roles=ts_single.roles[:3],
        raw_px=ts_single.raw_px[:3],
        zncc=ts_single.zncc[:3],
        valid_mask=ts_single.valid_mask[:3],
        dof_mode=ts_single.dof_mode[:3],
        valid_axis=ts_single.valid_axis[:3],
        texture_scores=ts_single.texture_scores[:3],
        resolved_bboxes_xywh=ts_single.resolved_bboxes_xywh[:3],
        unobservable_axis_reasons=ts_single.unobservable_axis_reasons[:3],
    )
    res_t1 = compensate_ego_motion(ts_1, single_anchor_specs)
    assert res_t1.tier_used == "TIER1_TRANSLATION"
    assert res_t1.loao_rmse_px is None
    comp_t1_rms = _rms_2d(res_t1.compensated_px[0])

    assert comp_t3_rms <= 0.10 * uncomp_rms  # >= 90% attenuation
    assert comp_t3_rms <= 0.50 * comp_t1_rms  # beats Tier 1 by >= 50%

    # JSON serialization works cleanly
    payload = json.loads(json.dumps(res_t3.to_dict()))
    assert payload["tier_used"] == "TIER3_HOMOGRAPHY"


def test_contaminated_anchor_exclusion_under_1x_target_coupling():
    """1X-coherent vibrating anchor is flagged and excluded without corrupting targets."""
    scene = generate_camera_shake_mesh_scene(
        mode="contaminated_anchor",
        roll_deg=0.3,
        translation_amp_px=(0.8, 0.5),
        target_vib_amp_px=0.35,
        target_vib_freq_hz=15.0,
    )
    res = compensate_ego_motion(scene.timeseries, scene.sensors)

    assert "anchor_3" in res.contaminated_anchor_ids
    assert "anchor_3" not in res.used_anchor_ids
    assert len(res.used_anchor_ids) == 3
    assert res.tier_used == "TIER2_SIMILARITY"

    # Target vibration recovery remains accurate after anchor_3 exclusion
    err = res.compensated_px[0] - scene.structural_truth_px[0]
    rmse = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    assert rmse < 0.03


def test_parallax_trap_flags_unknown_depth_anchors():
    """UNKNOWN_DEPTH anchors under camera shake trigger DEGRADED or REJECTED parallax."""
    # Case 1: static targets under off-plane camera shake -> residual parallax dominates -> REJECTED_PARALLAX
    scene_static = generate_camera_shake_mesh_scene(
        mode="parallax_trap",
        roll_deg=0.0,
        translation_amp_px=(1.0, 0.4),
        target_vib_amp_px=0.0,
    )
    res_rej = compensate_ego_motion(scene_static.timeseries, scene_static.sensors)
    assert res_rej.anchor_rms_px > 0.05
    assert res_rej.parallax_assessment.status == "REJECTED_PARALLAX"
    assert res_rej.parallax_assessment.parallax_bound_kind == "UNVERIFIED_HEURISTIC"
    assert res_rej.parallax_assessment.u_parallax_px == pytest.approx(
        0.5 * res_rej.anchor_rms_px / np.sqrt(3.0), rel=1e-4
    )

    # Case 2: large true target vibration -> DEGRADED_PARALLAX_UNVERIFIED (never OK_COPLANAR)
    scene_large = generate_camera_shake_mesh_scene(
        mode="parallax_trap",
        roll_deg=0.0,
        translation_amp_px=(0.6, 0.2),
        target_vib_amp_px=2.0,
    )
    res_deg = compensate_ego_motion(scene_large.timeseries, scene_large.sensors)
    assert res_deg.parallax_assessment.status == "DEGRADED_PARALLAX_UNVERIFIED"
    assert res_deg.parallax_assessment.parallax_bound_kind == "UNVERIFIED_HEURISTIC"
    assert res_deg.parallax_assessment.u_parallax_px > 0.0


def test_off_plane_known_depth_bounds_parallax():
    """OFF_PLANE_KNOWN_DEPTH anchors compute deterministic Type B bound from |Za/Zt - 1|."""
    scene = generate_camera_shake_mesh_scene(
        mode="clean_coplanar",
        roll_deg=0.0,
        translation_amp_px=(0.8, 0.0),
        target_vib_amp_px=2.0,
    )
    updated_specs = [
        VirtualSensorSpec(
            sensor_id=s.sensor_id,
            label=s.label,
            role=s.role,
            asset_id=s.asset_id,
            bbox_xywh=s.bbox_xywh,
            ref_center_px=s.ref_center_px,
            plane_relation="OFF_PLANE_KNOWN_DEPTH" if s.role == "STATIC_ANCHOR" else "COPLANAR_VERIFIED",
            depth_ratio_za_over_zt=1.25 if s.role == "STATIC_ANCHOR" else None,
        )
        for s in scene.sensors
    ]
    res = compensate_ego_motion(scene.timeseries, updated_specs)
    assert res.parallax_assessment.status == "BOUNDED_OFF_PLANE"
    assert res.parallax_assessment.parallax_bound_kind == "KNOWN_DEPTH_BOUND"
    assert res.parallax_assessment.u_parallax_px == pytest.approx(
        0.25 * res_rms_expected(res.anchor_rms_px), rel=1e-4
    )


@pytest.mark.parametrize("d_scale", [0.35, 0.50])
def test_far_anchor_unknown_depth_closes_r2_loophole(d_scale: float):
    """Far-wall UNKNOWN_DEPTH anchors (d_scale <= 0.5) trigger REJECTED_PARALLAX via residual R^2."""
    scene = generate_camera_shake_mesh_scene(
        mode="parallax_trap",
        roll_deg=0.0,
        translation_amp_px=(1.0, 0.4),
        target_vib_amp_px=0.0,
        parallax_depth_scale=d_scale,
    )
    res = compensate_ego_motion(scene.timeseries, scene.sensors)
    assert res.anchor_rms_px > 0.05
    assert res.parallax_assessment.status == "REJECTED_PARALLAX"
    assert any("R^2" in r for r in res.parallax_assessment.reasons)


def res_rms_expected(anchor_rms_px: float) -> float:
    return anchor_rms_px / float(np.sqrt(3.0))


def test_directional_1d_target_no_orthogonal_ego_leak_and_no_false_r2():
    """1D_DIRECTIONAL target must project ego compensation onto e1 without leaking -ego_perp -> R^2=1."""
    from dataclasses import replace
    from phasesight.virtual_sensors.models import VirtualSensorSpec

    # Build a synthetic camera shake scene (2Dshake + independent Y vibration on target_0)
    fps = 60.0
    n_frames = 180
    t = np.arange(n_frames, dtype=np.float64) / fps
    # Anchor shake primarily in X (and some Y at 3.5 Hz)
    ego_x = 0.25 * np.sin(2.0 * np.pi * 3.5 * t)
    ego_y = 0.08 * np.cos(2.0 * np.pi * 3.5 * t)
    # Target 0 is 1D_DIRECTIONAL vertical normal e1=(0, -1), vibrating at 16.0 Hz independently
    tgt_vib_y = 0.35 * np.sin(2.0 * np.pi * 16.0 * t)

    sensors = [
        VirtualSensorSpec(
            sensor_id="t_vert",
            label="Vertical 1D Target",
            role="TARGET",
            asset_id="test",
            bbox_xywh=(100, 100, 48, 48),
            ref_center_px=(124.0, 124.0),
            dof_mode="1D_DIRECTIONAL",
            valid_axis_unit=(0.0, -1.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a_unk",
            label="Unknown Depth Anchor",
            role="STATIC_ANCHOR",
            asset_id="test",
            bbox_xywh=(20, 20, 48, 48),
            ref_center_px=(44.0, 44.0),
            dof_mode="2D_FULL",
            plane_relation="UNKNOWN_DEPTH",
        ),
    ]
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    raw_px = np.zeros((2, n_frames, 2), dtype=np.float32)
    # Directional 1D raw output is s * e1 = [0, raw_y]
    raw_px[0, :, 0] = 0.0
    raw_px[0, :, 1] = (tgt_vib_y + ego_y).astype(np.float32)
    raw_px[1, :, 0] = ego_x.astype(np.float32)
    raw_px[1, :, 1] = ego_y.astype(np.float32)

    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=["t_vert", "a_unk"],
        roles=["TARGET", "STATIC_ANCHOR"],
        raw_px=raw_px,
        zncc=np.full((2, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((2, n_frames), dtype=bool),
        dof_mode=["1D_DIRECTIONAL", "2D_FULL"],
        valid_axis=[(0.0, -1.0), None],
        texture_scores=[],
        resolved_bboxes_xywh=[(100, 100, 48, 48), (20, 20, 48, 48)],
        unobservable_axis_reasons=["UNOBSERVABLE_APERTURE", None],
    )
    res = compensate_ego_motion(ts, sensors)
    # Orthogonal X component must remain strictly 0 (not -ego_x)
    assert float(np.max(np.abs(res.compensated_px[0, :, 0]))) == pytest.approx(0.0, abs=1e-9)
    # Vertical Y component recovers pure 16 Hz target vibration cleanly
    assert np.sqrt(np.mean(res.compensated_px[0, :, 1] ** 2)) == pytest.approx(
        0.35 / np.sqrt(2.0), abs=0.02
    )
    # Must NOT hit spurious R^2=1.000 REJECTED_PARALLAX from orthogonal -ego_x
    assert res.parallax_assessment.status == "DEGRADED_PARALLAX_UNVERIFIED"
    _ = replace


def test_anchor_rms_demeans_static_frame0_offset():
    """Large static frame-0 DC offset on anchors must not inflate dynamic anchor_rms_px."""
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    fps = 60.0
    n_frames = 180
    t = np.arange(n_frames, dtype=np.float64) / fps
    sensors = [
        VirtualSensorSpec(
            sensor_id="t0",
            label="Target 0",
            role="TARGET",
            asset_id="test",
            bbox_xywh=(120, 120, 48, 48),
            ref_center_px=(144.0, 144.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a0",
            label="Anchor 0",
            role="STATIC_ANCHOR",
            asset_id="test",
            bbox_xywh=(20, 20, 48, 48),
            ref_center_px=(44.0, 44.0),
            dof_mode="2D_FULL",
            plane_relation="UNKNOWN_DEPTH",
        ),
    ]
    raw_px = np.zeros((2, n_frames, 2), dtype=np.float32)
    raw_px[0, :, 0] = (0.30 * np.sin(2.0 * np.pi * 15.0 * t)).astype(np.float32)
    # Static +1.5 / -1.2 px offset plus only 0.006 px dynamic jitter
    raw_px[1, :, 0] = (1.50 + 0.006 * np.sin(2.0 * np.pi * 2.1 * t)).astype(np.float32)
    raw_px[1, :, 1] = (-1.20 + 0.004 * np.cos(2.0 * np.pi * 2.1 * t)).astype(np.float32)

    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=["t0", "a0"],
        roles=["TARGET", "STATIC_ANCHOR"],
        raw_px=raw_px,
        zncc=np.full((2, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((2, n_frames), dtype=bool),
        dof_mode=["2D_FULL", "2D_FULL"],
        valid_axis=[None, None],
        texture_scores=[],
        resolved_bboxes_xywh=[(120, 120, 48, 48), (20, 20, 48, 48)],
        unobservable_axis_reasons=[None, None],
    )
    res = compensate_ego_motion(ts, sensors)
    assert res.anchor_rms_px < 0.02
    assert res.parallax_assessment.status == "BOUNDED_OFF_PLANE"


def test_two_anchor_contamination_excludes_loud_vibrating_anchor():
    """With n == 2 active 2D_FULL anchors, a 3x+ louder 1X-coherent anchor is excluded to TIER1."""
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    fps = 60.0
    n_frames = 180
    t = np.arange(n_frames, dtype=np.float64) / fps
    ego_x = 0.006 * np.sin(2.0 * np.pi * 1.4 * t)
    tgt_vib = 0.35 * np.sin(2.0 * np.pi * 15.0 * t)
    a_loud_vib = 0.14 * np.sin(2.0 * np.pi * 15.0 * t + 0.1)

    sensors = [
        VirtualSensorSpec(
            sensor_id="t0",
            label="Target 0",
            role="TARGET",
            asset_id="test",
            bbox_xywh=(160, 140, 48, 48),
            ref_center_px=(184.0, 164.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="anchor_quiet",
            label="Quiet Pedestal",
            role="STATIC_ANCHOR",
            asset_id="test",
            bbox_xywh=(40, 40, 48, 48),
            ref_center_px=(64.0, 64.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="anchor_loud",
            label="Vibrating Frame",
            role="STATIC_ANCHOR",
            asset_id="test",
            bbox_xywh=(40, 240, 48, 48),
            ref_center_px=(64.0, 264.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    raw_px = np.zeros((3, n_frames, 2), dtype=np.float32)
    raw_px[0, :, 0] = (tgt_vib + ego_x).astype(np.float32)
    raw_px[1, :, 0] = ego_x.astype(np.float32)
    raw_px[2, :, 0] = (ego_x + a_loud_vib).astype(np.float32)

    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=["t0", "anchor_quiet", "anchor_loud"],
        roles=["TARGET", "STATIC_ANCHOR", "STATIC_ANCHOR"],
        raw_px=raw_px,
        zncc=np.full((3, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((3, n_frames), dtype=bool),
        dof_mode=["2D_FULL", "2D_FULL", "2D_FULL"],
        valid_axis=[None, None, None],
        texture_scores=[],
        resolved_bboxes_xywh=[(160, 140, 48, 48), (40, 40, 48, 48), (40, 240, 48, 48)],
        unobservable_axis_reasons=[None, None, None],
    )
    res = compensate_ego_motion(ts, sensors)
    assert "anchor_loud" in res.contaminated_anchor_ids
    assert res.used_anchor_ids == ["anchor_quiet"]
    assert res.tier_used == "TIER1_TRANSLATION"
    rmse = float(np.sqrt(np.mean((res.compensated_px[0, :, 0] - tgt_vib) ** 2)))
    assert rmse < 0.02


@pytest.mark.parametrize(
    "plane_relation,depth_ratio,expect_rejected",
    [
        ("COPLANAR_VERIFIED", None, False),
        ("OFF_PLANE_KNOWN_DEPTH", 2.5, False),
        ("UNKNOWN_DEPTH", None, True),
    ],
)
def test_single_vibrating_anchor_resonance_vs_parallax(
    plane_relation: str,
    depth_ratio: float | None,
    expect_rejected: bool,
):
    """Single-anchor 1X resonance emits CONTAMINATED_ANCHOR for known depth and preserves REJECTED_PARALLAX only for UNKNOWN_DEPTH."""
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    fps = 120.0
    n_frames = 240
    t = np.arange(n_frames, dtype=np.float64) / fps
    a_vib = 0.12 * np.sin(2.0 * np.pi * 33.3 * t)
    t_vib = 0.28 * np.sin(2.0 * np.pi * 33.3 * t + 0.1)

    sensors = [
        VirtualSensorSpec(
            sensor_id="t0",
            label="Target 0",
            role="TARGET",
            asset_id="test",
            bbox_xywh=(160, 140, 48, 48),
            ref_center_px=(184.0, 164.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a_res",
            label="Resonant Anchor",
            role="STATIC_ANCHOR",
            asset_id="test",
            bbox_xywh=(40, 40, 48, 48),
            ref_center_px=(64.0, 64.0),
            dof_mode="2D_FULL",
            plane_relation=plane_relation,  # type: ignore[arg-type]
            depth_ratio_za_over_zt=depth_ratio,
        ),
    ]
    raw_px = np.zeros((2, n_frames, 2), dtype=np.float32)
    raw_px[0, :, 0] = t_vib.astype(np.float32)
    raw_px[1, :, 0] = a_vib.astype(np.float32)

    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=["t0", "a_res"],
        roles=["TARGET", "STATIC_ANCHOR"],
        raw_px=raw_px,
        zncc=np.full((2, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((2, n_frames), dtype=bool),
        dof_mode=["2D_FULL", "2D_FULL"],
        valid_axis=[None, None],
        texture_scores=[],
        resolved_bboxes_xywh=[(160, 140, 48, 48), (40, 40, 48, 48)],
        unobservable_axis_reasons=[None, None],
    )
    res = compensate_ego_motion(ts, sensors)
    assert "a_res" in res.contaminated_anchor_ids
    assert any("CONTAMINATED_ANCHOR" in r for r in res.parallax_assessment.reasons)
    if expect_rejected:
        assert res.parallax_assessment.status == "REJECTED_PARALLAX"
    else:
        assert res.parallax_assessment.status != "REJECTED_PARALLAX"


def test_parsimonious_tier_prefers_tier1_for_pure_translation_and_upgrades_on_roll():
    """LOAO parsimony keeps Tier 1 under pure translation+noise, and upgrades when roll exists."""
    from phasesight.virtual_sensors import VirtualSensorTimeSeries

    rng = np.random.default_rng(99)
    n_frames = 60
    t = np.arange(n_frames, dtype=np.float64) / 30.0
    sensors = [
        VirtualSensorSpec(
            sensor_id="t0",
            label="Target",
            role="TARGET",
            asset_id="a",
            bbox_xywh=(220, 140, 48, 48),
            ref_center_px=(244.0, 164.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a0",
            label="Anc0",
            role="STATIC_ANCHOR",
            asset_id="a",
            bbox_xywh=(20, 20, 48, 48),
            ref_center_px=(44.0, 44.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a1",
            label="Anc1",
            role="STATIC_ANCHOR",
            asset_id="a",
            bbox_xywh=(420, 20, 48, 48),
            ref_center_px=(444.0, 44.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a2",
            label="Anc2",
            role="STATIC_ANCHOR",
            asset_id="a",
            bbox_xywh=(420, 280, 48, 48),
            ref_center_px=(444.0, 304.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a3",
            label="Anc3",
            role="STATIC_ANCHOR",
            asset_id="a",
            bbox_xywh=(20, 280, 48, 48),
            ref_center_px=(44.0, 304.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]

    # Pure uniform translation + small 0.008 px IID sensor noise (LOAO ratio won't reach 15% + 0.005px)
    shake_x = 0.85 * np.sin(2.0 * np.pi * 4.5 * t)
    shake_y = -0.55 * np.cos(2.0 * np.pi * 4.5 * t)
    raw_px = np.zeros((5, n_frames, 2), dtype=np.float32)
    for k in range(5):
        raw_px[k, :, 0] = (shake_x + rng.normal(0.0, 0.008, n_frames)).astype(np.float32)
        raw_px[k, :, 1] = (shake_y + rng.normal(0.0, 0.008, n_frames)).astype(np.float32)

    ts_trans = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=[s.sensor_id for s in sensors],
        roles=[s.role for s in sensors],
        raw_px=raw_px,
        zncc=np.full((5, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((5, n_frames), dtype=bool),
        dof_mode=["2D_FULL"] * 5,
        valid_axis=[None] * 5,
        texture_scores=[],
        resolved_bboxes_xywh=[s.bbox_xywh for s in sensors],
        unobservable_axis_reasons=[None] * 5,
    )
    res_trans = compensate_ego_motion(ts_trans, sensors)
    assert res_trans.tier_used == "TIER1_TRANSLATION"
    assert len(res_trans.used_anchor_ids) == 4

    # Real camera roll must still legitimately upgrade beyond Tier 1
    scene_roll = generate_camera_shake_mesh_scene(
        mode="clean_coplanar",
        roll_deg=0.35,
        translation_amp_px=(0.6, 0.4),
        target_vib_amp_px=0.0,
    )
    res_roll = compensate_ego_motion(scene_roll.timeseries, scene_roll.sensors)
    assert res_roll.tier_used in ("TIER2_SIMILARITY", "TIER3_HOMOGRAPHY")
    assert res_roll.loao_rmse_px is not None and res_roll.loao_rmse_px < 0.05


def test_four_anchors_stay_on_validated_similarity_unless_forced():
    """With exactly 4 anchors, LOAO cannot validate 8-DOF homography; stays on TIER2_SIMILARITY unless forced."""
    scene = generate_camera_shake_mesh_scene(
        mode="clean_coplanar",
        roll_deg=0.35,
        translation_amp_px=(0.8, 0.5),
        target_vib_amp_px=0.0,
        n_anchors=4,
        perspective_shake=(1.2e-5, -9.0e-6),
    )

    res_default = compensate_ego_motion(scene.timeseries, scene.sensors)
    assert len(res_default.used_anchor_ids) == 4
    assert res_default.tier_used == "TIER2_SIMILARITY"
    assert res_default.loao_rmse_px is not None

    res_forced = compensate_ego_motion(
        scene.timeseries,
        scene.sensors,
        allow_unvalidated_4pt_homography=True,
    )
    assert res_forced.tier_used == "TIER3_HOMOGRAPHY"


def test_low_freq_1f_anchor_drift_does_not_false_trigger_contaminated_anchor():
    """Monotonic 1/f low-frequency drift on a small anchor must NOT self-inject and false-trigger CONTAMINATED_ANCHOR."""
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    fps = 500.0
    n_frames = 300
    t = np.arange(n_frames, dtype=np.float64) / fps
    rng = np.random.default_rng(7)
    # Construct pure monotonic 1/f drift on anchor a0 (5 Hz > 10 Hz > 15 Hz, RMS ~0.04 px)
    drift_a0_y = (
        0.042 * np.sin(2.0 * np.pi * 4.5 * t + 0.3)
        + 0.032 * np.sin(2.0 * np.pi * 8.8 * t + 1.1)
        + 0.015 * np.sin(2.0 * np.pi * 13.5 * t + 2.0)
        + rng.normal(0.0, 0.004, n_frames)
    )
    drift_a0_x = (
        0.024 * np.sin(2.0 * np.pi * 4.5 * t + 0.8)
        + 0.018 * np.sin(2.0 * np.pi * 9.0 * t + 1.5)
        + rng.normal(0.0, 0.003, n_frames)
    )
    # Target t_shaft vibrates cleanly at 16.7 Hz (1X); added target t_added is 2D_FULL near a0
    vib_shaft = 0.14 * np.sin(2.0 * np.pi * 16.7 * t)
    vib_added_y = 0.09 * np.sin(2.0 * np.pi * 16.7 * t + 0.2) + rng.normal(0.0, 0.004, n_frames)
    vib_added_x = 0.06 * np.sin(2.0 * np.pi * 33.4 * t + 0.5) + rng.normal(0.0, 0.004, n_frames)

    sensors = [
        VirtualSensorSpec(
            sensor_id="t_shaft",
            label="Shaft",
            role="TARGET",
            asset_id="rotor",
            bbox_xywh=(500, 350, 21, 21),
            ref_center_px=(510.5, 360.5),
            dof_mode="1D_DIRECTIONAL",
            valid_axis_unit=(0.0, 1.0),
            plane_relation="UNKNOWN_DEPTH",
        ),
        VirtualSensorSpec(
            sensor_id="t_added",
            label="Manual Target",
            role="TARGET",
            asset_id="rotor",
            bbox_xywh=(170, 330, 45, 45),
            ref_center_px=(192.5, 352.5),
            dof_mode="2D_FULL",
            plane_relation="UNKNOWN_DEPTH",
        ),
        VirtualSensorSpec(
            sensor_id="a0",
            label="Left Anchor",
            role="STATIC_ANCHOR",
            asset_id="rotor",
            bbox_xywh=(93, 513, 21, 21),
            ref_center_px=(103.5, 523.5),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="a1",
            label="Center Anchor",
            role="STATIC_ANCHOR",
            asset_id="rotor",
            bbox_xywh=(461, 541, 45, 45),
            ref_center_px=(483.5, 563.5),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    raw_px = np.zeros((4, n_frames, 2), dtype=np.float32)
    raw_px[0, :, 1] = vib_shaft.astype(np.float32)
    raw_px[1, :, 0] = vib_added_x.astype(np.float32)
    raw_px[1, :, 1] = vib_added_y.astype(np.float32)
    raw_px[2, :, 0] = drift_a0_x.astype(np.float32)
    raw_px[2, :, 1] = drift_a0_y.astype(np.float32)
    raw_px[3, :, 0] = rng.normal(0.0, 0.005, n_frames).astype(np.float32)
    raw_px[3, :, 1] = rng.normal(0.0, 0.005, n_frames).astype(np.float32)

    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=[s.sensor_id for s in sensors],
        roles=[s.role for s in sensors],
        raw_px=raw_px,
        zncc=np.full((4, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((4, n_frames), dtype=bool),
        dof_mode=["1D_DIRECTIONAL", "2D_FULL", "2D_FULL", "2D_FULL"],
        valid_axis=[(0.0, 1.0), None, None, None],
        texture_scores=[],
        resolved_bboxes_xywh=[s.bbox_xywh for s in sensors],
        unobservable_axis_reasons=["UNOBSERVABLE_APERTURE", None, None, None],
    )
    res = compensate_ego_motion(ts, sensors)
    assert res.contaminated_anchor_ids == []
    assert not any("CONTAMINATED_ANCHOR" in r for r in res.parallax_assessment.reasons)
