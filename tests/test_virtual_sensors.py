"""Tests for VirtualSensorMeshTracker, subset auto-expansion, and streaming analyse_video_mesh."""

from __future__ import annotations

import json
from pathlib import Path
import weakref

import cv2
import numpy as np
import pytest

from phasesight.synthetic import generate_multipoint_ods_video, generate_occlusion_scene
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors import VirtualSensorMeshTracker, VirtualSensorSpec


@pytest.mark.parametrize(
    "weights",
    [
        (1.0, 1.0, 1.0, 1.0),
        (1.0, 0.3, -0.3, -1.0),
    ],
)
def test_virtual_sensor_mesh_independent_ods_channels(weights: tuple[float, ...]):
    """Mesh tracks M independent sensors accurately with zero cross-sensor pooling."""
    scene = generate_multipoint_ods_video(
        mode_weights=weights,
        fps=60.0,
        duration_s=1.5,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        include_static_anchor=True,
        noise_sigma=0.2,
    )
    mesh = VirtualSensorMeshTracker(scene.frames[0], scene.sensors)
    for k in range(len(scene.frames)):
        res = mesh.process_frame(scene.frames[k], float(scene.timestamps_s[k]))
        assert len(res) == len(scene.sensors)

    ts = mesh.to_timeseries()
    assert ts.raw_px.shape == (len(scene.sensors), len(scene.frames), 2)
    assert ts.zncc.shape == (len(scene.sensors), len(scene.frames))
    assert ts.valid_mask.shape == (len(scene.sensors), len(scene.frames))
    assert np.all(ts.valid_mask)

    for m in range(len(scene.sensors)):
        err_x = ts.raw_px[m, :, 0] - scene.ground_truth_px[m, :, 0]
        err_y = ts.raw_px[m, :, 1] - scene.ground_truth_px[m, :, 1]
        assert float(np.sqrt(np.mean(np.square(err_x)))) <= 0.015
        assert float(np.sqrt(np.mean(np.square(err_y)))) <= 0.015

    # Verify independent target phase reversal on rocking/bending mode [1, 0.3, -0.3, -1]
    if weights[3] < 0:
        corr_03 = float(np.corrcoef(ts.raw_px[0, :, 0], ts.raw_px[3, :, 0])[0, 1])
        assert corr_03 < -0.99
        ratio_10 = float(np.std(ts.raw_px[1, :, 0]) / np.std(ts.raw_px[0, :, 0]))
        assert ratio_10 == pytest.approx(0.3, abs=0.03)

    # Static anchor remains near zero
    assert float(np.std(ts.raw_px[4, :, 0])) < 0.02


def test_mesh_releases_full_first_frame_reference():
    """VirtualSensorMeshTracker must not retain any reference to the full first frame."""

    class TrackableArray(np.ndarray):
        pass

    scene = generate_multipoint_ods_video(duration_s=0.2, noise_sigma=0.1)
    gray0 = cv2.cvtColor(scene.frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    tracked_frame = gray0.view(TrackableArray)
    ref = weakref.ref(tracked_frame)

    mesh = VirtualSensorMeshTracker(tracked_frame, scene.sensors)
    del tracked_frame
    del gray0
    assert ref() is None
    assert mesh.frame_shape == (360, 640)


def test_mesh_auto_expands_low_texture_subset_within_spacing_bounds():
    """Low-texture 21x21 core expands to 41x41 to capture border texture when allowed."""
    frame = np.full((360, 640), 127.0, dtype=np.float32)
    rng = np.random.default_rng(7)
    tex = np.clip(cv2.GaussianBlur(rng.normal(127.0, 50.0, (80, 80)).astype(np.float32), (0, 0), 1.0), 10, 245)
    # Place textured ring outside central 22x22 flat square at (200, 180)
    frame[140:220, 160:240] = tex
    frame[169:191, 189:211] = 127.0

    spec = VirtualSensorSpec(
        sensor_id="s_expand",
        label="Expandable",
        role="TARGET",
        asset_id="ast_exp",
        bbox_xywh=(190, 170, 21, 21),
        ref_center_px=(200.5, 180.5),
    )

    mesh_no_exp = VirtualSensorMeshTracker(frame, [spec], auto_expand_subset=False)
    assert mesh_no_exp.sensors[0].dof_mode == "REJECTED"

    mesh_exp = VirtualSensorMeshTracker(frame, [spec], auto_expand_subset=True)
    assert mesh_exp.sensors[0].dof_mode == "2D_FULL"
    assert mesh_exp.sensors[0].bbox_xywh[2] >= 41


def test_analyse_video_mesh_streaming_ods_and_occlusion(tmp_path: Path):
    """analyse_video_mesh streams MP4 clips, extracts ODS spectra, and tolerates occlusion."""
    ods_mp4 = tmp_path / "ods_4pt.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.3, -0.3, -1.0),
        fps=60.0,
        duration_s=2.5,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        noise_sigma=0.15,
        output_path=ods_mp4,
    )
    out_dir = tmp_path / "ods_out"
    report = analyse_video_mesh(
        ods_mp4,
        scene.sensors,
        output_dir=out_dir,
        fps_override=60.0,
        shutter_mode="GLOBAL",
        exposure_us=1000.0,
    )
    assert report["frames_analysed"] == len(scene.frames)
    assert Path(report["summary_json_path"]).is_file()
    saved = json.loads(Path(report["summary_json_path"]).read_text(encoding="utf-8"))
    assert len(saved["sensors"]) == 4
    assert report["frequency_envelope"]["f_max_hz"] == pytest.approx(0.42 * 60.0)

    for s_info in report["sensors"]:
        assert s_info["valid_frame_fraction"] == pytest.approx(1.0)
        assert s_info["x_axis"]["signal_quality"] == "VALID"
        assert abs(s_info["x_axis"]["dominant_frequency_hz"] - 8.5) <= 0.3

    # Occlusion MP4 must NOT raise RuntimeError (unlike V1 analyse_video)
    occ_mp4 = tmp_path / "occ_4pt.mp4"
    occ_scene = generate_occlusion_scene(
        fps=60.0,
        duration_s=2.5,
        occlusion_sensor_idx=0,
        occlusion_frame_range=(40, 50),
        output_path=occ_mp4,
    )
    occ_report = analyse_video_mesh(
        occ_mp4,
        occ_scene.sensors,
        fps_override=60.0,
    )
    occ_ts = occ_report["timeseries"]
    assert not np.any(occ_ts.valid_mask[0, 40:50])
    assert occ_report["sensors"][0]["max_invalid_gap_frames"] >= 10
    assert occ_report["sensors"][0]["spectrum_status"] == "OCCLUDED_GAPS_EXCEED_3_FRAMES"
    for idx in (1, 2, 3):
        assert occ_report["sensors"][idx]["x_axis"]["signal_quality"] == "VALID"
        assert abs(occ_report["sensors"][idx]["x_axis"]["dominant_frequency_hz"] - 8.5) <= 0.3
