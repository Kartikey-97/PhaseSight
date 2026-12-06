"""Real-footage multi-point transient STFT & Campbell benchmark on Kang ramp-up videos."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal

from phasesight.metrology.validity import CROSS_PHASE, MeasurementValidity
from phasesight.modal.transient import (
    build_campbell_analysis,
    compute_multipoint_stft,
    extract_transient_ods_at_time,
)
from phasesight.modal.vibefield import compute_vibefield
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors.automesh import propose_virtual_sensor_mesh
from phasesight.virtual_sensors.models import VirtualSensorSpec


DATA_ROOT = Path("data/rotor_dataset")
REPORT_JSON = Path("reports/v2_benchmark/transient_resonance_benchmark.json")
REPORT_MD = Path("reports/v2_benchmark/TRANSIENT_RESONANCE_BENCHMARK.md")

PHYSICAL_CAMERA_FPS = 500.0
PHYSICAL_SENSOR_FS = 1000.0


def _make_spec(
    sensor_id: str,
    label: str,
    role: str,
    bbox: tuple[int, int, int, int],
) -> VirtualSensorSpec:
    x, y, w, h = bbox
    return VirtualSensorSpec(
        sensor_id=sensor_id,
        label=label,
        role=role,  # type: ignore[arg-type]
        asset_id="kang_rotor_ramp",
        bbox_xywh=bbox,
        ref_center_px=(x + w / 2.0, y + h / 2.0),
        tracker_algo="AUTO",
        plane_relation="COPLANAR_VERIFIED",
    )


def _kang_ramp_mesh_specs() -> list[VirtualSensorSpec]:
    """Physically aligned shaft targets + rigid bed/pedestal anchors for 4s/6s Kang clips."""
    return [
        _make_spec("T4_span1_left", "Span 1 Left", "TARGET", (365, 375, 64, 64)),
        _make_spec("T1_span1_mid", "Span 1 Mid", "TARGET", (535, 375, 64, 64)),
        _make_spec("T5_disk_center", "Disk Center", "TARGET", (615, 385, 64, 64)),
        _make_spec("T2_span2_mid", "Span 2 Mid", "TARGET", (735, 375, 64, 64)),
        _make_spec("T3_span2_right", "Span 2 Right", "TARGET", (835, 375, 64, 64)),
        _make_spec("A1_base_center", "Base Center", "STATIC_ANCHOR", (579, 485, 64, 64)),
        _make_spec("A2_pedestal1", "Pedestal 1", "STATIC_ANCHOR", (223, 300, 48, 48)),
    ]


def _extract_vertical_target_signals(
    mesh_res: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, tuple[float, float]]]:
    ts = mesh_res["timeseries"]
    comp = np.asarray(mesh_res["ego_compensated_px"], dtype=np.float64)
    sensor_meta = {s["spec"]["sensor_id"]: s for s in mesh_res["sensors"]}
    target_ids: list[str] = list(mesh_res["target_sensor_ids"])

    # Map spec sensor index for valid_mask lookup
    id_to_raw_idx = {s["spec"]["sensor_id"]: idx for idx, s in enumerate(mesh_res["sensors"])}
    n_targets, n_frames, _ = comp.shape
    sig_mat = np.full((n_targets, n_frames), np.nan, dtype=np.float64)
    mask_mat = np.zeros((n_targets, n_frames), dtype=bool)
    pos_map: dict[str, tuple[float, float]] = {}

    for ti, sid in enumerate(target_ids):
        meta = sensor_meta[sid]["spec"]
        pos_map[sid] = (float(meta["ref_center_px"][0]), float(meta["ref_center_px"][1]))
        trace = comp[ti]
        raw_mask = np.asarray(ts.valid_mask[id_to_raw_idx[sid]], dtype=bool)
        if meta.get("dof_mode") == "1D_DIRECTIONAL" and meta.get("valid_axis_unit") is not None:
            ux, uy = meta["valid_axis_unit"]
            proj = trace[:, 0] * float(ux) + trace[:, 1] * float(uy)
            # Ensure positive sign points downward (+Y) for consistent ODS sign across 1D spans
            if uy < 0:
                proj = -proj
        else:
            proj = trace[:, 1]
        sig_mat[ti] = proj
        mask_mat[ti] = raw_mask & np.isfinite(proj)

    return sig_mat, mask_mat, target_ids, pos_map


def _eddy_stft_ridge(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract Ch #4 eddy probe instantaneous 1X ridge frequency and peak amplitude."""
    arr = np.loadtxt(csv_path, delimiter=",", skiprows=0)
    ch4 = np.asarray(arr[:, 3], dtype=np.float64) - float(np.mean(arr[:, 3]))
    f, t, z = signal.stft(
        ch4,
        fs=PHYSICAL_SENSOR_FS,
        window="hann",
        nperseg=512,
        noverlap=384,
        boundary=None,
        padded=False,
    )
    band = (f >= 4.0) & (f <= 58.0)
    f_band = f[band]
    win_sum = float(np.sum(signal.windows.hann(512)))
    mag = np.abs(z[band, :]) * (2.0 / max(win_sum, 1.0))
    idx = np.argmax(mag, axis=0)
    return t, f_band[idx], mag[idx, np.arange(len(t))]


def _align_camera_to_eddy(
    opt_times_s: np.ndarray,
    opt_ridge_hz: np.ndarray,
    eddy_times_s: np.ndarray,
    eddy_ridge_hz: np.ndarray,
    eddy_amp: np.ndarray,
) -> tuple[float, np.ndarray, float, float]:
    """Align ~7.5s high-speed video window inside 18-23s eddy acquisition via active ramp ridge."""
    eddy_dur = float(eddy_times_s[-1])
    opt_dur = float(opt_times_s[-1])
    max_shift = max(0.0, eddy_dur - opt_dur)
    peak_eddy_amp = float(np.max(eddy_amp)) if len(eddy_amp) > 0 else 0.0

    # Active optical bins where shaft is actively rotating (>= 6 Hz)
    active = opt_ridge_hz >= 6.0
    if int(np.sum(active)) < 5:
        active = np.ones_like(opt_ridge_hz, dtype=bool)

    best_shift = 0.0
    best_score = float("inf")
    for shift in np.linspace(0.0, max_shift, 400):
        shifted_t = opt_times_s + shift
        eddy_interp = np.interp(shifted_t, eddy_times_s, eddy_ridge_hz)
        eddy_a_interp = np.interp(shifted_t, eddy_times_s, eddy_amp)
        # Skip pre-spin quiet buffer windows using relative threshold
        if peak_eddy_amp > 0.0 and np.percentile(eddy_a_interp[active], 75) < 0.05 * peak_eddy_amp:
            continue
        mae = float(np.mean(np.abs(opt_ridge_hz[active] - eddy_interp[active])))
        if mae < best_score:
            best_score = mae
            best_shift = float(shift)

    eddy_aligned_hz = np.interp(opt_times_s + best_shift, eddy_times_s, eddy_ridge_hz)
    corr = float(np.corrcoef(opt_ridge_hz[active], eddy_aligned_hz[active])[0, 1])
    return best_shift, eddy_aligned_hz, best_score, corr


def run_benchmark() -> dict[str, Any]:
    results: dict[str, Any] = {"datasets": {}}
    specs = _kang_ramp_mesh_specs()

    for name in ["4s-Unb1", "6s-Unb1"]:
        video_path = DATA_ROOT / "Raw videos" / f"{name}.avi"
        csv_path = DATA_ROOT / "Sensor data" / f"{name}.csv"

        # 1. AutoMesh check on first 30 grayscale frames
        cap = cv2.VideoCapture(str(video_path))
        preview_frames: list[np.ndarray] = []
        for _ in range(30):
            ret, frm = cap.read()
            if not ret:
                break
            preview_frames.append(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY))
        cap.release()
        automesh = propose_virtual_sensor_mesh(preview_frames, max_targets=8, max_anchors=4)

        # 2. Full V2 multi-sensor mesh tracking at real 500 FPS (Phantom global shutter)
        mesh_res = analyse_video_mesh(
            video_path,
            sensors=specs,
            fps_override=PHYSICAL_CAMERA_FPS,
            nperseg=256,
            shutter_mode="GLOBAL",
            exposure_us=500.0,
        )
        sig_mat, mask_mat, target_ids, pos_map = _extract_vertical_target_signals(mesh_res)

        # 3. Synchronized multi-point STFT
        stft_res = compute_multipoint_stft(
            sig_mat,
            fs_hz=PHYSICAL_CAMERA_FPS,
            sensor_ids=target_ids,
            nperseg=256,
            overlap_frac=0.75,
            f_max_hz=80.0,
            axis_valid_mask=mask_mat,
        )

        # 4. Eddy reference ridge & alignment
        eddy_t, eddy_f, eddy_amp = _eddy_stft_ridge(csv_path)
        eddy_peak_idx = int(np.argmax(eddy_amp))
        eddy_peak_t = float(eddy_t[eddy_peak_idx])
        eddy_peak_freq = float(eddy_f[eddy_peak_idx])

        shift_s, eddy_aligned_hz, mae_hz, ridge_corr = _align_camera_to_eddy(
            stft_res.times_s, stft_res.ridge_freqs_hz, eddy_t, eddy_f, eddy_amp
        )
        eddy_rpm_trace = eddy_aligned_hz * 60.0

        # 5. Campbell Mode A (Tachometer/Eddy-assisted) & Mode B (Tachometer-less optical ridge)
        campbell_a = build_campbell_analysis(
            stft_res,
            rpm_trace_t_s=stft_res.times_s,
            rpm_trace_rpm=eddy_rpm_trace,
        )
        campbell_b = build_campbell_analysis(stft_res)

        # 6. Localized transient ODS + VibeField at strongest Mode B crossing (or ridge peak)
        best_cross = (
            max(campbell_b.candidate_crossings, key=lambda c: c.prominence_db)
            if campbell_b.candidate_crossings
            else None
        )
        pk_bin = int(np.argmax(stft_res.ridge_amplitudes))
        slice_t = float(best_cross.time_s) if best_cross else float(stft_res.times_s[pk_bin])
        slice_f = float(best_cross.frequency_hz) if best_cross else float(stft_res.ridge_freqs_hz[pk_bin])

        val_dict = mesh_res["measurement_validity"]
        val_obj = MeasurementValidity.from_dict(val_dict)
        ods_slice = extract_transient_ods_at_time(
            stft_res,
            time_s=slice_t,
            freq_hz=slice_f,
            validity=val_obj,
        )
        vibefield = compute_vibefield(
            ods_slice,
            pos_map,
            grid_width=64,
            grid_height=40,
            frame_width=1280,
            frame_height=800,
            validity=val_obj,
        )

        # Optical resonance peak amplitude time/freq
        opt_peak_idx = int(np.argmax(stft_res.ridge_amplitudes))
        opt_peak_t = float(stft_res.times_s[opt_peak_idx])
        opt_peak_freq = float(stft_res.ridge_freqs_hz[opt_peak_idx])

        results["datasets"][name] = {
            "frames_analysed": int(mesh_res["frames_analysed"]),
            "duration_s": float(mesh_res["duration_s"]),
            "validity_state": val_dict["validity_state"],
            "validity_reasons": list(val_dict["reasons"]),
            "ego_motion_tier": mesh_res["ego_motion"]["tier_used"],
            "ego_rms_residual_px": float(mesh_res["ego_motion"]["anchor_rms_px"]),
            "automesh_targets": len(automesh.targets),
            "automesh_anchors": len(automesh.anchors),
            "automesh_rejected_grid_cells": int(automesh.rejected_count),
            "stft_df_hz": float(stft_res.df_hz),
            "stft_dt_s": float(stft_res.dt_s),
            "stft_shape": [int(x) for x in stft_res.magnitude_spectrogram.shape],
            "optical_ridge_freq_min_hz": float(np.min(stft_res.ridge_freqs_hz)),
            "optical_ridge_freq_max_hz": float(np.max(stft_res.ridge_freqs_hz)),
            "optical_peak_time_s": opt_peak_t,
            "optical_peak_freq_hz": opt_peak_freq,
            "optical_peak_amp_px": float(stft_res.ridge_amplitudes[opt_peak_idx]),
            "eddy_peak_time_s": eddy_peak_t,
            "eddy_peak_freq_hz": eddy_peak_freq,
            "eddy_peak_amp": float(eddy_amp[eddy_peak_idx]),
            "alignment_offset_s": shift_s,
            "ridge_mae_vs_eddy_hz": mae_hz,
            "ridge_corr_vs_eddy": ridge_corr,
            "resonance_freq_diff_hz": abs(opt_peak_freq - eddy_peak_freq),
            "campbell_mode_a_crossings": [c.to_dict() for c in campbell_a.candidate_crossings[:5]],
            "campbell_mode_b_crossings": [c.to_dict() for c in campbell_b.candidate_crossings[:5]],
            "transient_ods_slice": {
                "time_s": slice_t,
                "freq_hz": slice_f,
                "cross_phase_suppressed": CROSS_PHASE not in val_obj.permitted_analyses,
                "valid_sensor_count": int(sum(1 for v in ods_slice.valid_mask if v)),
                "amplitudes": ods_slice.amplitudes,
                "phases_deg": ods_slice.phases_deg,
                "coherences": ods_slice.coherences,
            },
            "vibefield_status": vibefield.status,
            "vibefield_lono_rel_error": vibefield.lono_rel_error,
        }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Transient Resonance & Multi-Point Campbell Benchmark (Kang Ramp-Up)",
        "",
        "| Clip | Frames | Validity | Optical Peak Freq (Hz) | Eddy Peak Freq (Hz) | Resonance Δf (Hz) | Ridge Corr vs Eddy | Ridge MAE (Hz) | VibeField LONO RelErr |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, d in results["datasets"].items():
        lono = f"{d['vibefield_lono_rel_error']:.3f}" if d["vibefield_lono_rel_error"] is not None else "N/A"
        lines.append(
            f"| {name} | {d['frames_analysed']} | {d['validity_state']} | "
            f"{d['optical_peak_freq_hz']:.2f} | {d['eddy_peak_freq_hz']:.2f} | "
            f"{d['resonance_freq_diff_hz']:.2f} | {d['ridge_corr_vs_eddy']:.4f} | "
            f"{d['ridge_mae_vs_eddy_hz']:.2f} | {lono} |"
        )
    lines.extend(["", "## Detailed Findings"])
    for name, d in results["datasets"].items():
        lines.extend([
            f"### {name}",
            f"- Ego-motion tier: `{d['ego_motion_tier']}` (RMS residual `{d['ego_rms_residual_px']:.4f} px`)",
            f"- AutoMesh probe (30 frames): `{d['automesh_targets']}` targets, `{d['automesh_anchors']}` anchors, `{d['automesh_rejected_grid_cells']}` rejected grid patches",
            f"- Optical ridge sweep: `{d['optical_ridge_freq_min_hz']:.2f}` -> `{d['optical_ridge_freq_max_hz']:.2f} Hz` (peak at `t={d['optical_peak_time_s']:.2f} s`, `f={d['optical_peak_freq_hz']:.2f} Hz`, `{d['optical_peak_amp_px']:.3f} px`)",
            f"- Reference Eddy Ch#4 peak resonance: `t={d['eddy_peak_time_s']:.2f} s` (aligned window `dt={d['alignment_offset_s']:.2f} s`), `f={d['eddy_peak_freq_hz']:.2f} Hz`",
            f"- Mode A crossings detected: `{len(d['campbell_mode_a_crossings'])}` | Mode B crossings detected: `{len(d['campbell_mode_b_crossings'])}`",
            f"- Transient ODS slice at `(t={d['transient_ods_slice']['time_s']:.2f}s, f={d['transient_ods_slice']['freq_hz']:.2f}Hz)`: valid_sensors=`{d['transient_ods_slice']['valid_sensor_count']}`, cross_phase_suppressed=`{d['transient_ods_slice']['cross_phase_suppressed']}`",
            f"- VibeField status: `{d['vibefield_status']}`",
            "",
        ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
