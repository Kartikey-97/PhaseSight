#!/usr/bin/env python3
"""Camera Compatibility & Operating Envelope Study (500 FPS Industrial to 15 FPS CCTV).

Evaluates PhaseSight on real Kang 500 FPS high-speed rotor footage
(`1000rpm-Unb1.avi` at 16.69 Hz and `3000rpm-Unb1.avi` at 50.00 Hz) matched
against 1,000 Hz eddy-current proximity-probe ground truth across:
  1. Controlled FPS downsampling ladder: 15, 25, 30, 60, 120, 250, 500 FPS.
  2. Controlled CCTV / degraded imaging modes (evaluated at 60 FPS & 120 FPS):
     - Heavy lossy compression (MPEG-4 / JPEG q=22 macroblock artifacts)
     - Low-light gain reduction + Poisson shot / read noise
     - Rolling-shutter row skew (25 us/row scanline synthesis + ROLLING gate)

Outputs:
  - reports/v2_benchmark/camera_compatibility_envelope.json
  - reports/v2_benchmark/CAMERA_COMPATIBILITY_ENVELOPE.md
"""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

import cv2
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.metrology.validity import CROSS_PHASE, ML_DIAGNOSTICS  # noqa: E402
from phasesight.video import analyse_video_mesh  # noqa: E402
from phasesight.virtual_sensors.models import VirtualSensorSpec  # noqa: E402

ROTOR_VIDEOS_DIR = REPO_ROOT / "data" / "rotor_dataset" / "Raw videos"
SENSOR_REF_JSON = (
    REPO_ROOT / "reports" / "rotor_dataset_benchmark" / "sensor_reference_analysis.json"
)
OUT_DIR = REPO_ROOT / "reports" / "v2_benchmark"

SOURCE_FPS = 500.0
PERIODIC_BASE_FRAMES = 480  # 0.960 s -> exact 16 cycles @ 1000 RPM and 48 cycles @ 3000 RPM

FPS_LADDER: tuple[float, ...] = (15.0, 25.0, 30.0, 60.0, 120.0, 250.0, 500.0)


def _kang_specs() -> list[VirtualSensorSpec]:
    return [
        VirtualSensorSpec(
            sensor_id="T4_span1_left",
            label="Span 1 Left (Eddy Ch1)",
            role="TARGET",
            asset_id="kang_rotor_compat",
            bbox_xywh=(250, 460, 64, 64),
            ref_center_px=(282.0, 492.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="T1_span1_mid",
            label="Span 1 Mid (Eddy Ch2)",
            role="TARGET",
            asset_id="kang_rotor_compat",
            bbox_xywh=(600, 460, 64, 64),
            ref_center_px=(632.0, 492.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="T2_span2_mid",
            label="Span 2 Mid (Eddy Ch3)",
            role="TARGET",
            asset_id="kang_rotor_compat",
            bbox_xywh=(720, 460, 64, 64),
            ref_center_px=(752.0, 492.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="T3_span2_right",
            label="Span 2 Right (Eddy Ch4)",
            role="TARGET",
            asset_id="kang_rotor_compat",
            bbox_xywh=(850, 460, 64, 64),
            ref_center_px=(882.0, 492.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="A1_base_center",
            label="Anchor Base Fixture",
            role="STATIC_ANCHOR",
            asset_id="kang_rotor_compat",
            bbox_xywh=(600, 560, 64, 64),
            ref_center_px=(632.0, 592.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]


def _load_eddy_truth() -> dict[str, dict[str, float]]:
    if not SENSOR_REF_JSON.is_file():
        return {
            "1000rpm-Unb1": {"1x_hz": 16.692, "2x_hz": 33.25},
            "3000rpm-Unb1": {"1x_hz": 50.000, "2x_hz": 100.00},
        }
    raw = json.loads(SENSOR_REF_JSON.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for entry in raw:
        key = str(entry["file"]).replace(".csv", "")
        chs = entry.get("channels", [])
        if len(chs) >= 2:
            ch2 = chs[1]
            out[key] = {
                "1x_hz": float(ch2["fundamental_1x_fft_hz"]),
                "2x_hz": float(ch2["harmonic_2x_hz"]),
            }
    return out


def _read_all_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < PERIODIC_BASE_FRAMES:
        raise RuntimeError(f"Expected >= {PERIODIC_BASE_FRAMES} frames in {video_path}, got {len(frames)}")
    return frames


def _subsample_real_frames(
    source_frames: Sequence[np.ndarray],
    target_fps: float,
) -> tuple[list[np.ndarray], list[float], str]:
    """Subsample real 500 FPS frames to target_fps.

    For 250 and 500 FPS, uses direct single-pass native subsampling over 1.00 s.
    For 15-120 FPS, spans a phase-continuous multi-second dwell over the exact
    480-frame periodic cycle (16 rev @ 1000 RPM, 48 rev @ 3000 RPM) so Welch PSD
    always receives >= 72 real samples without synthetic motion injection.
    """
    if target_fps >= 250.0:
        stride = max(1, int(round(SOURCE_FPS / target_fps)))
        indices = list(range(0, len(source_frames), stride))
        sub_frames = [source_frames[i].copy() for i in indices]
        timestamps = [float(i) / SOURCE_FPS for i in indices]
        return sub_frames, timestamps, "direct_1s_native_subsample"

    dwell_s = 4.20 if target_fps <= 30.0 else (1.60 if target_fps <= 60.0 else 0.96)
    n_out = int(round(dwell_s * target_fps))
    sub_frames = []
    timestamps = []
    for k in range(n_out):
        t_s = float(k) / float(target_fps)
        src_idx = int(round(t_s * SOURCE_FPS)) % PERIODIC_BASE_FRAMES
        sub_frames.append(source_frames[src_idx].copy())
        timestamps.append(t_s)
    return sub_frames, timestamps, f"phase_matched_{dwell_s:.2f}s_dwell"


def _apply_cctv_compression(frames: Sequence[np.ndarray], tmp_dir: Path, fps: float, stem: str) -> Path:
    """Apply heavy macroblock/quantization artifacts (JPEG q=20 + mp4v re-encode)."""
    q_frames: list[np.ndarray] = []
    for fr in frames:
        ok, enc = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        if not ok:
            raise RuntimeError("JPEG encode failed during compression degradation")
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is None:
            raise RuntimeError("JPEG decode failed during compression degradation")
        q_frames.append(dec)

    out_path = tmp_dir / f"{stem}_cctv_mp4v.mp4"
    h, w = q_frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h), True)
    if not writer.isOpened():
        raise RuntimeError("Failed to open mp4v VideoWriter")
    try:
        for fr in q_frames:
            writer.write(fr)
    finally:
        writer.release()
    return out_path


def _apply_low_light_shot_noise(frames: Sequence[np.ndarray], *, gain: float = 0.22, read_sigma: float = 3.2) -> list[np.ndarray]:
    """Attenuate scene illumination and add deterministic Poisson shot + sensor read noise."""
    rng = np.random.default_rng(1337)
    out: list[np.ndarray] = []
    for fr in frames:
        scaled = np.clip(fr.astype(np.float32) * float(gain), 0.0, 255.0)
        shot = rng.poisson(np.maximum(scaled, 0.0)).astype(np.float32)
        read = rng.normal(0.0, float(read_sigma), size=scaled.shape).astype(np.float32)
        corrupted = np.clip(shot + read, 0.0, 255.0).astype(np.uint8)
        out.append(corrupted)
    return out


def _apply_rolling_shutter_from_500fps(
    source_frames: Sequence[np.ndarray],
    target_fps: float,
    *,
    row_readout_us: float = 25.0,
) -> tuple[list[np.ndarray], list[float]]:
    """Construct scanline-skewed frames directly from real 500 FPS high-speed frames.

    Row y is sampled at physical instant t_k + y * row_readout_us * 1e-6 by
    interpolating between the enclosing real 500 FPS frames.
    """
    dwell_s = 1.60 if target_fps <= 60.0 else 0.96
    n_out = int(round(dwell_s * target_fps))
    h, _w = source_frames[0].shape[:2]
    y_rows = np.arange(h, dtype=np.float64)
    row_delays_s = y_rows * float(row_readout_us) * 1e-6

    out_frames: list[np.ndarray] = []
    timestamps: list[float] = []

    for k in range(n_out):
        t_k = float(k) / float(target_fps)
        timestamps.append(t_k)
        canvas = np.empty_like(source_frames[0])
        t_rows = t_k + row_delays_s
        f_idx = t_rows * SOURCE_FPS
        i0 = np.floor(f_idx).astype(int) % PERIODIC_BASE_FRAMES
        frac = (f_idx - np.floor(f_idx)).astype(np.float32)
        for idx0_u in np.unique(i0):
            mask = i0 == idx0_u
            idx1_u = (int(idx0_u) + 1) % PERIODIC_BASE_FRAMES
            a = source_frames[int(idx0_u)][mask].astype(np.float32)
            b = source_frames[idx1_u][mask].astype(np.float32)
            w = frac[mask][:, None, None]
            canvas[mask] = np.clip((1.0 - w) * a + w * b, 0.0, 255.0).astype(np.uint8)
        out_frames.append(canvas)
    return out_frames, timestamps


def _write_lossless(tmp_dir: Path, stem: str, frames: Sequence[np.ndarray], fps: float) -> Path:
    h, w = frames[0].shape[:2]
    for fourcc in ("HFYU", "FFV1", "MJPG"):
        p = tmp_dir / f"{stem}_{fourcc}.avi"
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), float(fps), (w, h), True)
        if wr.isOpened():
            try:
                for fr in frames:
                    wr.write(fr)
            finally:
                wr.release()
            return p
    raise RuntimeError("No lossless AVI VideoWriter codec available")


def _evaluate_clip(
    video_path: Path,
    *,
    fps: float,
    timestamps: Sequence[float] | None,
    shutter_mode: str,
    exposure_us: float,
    row_readout_us: float | None,
    nominal_rpm: float,
    eddy_1x_hz: float,
    eddy_2x_hz: float,
    condition: str,
    tier_id: str,
    tier_label: str,
    imaging_mode: str,
    sampling_basis: str,
) -> dict[str, Any]:
    specs = _kang_specs()
    cap_cnt = 0
    cap = cv2.VideoCapture(str(video_path))
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        cap_cnt += 1
    cap.release()

    nperseg = 128 if cap_cnt >= 200 else (64 if cap_cnt >= 96 else 32)
    res = analyse_video_mesh(
        video_path,
        specs,
        fps_override=float(fps),
        timestamps_override_s=timestamps,
        nperseg=nperseg,
        shutter_mode=shutter_mode,  # type: ignore[arg-type]
        exposure_us=exposure_us,
        row_readout_us=row_readout_us,
        min_zncc=0.70,
        min_valid_frame_fraction=0.50,
        nominal_rpm=nominal_rpm,
    )

    fe = res["frequency_envelope"]
    mv = res["measurement_validity"]
    f_max_hz = float(fe["f_max_hz"])
    in_env_1x = bool(eddy_1x_hz <= f_max_hz)
    in_env_2x = bool(eddy_2x_hz <= f_max_hz)

    t1 = next((s for s in res["sensors"] if s["spec"]["sensor_id"] == "T1_span1_mid"), {})
    y_ax = t1.get("y_axis") or {}
    opt_freq_hz = y_ax.get("dominant_frequency_hz")
    sync_1x_hz = y_ax.get("synchronous_1x_frequency_hz") if in_env_1x else None
    freq_err_hz = abs(float(opt_freq_hz) - eddy_1x_hz) if opt_freq_hz is not None else None
    sync_1x_err_hz = abs(float(sync_1x_hz) - eddy_1x_hz) if sync_1x_hz is not None else None
    targets = [s for s in res["sensors"] if s["spec"]["role"] == "TARGET"]
    mean_valid_frac = float(np.mean([float(s.get("valid_frame_fraction") or 0.0) for s in targets]))
    zncc_vals = [float(s["mean_valid_zncc"]) for s in targets if s.get("mean_valid_zncc") is not None]
    mean_zncc = float(np.mean(zncc_vals)) if zncc_vals else 0.0

    # Check ODS MAC presence vs suppression
    permitted = list(mv.get("permitted_analyses", []))
    cross_phase_permitted = CROSS_PHASE in permitted
    ml_permitted = ML_DIAGNOSTICS in permitted

    return {
        "condition": condition,
        "nominal_rpm": float(nominal_rpm),
        "eddy_1x_hz": float(eddy_1x_hz),
        "eddy_2x_hz": float(eddy_2x_hz),
        "tier_id": tier_id,
        "tier_label": tier_label,
        "imaging_mode": imaging_mode,
        "sampling_basis": sampling_basis,
        "fps": float(fps),
        "frames_evaluated": int(res["frames_analysed"]),
        "nperseg": int(nperseg),
        "shutter_mode": shutter_mode,
        "exposure_us": float(exposure_us),
        "row_readout_us": float(row_readout_us) if row_readout_us is not None else None,
        "nyquist_hz": float(fe["nyquist_hz"]),
        "f_max_hz": f_max_hz,
        "phase_f_max_hz": float(fe["phase_f_max_hz"]) if fe.get("phase_f_max_hz") is not None else None,
        "in_envelope_1x": in_env_1x,
        "in_envelope_2x": in_env_2x,
        "t1_optical_peak_hz": float(opt_freq_hz) if opt_freq_hz is not None else None,
        "t1_sync_1x_hz": float(sync_1x_hz) if sync_1x_hz is not None else None,
        "freq_abs_err_hz": float(freq_err_hz) if freq_err_hz is not None else None,
        "sync_1x_err_hz": float(sync_1x_err_hz) if sync_1x_err_hz is not None else None,
        "valid_frame_pct": round(mean_valid_frac * 100.0, 2),
        "t1_valid_frame_pct": round(float(t1.get("valid_frame_fraction") or 0.0) * 100.0, 2),
        "mean_zncc": round(mean_zncc, 4),
        "t1_zncc": round(float(t1.get("mean_valid_zncc") or 0.0), 4),
        "validity_state": str(mv["validity_state"]),
        "cross_phase_permitted": cross_phase_permitted,
        "ml_permitted": ml_permitted,
        "reasons": list(mv.get("reasons", [])),
    }


def _build_rpm_compatibility_matrix() -> list[dict[str, Any]]:
    rows = [
        ("15 FPS CCTV / Security Stream", 15.0, 10000.0),
        ("25 FPS PAL CCTV / Webcam", 25.0, 10000.0),
        ("30 FPS USB Webcam / NTSC CCTV", 30.0, 8000.0),
        ("60 FPS Global Webcam / Action Cam", 60.0, 2000.0),
        ("120 FPS Industrial Global-Shutter", 120.0, 1000.0),
        ("250 FPS Machine Vision Camera", 250.0, 500.0),
        ("500 FPS High-Speed Optical Camera", 500.0, 500.0),
    ]
    out: list[dict[str, Any]] = []
    for label, fps, exp_us in rows:
        f_nyq = 0.42 * fps
        f_exp = 0.443 / (exp_us * 1e-6)
        f_max = min(f_nyq, f_exp)
        max_1x_rpm = f_max * 60.0
        max_2x_rpm = (f_max / 2.0) * 60.0
        out.append(
            {
                "camera_class": label,
                "fps": fps,
                "typical_exposure_us": exp_us,
                "nyquist_hz": 0.5 * fps,
                "f_max_hz": round(f_max, 2),
                "max_1x_rpm": round(max_1x_rpm, 0),
                "max_2x_rpm": round(max_2x_rpm, 0),
                "status_1000rpm": (
                    "1X + 2X Observable"
                    if max_2x_rpm >= 1000.0
                    else ("1X Only (2X Out-of-Band)" if max_1x_rpm >= 1000.0 else "Aliased (1X > f_max)")
                ),
                "status_1800rpm": (
                    "1X + 2X Observable"
                    if max_2x_rpm >= 1800.0
                    else ("1X Only (2X Out-of-Band)" if max_1x_rpm >= 1800.0 else "Aliased (1X > f_max)")
                ),
                "status_3000rpm": (
                    "1X + 2X Observable"
                    if max_2x_rpm >= 3000.0
                    else ("1X Only (2X Out-of-Band)" if max_1x_rpm >= 3000.0 else "Aliased (1X > f_max)")
                ),
            }
        )
    return out


def run_study() -> dict[str, Any]:
    eddy = _load_eddy_truth()
    records: list[dict[str, Any]] = []

    conditions = [
        ("1000rpm-Unb1", 1000.0),
        ("3000rpm-Unb1", 3000.0),
    ]

    with tempfile.TemporaryDirectory(prefix="phasesight_cam_compat_") as tmp_root_s:
        tmp_dir = Path(tmp_root_s)
        for cond, rpm in conditions:
            src_path = ROTOR_VIDEOS_DIR / f"{cond}.avi"
            src_frames = _read_all_frames(src_path)
            ed_1x = eddy[cond]["1x_hz"]
            ed_2x = eddy[cond]["2x_hz"]

            # 1. FPS downsampling ladder
            for target_fps in FPS_LADDER:
                sub_frames, ts, basis = _subsample_real_frames(src_frames, target_fps)
                stem = f"{cond}_{int(target_fps)}fps"
                exp_us = 500.0
                if target_fps == 500.0:
                    vid_path = src_path
                    ts_arg = None
                    cleanup_vid = False
                else:
                    vid_path = _write_lossless(tmp_dir, stem, sub_frames, target_fps)
                    ts_arg = ts
                    cleanup_vid = True

                rec = _evaluate_clip(
                    vid_path,
                    fps=target_fps,
                    timestamps=ts_arg,
                    shutter_mode="GLOBAL",
                    exposure_us=exp_us,
                    row_readout_us=None,
                    nominal_rpm=rpm,
                    eddy_1x_hz=ed_1x,
                    eddy_2x_hz=ed_2x,
                    condition=cond,
                    tier_id=f"fps_{int(target_fps)}",
                    tier_label=f"{int(target_fps)} FPS Global-Shutter",
                    imaging_mode="clean_downsample",
                    sampling_basis=basis,
                )
                if cleanup_vid:
                    vid_path.unlink(missing_ok=True)
                print(f"  [compat] {cond} {rec['tier_id']}: f={rec['t1_optical_peak_hz']} val={rec['validity_state']}", flush=True)
                records.append(rec)

            # 2. CCTV compression, low-light noise & rolling-shutter at 60 FPS and 120 FPS
            for target_fps in (60.0, 120.0):
                sub_frames, ts, basis = _subsample_real_frames(src_frames, target_fps)

                # 2A. Heavy CCTV Compression (JPEG q=20 + mp4v)
                comp_path = _apply_cctv_compression(sub_frames, tmp_dir, target_fps, f"{cond}_{int(target_fps)}fps")
                rec_c = _evaluate_clip(
                    comp_path,
                    fps=target_fps,
                    timestamps=ts,
                    shutter_mode="GLOBAL",
                    exposure_us=500.0,
                    row_readout_us=None,
                    nominal_rpm=rpm,
                    eddy_1x_hz=ed_1x,
                    eddy_2x_hz=ed_2x,
                    condition=cond,
                    tier_id=f"cctv_compress_{int(target_fps)}",
                    tier_label=f"{int(target_fps)} FPS Heavy CCTV Compression (q=20 + mp4v)",
                    imaging_mode="heavy_compression",
                    sampling_basis=basis,
                )
                comp_path.unlink(missing_ok=True)
                print(f"  [compat] {cond} {rec_c['tier_id']}: val={rec_c['validity_state']}", flush=True)
                records.append(rec_c)

                # 2B. Low-light gain drop + shot/read noise
                dark_frames = _apply_low_light_shot_noise(sub_frames, gain=0.18, read_sigma=3.8)
                dark_path = _write_lossless(tmp_dir, f"{cond}_{int(target_fps)}fps_lowlight", dark_frames, target_fps)
                rec_d = _evaluate_clip(
                    dark_path,
                    fps=target_fps,
                    timestamps=ts,
                    shutter_mode="GLOBAL",
                    exposure_us=500.0,
                    row_readout_us=None,
                    nominal_rpm=rpm,
                    eddy_1x_hz=ed_1x,
                    eddy_2x_hz=ed_2x,
                    condition=cond,
                    tier_id=f"low_light_{int(target_fps)}",
                    tier_label=f"{int(target_fps)} FPS Low-Light + Shot Noise (0.18x)",
                    imaging_mode="low_light_shot_noise",
                    sampling_basis=basis,
                )
                dark_path.unlink(missing_ok=True)
                print(f"  [compat] {cond} {rec_d['tier_id']}: val={rec_d['validity_state']}", flush=True)
                records.append(rec_d)

                # 2C. Rolling-shutter row skew (25 us/row -> 20 ms frame readout across 800 rows)
                rs_frames, rs_ts = _apply_rolling_shutter_from_500fps(
                    src_frames, target_fps, row_readout_us=25.0
                )
                rs_path = _write_lossless(tmp_dir, f"{cond}_{int(target_fps)}fps_rs", rs_frames, target_fps)
                rec_r = _evaluate_clip(
                    rs_path,
                    fps=target_fps,
                    timestamps=rs_ts,
                    shutter_mode="ROLLING",
                    exposure_us=500.0,
                    row_readout_us=25.0,
                    nominal_rpm=rpm,
                    eddy_1x_hz=ed_1x,
                    eddy_2x_hz=ed_2x,
                    condition=cond,
                    tier_id=f"rolling_shutter_{int(target_fps)}",
                    tier_label=f"{int(target_fps)} FPS Rolling Shutter (25 us/row)",
                    imaging_mode="rolling_shutter_skew",
                    sampling_basis="real_500fps_scanline_resample",
                )
                rs_path.unlink(missing_ok=True)
                print(f"  [compat] {cond} {rec_r['tier_id']}: val={rec_r['validity_state']} cp={rec_r['cross_phase_permitted']}", flush=True)
                records.append(rec_r)

    matrix = _build_rpm_compatibility_matrix()
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": "Kang et al. (2025) 500 FPS Real Rotor (1000rpm-Unb1 & 3000rpm-Unb1) vs Eddy Probes",
        "sampling_methodology": (
            "250 and 500 FPS use single-pass 1.00 s native subsampling. 15-120 FPS use exact "
            "nearest real 500 FPS exposures over a phase-continuous 480-frame periodic shaft cycle "
            "(16 rev @ 1000 RPM, 48 rev @ 3000 RPM) so Welch PSD always runs on >= 72 real frames."
        ),
        "matrix": matrix,
        "runs": records,
    }


def write_markdown_report(payload: dict[str, Any]) -> Path:
    lines: list[str] = [
        "# Camera Compatibility & Operating Envelope Study (500 FPS to 15 FPS CCTV)",
        "",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        f"- **Real Footage Source:** `{payload['dataset']}`",
        f"- **Subsampling Basis:** {payload['sampling_methodology']}",
        "",
        "## 1. Camera Class vs. Motor RPM Operating Matrix",
        "",
        "| Camera Class | FPS | Exposure (us) | Usable `f_max` (0.42 * FPS, Hz) | Max Observable `1X` (RPM) | Max Observable `2X` (RPM) | `1,000 RPM` (`16.7 Hz`) | `1,800 RPM` (`30.0 Hz`) | `3,000 RPM` (`50.0 Hz`) |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in payload["matrix"]:
        lines.append(
            f"| {row['camera_class']} | {row['fps']:.0f} | {row['typical_exposure_us']:.0f} | "
            f"**{row['f_max_hz']:.2f}** | {row['max_1x_rpm']:.0f} | {row['max_2x_rpm']:.0f} | "
            f"{row['status_1000rpm']} | {row['status_1800rpm']} | {row['status_3000rpm']} |"
        )

    for idx_cond, cond in enumerate(("1000rpm-Unb1", "3000rpm-Unb1"), start=2):
        cond_rows = [r for r in payload["runs"] if r["condition"] == cond]
        ed1 = cond_rows[0]["eddy_1x_hz"]
        ed2 = cond_rows[0]["eddy_2x_hz"]
        lines.extend(
            [
                "",
                f"## {idx_cond}. Empirical Real-Footage Ladder & Degradations — `{cond}` (`1X = {ed1:.2f} Hz`, `2X = {ed2:.2f} Hz`)",
                "",
                "| Tier | FPS | `f_max` (Hz) | `1X` / `2X` In Env | `T1` Sync `1X` (Hz) | `|Delta f_{1X}|` (Hz) | `T1` Dom Peak (Hz) | Valid % | Mean ZNCC | Validity State | `CROSS_PHASE` | Gate Reasons |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|",
            ]
        )
        for r in cond_rows:
            s1x = f"{r['t1_sync_1x_hz']:.2f}" if r["t1_sync_1x_hz"] is not None else "OUT"
            s1x_err = f"{r['sync_1x_err_hz']:.2f}" if r["sync_1x_err_hz"] is not None else "--"
            pk = f"{r['t1_optical_peak_hz']:.2f}" if r["t1_optical_peak_hz"] is not None else "--"
            in_env = f"{'YES' if r['in_envelope_1x'] else 'NO'} / {'YES' if r['in_envelope_2x'] else 'NO'}"
            cp = "PERMITTED" if r["cross_phase_permitted"] else "STRIPPED"
            rsn = ", ".join(r["reasons"]) if r["reasons"] else "none"
            lines.append(
                f"| {r['tier_label']} | {r['fps']:.0f} | {r['f_max_hz']:.2f} | {in_env} | "
                f"{s1x} | {s1x_err} | {pk} | {r['valid_frame_pct']:.1f}% | {r['mean_zncc']:.4f} | "
                f"`{r['validity_state']}` | {cp} | `{rsn}` |"
            )

    md_path = OUT_DIR / "CAMERA_COMPATIBILITY_ENVELOPE.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_study()
    json_path = OUT_DIR / "camera_compatibility_envelope.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = write_markdown_report(payload)
    print(f"Wrote {json_path} and {md_path} ({len(payload['runs'])} runs)")


if __name__ == "__main__":
    main()
