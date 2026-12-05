#!/usr/bin/env python3
"""Reusable External Accelerometer / Reference Sensor Validation Harness (M5.2).

Validates PhaseSight V2 multi-sensor optical measurements against external physical
reference sensors (Phyphox phone accelerometer CSVs, LADISK / PoliTo multi-channel
accelerometer arrays, or eddy-current displacement CSVs).

Features:
  - Parses generic/Phyphox (`time_s, acc_x, acc_y, acc_z`, `,` or `;` delimited)
    as well as LADISK/PoliTo multi-channel & headerless numeric CSVs.
  - Supports planar 4-point homography JSON, checkerboard intrinsics+extrinsics,
    or serialized CameraCalibration JSON.
  - Converts reference acceleration spectra (`m/s^2`, `g`, `mm/s^2`) or velocity
    spectra (`mm/s`) into displacement (`mm`) and velocity (`mm/s`) PSDs over
    the dynamic usable frequency envelope `[f_min_hz, f_max_hz]`.
  - Aligns optical vs. reference time series via cross-correlation lag search
    (falling back cleanly to spectral peak matching when windows are disjoint).
  - Computes frequency error (Hz & %), amplitude agreement (RMS & 1X/peak mm and
    mm/s), multi-channel ODS MAC when >= 2 matched channels exist, and empirical
    `compute_coverage_report()` metrics (PICP, E_n <= 1.0 fraction, OLS slope)
    across aligned sliding windows or multi-run manifests.
  - Exports JSON + Markdown validation reports under `reports/v2_benchmark/`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Literal, Mapping, Sequence

import cv2
import numpy as np
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.calibration import (  # noqa: E402
    calibrate_camera_intrinsics,
    fit_planar_homography,
)
from phasesight.metrology import (  # noqa: E402
    CoverageReport,
    compute_coverage_report,
)
from phasesight.modal import compute_csd_matrix, compute_mac, extract_ods  # noqa: E402
from phasesight.video import analyse_video_mesh  # noqa: E402
from phasesight.virtual_sensors import CameraCalibration, OdsResult, VirtualSensorSpec  # noqa: E402

QuantityType = Literal["acceleration", "velocity", "displacement"]

DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "v2_benchmark"
_TIME_COL_RE = re.compile(r"^(time|t|timestamp|seconds|time_s|time\s*\(s\))$", re.I)


@dataclass(frozen=True)
class ReferenceTraceSet:
    """Normalized physical reference time series loaded from CSV."""

    timestamps_s: np.ndarray  # shape (N,)
    fs_hz: float
    channel_names: list[str]
    signals_raw: np.ndarray  # shape (C, N) converted to mm/s^2, mm/s, or mm
    quantity: QuantityType
    unit_native: str
    source_format: str


def _detect_delimiter(sample_lines: Sequence[str]) -> str:
    for line in sample_lines:
        if line.count(";") > line.count(",") and line.count(";") >= 1:
            return ";"
        if line.count("\t") > line.count(",") and line.count("\t") >= 1:
            return "\t"
    return ","


def _infer_col_quantity_and_scale(
    col_name: str,
    explicit_quantity: QuantityType | None = None,
    explicit_scale: float | None = None,
) -> tuple[QuantityType, float, str]:
    low = col_name.strip().lower()
    qty: QuantityType | None = explicit_quantity
    scale = explicit_scale
    unit = "native"

    if scale is None:
        if "mm/s^2" in low or "mm/s2" in low:
            scale = 1.0
            unit = "mm/s^2"
            qty = qty or "acceleration"
        elif "m/s^2" in low or "m/s2" in low:
            scale = 1000.0
            unit = "m/s^2"
            qty = qty or "acceleration"
        elif "(g)" in low or re.search(r"(?:^|[_\s])g$", low):
            scale = 9806.65
            unit = "g"
            qty = qty or "acceleration"
        elif "mm/s" in low or "mms-1" in low:
            scale = 1.0
            unit = "mm/s"
            qty = qty or "velocity"
        elif "m/s" in low:
            scale = 1000.0
            unit = "m/s"
            qty = qty or "velocity"
        elif "um" in low or "µm" in low or "micron" in low:
            scale = 1e-3
            unit = "um"
            qty = qty or "displacement"
        elif "mm" in low:
            scale = 1.0
            unit = "mm"
            qty = qty or "displacement"

    if qty is None:
        if "acc" in low or low in ("ax", "ay", "az"):
            qty = "acceleration"
            scale = 1000.0 if scale is None else scale
            unit = "m/s^2" if unit == "native" else unit
        elif "vel" in low or low in ("vx", "vy", "vz"):
            qty = "velocity"
            scale = 1.0 if scale is None else scale
            unit = "mm/s" if unit == "native" else unit
        elif "disp" in low or "dx" in low or "dy" in low or "eddy" in low or "ch" in low:
            qty = "displacement"
            scale = 1.0 if scale is None else scale
            unit = "mm" if unit == "native" else unit
        else:
            qty = "acceleration"
            scale = 1000.0 if scale is None else scale
            unit = "m/s^2" if unit == "native" else unit

    return qty, float(1.0 if scale is None else scale), unit


def load_reference_csv(
    csv_path: str | Path,
    *,
    fs_hz: float | None = None,
    quantity: QuantityType | None = None,
    scale_to_mm_units: float | None = None,
    channel_names: Sequence[str] | None = None,
) -> ReferenceTraceSet:
    """Load Phyphox, LADISK/PoliTo multi-channel, or headerless numeric sensor CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference CSV not found: {path}")

    raw_lines = [
        ln
        for ln in path.read_text(encoding="utf-8-sig").splitlines()
        if ln.strip() and not ln.lstrip().startswith(("#", "//", "%"))
    ]
    if not raw_lines:
        raise ValueError(f"Reference CSV is empty: {path}")

    delim = _detect_delimiter(raw_lines[:10])
    rows = list(csv.reader(raw_lines, delimiter=delim))

    # Determine if first row is a header
    first_row = [c.strip() for c in rows[0]]
    has_header = False
    for cell in first_row:
        try:
            float(cell)
        except ValueError:
            has_header = True
            break

    if has_header:
        headers = first_row
        data_rows = rows[1:]
        src_fmt = "phyphox_or_headered_csv"
    else:
        n_cols = len(first_row)
        headers = [f"ch{i + 1}" for i in range(n_cols)]
        data_rows = rows
        src_fmt = "headerless_multichannel_csv"

    parsed_rows: list[list[float]] = []
    for r in data_rows:
        if not r or len(r) < len(headers):
            continue
        try:
            vals = [float(r[c].strip()) for c in range(len(headers))]
        except ValueError:
            continue
        if all(math.isfinite(v) for v in vals):
            parsed_rows.append(vals)

    if len(parsed_rows) < 8:
        raise ValueError(f"Reference CSV has too few valid numeric rows ({len(parsed_rows)}): {path}")

    mat = np.asarray(parsed_rows, dtype=np.float64)

    # Identify time column if present
    time_idx: int | None = None
    if has_header:
        for idx, name in enumerate(headers):
            norm = re.sub(r"[^a-z0-9_()\s/^-]", "", name.lower()).strip()
            if _TIME_COL_RE.match(norm) or norm.startswith("time"):
                time_idx = idx
                break

    if time_idx is not None:
        t_raw = mat[:, time_idx]
        t_raw = t_raw - t_raw[0]
        dt = np.diff(t_raw)
        pos_dt = dt[dt > 0]
        if pos_dt.size == 0:
            raise ValueError(f"Reference time column is non-increasing in {path}")
        med_dt = float(np.median(pos_dt))
        eff_fs = float(fs_hz) if fs_hz is not None and fs_hz > 0 else (1.0 / med_dt)
        sig_cols = [i for i in range(mat.shape[1]) if i != time_idx]
    else:
        if fs_hz is None or fs_hz <= 0:
            raise ValueError(
                f"Headerless CSV without a time column requires explicit positive fs_hz: {path}"
            )
        eff_fs = float(fs_hz)
        t_raw = np.arange(mat.shape[0], dtype=np.float64) / eff_fs
        sig_cols = list(range(mat.shape[1]))

    if not sig_cols:
        raise ValueError(f"No signal columns found in {path}")

    # Filter out absolute acceleration magnitude column unless it's the only column
    selected_cols = list(sig_cols)
    if len(sig_cols) > 1:
        non_abs = [
            i for i in sig_cols
            if "absolute" not in headers[i].lower() and "|a|" not in headers[i].lower()
        ]
        if non_abs:
            selected_cols = non_abs

    if channel_names:
        wanted = set(channel_names)
        matched = [i for i in sig_cols if headers[i] in wanted]
        if not matched:
            raise ValueError(f"Requested reference channels {channel_names} not found in {headers}")
        selected_cols = matched

    # Resample onto strict uniform timebase
    n_u = int(max(8, round((t_raw[-1] - t_raw[0]) * eff_fs))) + 1
    if len(t_raw) == n_u and np.allclose(np.diff(t_raw), 1.0 / eff_fs, rtol=1e-3):
        t_u = t_raw
        interp_signals = np.column_stack([mat[:, i] for i in selected_cols]).T
    else:
        t_u = np.linspace(float(t_raw[0]), float(t_raw[-1]), n_u, dtype=np.float64)
        eff_fs = (n_u - 1) / max(float(t_raw[-1] - t_raw[0]), 1e-9)
        interp_signals = np.vstack([np.interp(t_u, t_raw, mat[:, i]) for i in selected_cols])

    # Apply unit conversion consistently across selected channels
    out_names = [headers[i] for i in selected_cols]
    qty0, scale0, unit0 = _infer_col_quantity_and_scale(
        out_names[0],
        explicit_quantity=quantity,
        explicit_scale=scale_to_mm_units,
    )
    scaled_signals = np.empty_like(interp_signals, dtype=np.float64)
    for k, name in enumerate(out_names):
        _, sk, _ = _infer_col_quantity_and_scale(
            name,
            explicit_quantity=qty0,
            explicit_scale=scale_to_mm_units,
        )
        scaled_signals[k] = interp_signals[k] * sk

    return ReferenceTraceSet(
        timestamps_s=t_u,
        fs_hz=float(eff_fs),
        channel_names=out_names,
        signals_raw=scaled_signals,
        quantity=qty0,
        unit_native=unit0,
        source_format=src_fmt,
    )


def resolve_calibration_from_spec(
    cal_spec: Mapping[str, Any] | Path | str | None,
    *,
    video_path: Path | None = None,
) -> CameraCalibration | None:
    """Resolve planar/intrinsics calibration from JSON spec or file path."""
    if cal_spec is None:
        return None
    if isinstance(cal_spec, (str, Path)):
        p = Path(cal_spec)
        if not p.is_file():
            raise FileNotFoundError(f"Calibration file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = dict(cal_spec)

    if "h_px_to_mm" in data:
        return CameraCalibration.from_dict(data)

    intr = None
    if data.get("board_size") is not None and data.get("square_size_mm") is not None:
        board = (int(data["board_size"][0]), int(data["board_size"][1]))
        sq_mm = float(data["square_size_mm"])
        frames_gray: list[np.ndarray] = []
        if data.get("frame_paths"):
            for fp in data["frame_paths"]:
                img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    frames_gray.append(img)
        elif video_path is not None and video_path.is_file():
            cap = cv2.VideoCapture(str(video_path))
            stride = max(1, int(data.get("frame_stride", 10)))
            max_views = int(data.get("max_views", 20))
            idx = 0
            while cap.isOpened() and len(frames_gray) < max_views:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    frames_gray.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                idx += 1
            cap.release()
        if frames_gray:
            intr = calibrate_camera_intrinsics(
                frames_gray,
                board_size=board,
                square_size_mm=sq_mm,
                camera_id=str(data.get("camera_id", "ref_cam")),
                calibration_id=str(data.get("calibration_id", "cal_intr")),
            )

    if "image_points_px" in data and "world_points_mm" in data:
        return fit_planar_homography(
            image_points_px=np.asarray(data["image_points_px"], dtype=np.float64),
            world_points_mm=np.asarray(data["world_points_mm"], dtype=np.float64),
            calibration_id=str(data.get("calibration_id", "cal_planar_ref")),
            intrinsics=intr,
            max_reprojection_rmse_px=float(data.get("max_reprojection_rmse_px", 1.5)),
            physical_scale_rel_unc=float(data.get("physical_scale_rel_unc", 0.01)),
            plane_label=str(data.get("plane_label", "reference_plane")),
        )

    if data.get("scale_mm_per_px") is not None:
        w = int(data.get("width", 640))
        h = int(data.get("height", 480))
        s = float(data["scale_mm_per_px"])
        pts_px = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
        return fit_planar_homography(
            image_points_px=pts_px,
            world_points_mm=pts_px * s,
            calibration_id=str(data.get("calibration_id", "cal_scalar_equiv")),
            physical_scale_rel_unc=float(data.get("physical_scale_rel_unc", 0.02)),
            plane_label="scalar_scale_plane",
        )

    raise ValueError("Unsupported calibration JSON schema")


def integrate_reference_to_displacement_mm(
    signal_arr: np.ndarray,
    fs_hz: float,
    quantity: QuantityType,
    f_min_hz: float,
    f_max_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw accel/vel/disp signal into band-limited displacement (mm) & velocity (mm/s)."""
    x = np.asarray(signal_arr, dtype=np.float64)
    x = x - float(np.mean(x))
    n = len(x)
    if n < 8 or fs_hz <= 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    # Smooth reflect padding + cosine edge window avoids circular wraparound ringing
    # and prevents 1/omega^2 low-frequency blow-up near record boundaries.
    pad = min(n - 1, max(16, int(round(1.5 * fs_hz)))) if n > 16 else 0
    if pad > 0:
        x_pad = np.pad(x, (pad, pad), mode="reflect")
        x_pad = x_pad - float(np.mean(x_pad))
        taper = signal.windows.tukey(len(x_pad), alpha=0.10)
        x_win = x_pad * taper
    else:
        x_win = x

    n_tot = len(x_win)
    freqs = np.fft.rfftfreq(n_tot, d=1.0 / fs_hz)
    spec = np.fft.rfft(x_win)

    f_lo = max(f_min_hz, 1e-6)
    f_hi = min(f_max_hz, 0.49 * fs_hz)
    # Smooth 4th-order Butterworth-like frequency taper at f_lo to suppress Gibbs ringing
    ratio_lo = np.where(freqs > 0.0, f_lo / np.maximum(freqs, 1e-12), 1e6)
    hp_gain = np.where(freqs >= f_lo, 1.0 / (1.0 + 0.1 * (ratio_lo ** 4)), 0.0)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    omega = 2.0 * math.pi * freqs

    disp_spec = np.zeros_like(spec, dtype=np.complex128)
    vel_spec = np.zeros_like(spec, dtype=np.complex128)

    if quantity == "acceleration":
        disp_spec[band] = (-spec[band] / (omega[band] ** 2)) * hp_gain[band]
        vel_spec[band] = (spec[band] / (1j * omega[band])) * hp_gain[band]
    elif quantity == "velocity":
        vel_spec[band] = spec[band] * hp_gain[band]
        disp_spec[band] = (spec[band] / (1j * omega[band])) * hp_gain[band]
    else:
        disp_spec[band] = spec[band] * hp_gain[band]
        vel_spec[band] = ((1j * omega[band]) * spec[band]) * hp_gain[band]

    disp_full = np.fft.irfft(disp_spec, n=n_tot)
    vel_full = np.fft.irfft(vel_spec, n=n_tot)
    if pad > 0:
        disp_mm = disp_full[pad : pad + n]
        vel_mm_s = vel_full[pad : pad + n]
    else:
        disp_mm = disp_full
        vel_mm_s = vel_full

    # Zero-phase highpass removes any residual sub-f_min ramp introduced by windowing
    if n >= 24 and 0.0 < f_lo < 0.45 * fs_hz:
        sos = signal.butter(4, f_lo / (0.5 * fs_hz), btype="highpass", output="sos")
        disp_mm = signal.sosfiltfilt(sos, disp_mm - float(np.mean(disp_mm)))
        vel_mm_s = signal.sosfiltfilt(sos, vel_mm_s - float(np.mean(vel_mm_s)))

    return np.asarray(disp_mm, dtype=np.float64), np.asarray(vel_mm_s, dtype=np.float64)


def reference_psd_metrics(
    signal_arr: np.ndarray,
    fs_hz: float,
    quantity: QuantityType,
    f_min_hz: float,
    f_max_hz: float,
    *,
    nperseg: int = 256,
) -> dict[str, Any]:
    """Convert reference accel/vel/disp into band-limited displacement/velocity Welch PSDs."""
    disp_mm, vel_mm_s = integrate_reference_to_displacement_mm(
        signal_arr,
        fs_hz,
        quantity,
        f_min_hz,
        f_max_hz,
    )
    seg_len = min(int(nperseg), len(disp_mm))
    if seg_len < 16:
        raise ValueError(f"Reference signal too short ({len(disp_mm)} samples) for spectral analysis")
    freqs, psd_disp_raw = signal.welch(
        disp_mm,
        fs=fs_hz,
        window="hann",
        nperseg=seg_len,
        noverlap=seg_len // 2,
        detrend="constant",
        average="mean",
        scaling="density",
    )
    _, psd_vel_raw = signal.welch(
        vel_mm_s,
        fs=fs_hz,
        window="hann",
        nperseg=seg_len,
        noverlap=seg_len // 2,
        detrend="constant",
        average="mean",
        scaling="density",
    )
    band = (freqs >= max(f_min_hz, 1e-6)) & (freqs <= min(f_max_hz, 0.49 * fs_hz))
    psd_disp = np.where(band, psd_disp_raw, 0.0)
    psd_vel = np.where(band, psd_vel_raw, 0.0)

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    band_idx = np.flatnonzero(band)
    if band_idx.size == 0:
        return {
            "freqs_hz": freqs,
            "psd_disp_mm2_hz": psd_disp,
            "psd_vel_mm2_s2_hz": psd_vel,
            "dominant_freq_hz": 0.0,
            "rms_disp_mm": 0.0,
            "rms_vel_mm_s": 0.0,
            "peak_amp_disp_mm": 0.0,
        }

    pk_local = int(band_idx[np.argmax(psd_disp[band_idx])])
    dom_freq = float(freqs[pk_local])
    # 3-point quadratic interpolation in log-PSD inside passband for sub-bin accuracy
    if pk_local - 1 >= int(band_idx[0]) and pk_local + 1 <= int(band_idx[-1]):
        p0, p1, p2 = psd_disp[pk_local - 1], psd_disp[pk_local], psd_disp[pk_local + 1]
        if p0 > 0.0 and p1 > 0.0 and p2 > 0.0:
            y0, y1, y2 = math.log(p0), math.log(p1), math.log(p2)
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))
                dom_freq = float(freqs[pk_local] + delta * df)

    rms_disp = float(math.sqrt(max(0.0, float(np.sum(psd_disp[band_idx]) * df))))
    rms_vel = float(math.sqrt(max(0.0, float(np.sum(psd_vel[band_idx]) * df))))

    # Integrate peak +/- 2 df lobe to obtain narrowband sinusoid amplitude sqrt(2 * P_band)
    lo = max(int(band_idx[0]), pk_local - 2)
    hi = min(int(band_idx[-1]) + 1, pk_local + 3)
    p_lobe = float(np.sum(psd_disp[lo:hi]) * df)
    peak_amp = float(math.sqrt(max(0.0, 2.0 * p_lobe)))

    return {
        "freqs_hz": freqs,
        "psd_disp_mm2_hz": psd_disp,
        "psd_vel_mm2_s2_hz": psd_vel,
        "dominant_freq_hz": dom_freq,
        "rms_disp_mm": rms_disp,
        "rms_vel_mm_s": rms_vel,
        "peak_amp_disp_mm": peak_amp,
    }


def _extract_optical_channel_1d(
    mesh_result: Mapping[str, Any],
    sensor_idx_in_targets: int,
    sensor_summary: Mapping[str, Any],
    ref_trace: np.ndarray,
    t_opt: np.ndarray,
    t_ref: np.ndarray,
    f_min_hz: float,
    f_max_hz: float,
) -> tuple[np.ndarray, str]:
    """Select dominant calibrated displacement axis (mm, falling back to px if uncalibrated)."""
    disp_mm = mesh_result.get("disp_mm")
    comp_px = mesh_result.get("ego_compensated_px")
    if disp_mm is not None and sensor_idx_in_targets < len(disp_mm):
        arr_2d = np.asarray(disp_mm[sensor_idx_in_targets], dtype=np.float64)
        units = "mm"
    elif comp_px is not None and sensor_idx_in_targets < len(comp_px):
        arr_2d = np.asarray(comp_px[sensor_idx_in_targets], dtype=np.float64)
        units = "px"
    else:
        return np.zeros(len(t_opt), dtype=np.float64), "px"

    valid = np.all(np.isfinite(arr_2d), axis=1)
    if np.count_nonzero(valid) < 4:
        return np.zeros(len(t_opt), dtype=np.float64), units

    interp_xy = np.empty_like(arr_2d, dtype=np.float64)
    idx_all = np.arange(len(arr_2d))
    for ax in (0, 1):
        interp_xy[:, ax] = np.interp(idx_all, idx_all[valid], arr_2d[valid, ax])
        interp_xy[:, ax] -= float(np.mean(interp_xy[:, ax]))

    # Choose primary axis from summary or variance (preserve true physical direction/polarity!)
    x_rms = (sensor_summary.get("x_axis") or {}).get("rms_displacement_px", 0.0) or 0.0
    y_rms = (sensor_summary.get("y_axis") or {}).get("rms_displacement_px", 0.0) or 0.0
    sig_1d = interp_xy[:, 0] if x_rms >= y_rms else interp_xy[:, 1]

    # Band-limit to [f_min_hz, f_max_hz] matching reference integration band
    fs_opt = (len(t_opt) - 1) / max(float(t_opt[-1] - t_opt[0]), 1e-9) if len(t_opt) > 1 else 30.0
    disp_opt, _ = integrate_reference_to_displacement_mm(
        sig_1d, fs_opt, "displacement", f_min_hz, f_max_hz
    )
    return disp_opt, units


def estimate_time_alignment_lag_s(
    t_opt: np.ndarray,
    y_opt: np.ndarray,
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    *,
    max_lag_s: float = 2.0,
) -> tuple[float, float]:
    """Estimate reference offset dt (ref_shifted_t = t_ref - dt) by cross-correlation."""
    if len(t_opt) < 16 or len(t_ref) < 16:
        return 0.0, 0.0
    fs_opt = (len(t_opt) - 1) / max(float(t_opt[-1] - t_opt[0]), 1e-9)
    t_lo = float(t_opt[0])
    t_hi = min(float(t_opt[-1]), float(t_ref[-1]))
    if t_hi <= t_lo + 0.25:
        return 0.0, 0.0

    t_grid = np.arange(t_lo, t_hi, 1.0 / fs_opt, dtype=np.float64)
    if len(t_grid) < 16:
        return 0.0, 0.0

    o = np.interp(t_grid, t_opt, y_opt)
    r = np.interp(t_grid, t_ref, y_ref)
    o = o - np.mean(o)
    r = r - np.mean(r)
    denom = float(np.linalg.norm(o) * np.linalg.norm(r))
    if denom <= 1e-18:
        return 0.0, 0.0

    corr = signal.correlate(r, o, mode="full") / denom
    lags = signal.correlation_lags(len(r), len(o), mode="full") / fs_opt
    valid_lag = np.abs(lags) <= max_lag_s
    if not np.any(valid_lag):
        return 0.0, 0.0
    sub_corr = corr[valid_lag]
    sub_lags = lags[valid_lag]
    best_i = int(np.argmax(sub_corr))
    return float(sub_lags[best_i]), float(max(0.0, sub_corr[best_i]))


def _window_amplitudes_and_coverage(
    t_common: np.ndarray,
    opt_traces: np.ndarray,  # (C, N)
    ref_traces: np.ndarray,  # (C, N)
    u95_per_channel: Sequence[float],
    min_trials: int = 30,
) -> tuple[list[float], list[float], list[float], CoverageReport | None]:
    """Slice overlapping aligned traces into windows and compute compute_coverage_report()."""
    n = t_common.size
    if n < 32:
        return [], [], [], None

    # Partition into overlapping windows to gather empirical RMS / peak comparisons
    n_channels = opt_traces.shape[0]
    target_windows = max(min_trials, 32)
    win_len = max(16, min(n // 2, n // max(1, target_windows // max(1, n_channels))))
    hop = max(4, (n - win_len) // max(1, (target_windows // max(1, n_channels))))

    y_opt_list: list[float] = []
    y_ref_list: list[float] = []
    u95_list: list[float] = []

    for c in range(n_channels):
        u_c = max(float(u95_per_channel[c]), 1e-6)
        start = 0
        while start + win_len <= n:
            seg_o = opt_traces[c, start : start + win_len]
            seg_r = ref_traces[c, start : start + win_len]
            seg_o = seg_o - float(np.mean(seg_o))
            seg_r = seg_r - float(np.mean(seg_r))
            rms_o = float(np.sqrt(np.mean(seg_o ** 2)))
            rms_r = float(np.sqrt(np.mean(seg_r ** 2)))
            y_opt_list.append(rms_o)
            y_ref_list.append(rms_r)
            u95_list.append(u_c)
            start += hop

    if len(y_opt_list) < 2:
        return y_opt_list, y_ref_list, u95_list, None

    rep = compute_coverage_report(
        y_opt_list,
        y_ref_list,
        u95_list,
        min_trials=min_trials,
    )
    return y_opt_list, y_ref_list, u95_list, rep


def validate_video_against_reference(
    video_path: str | Path,
    sensors: Sequence[VirtualSensorSpec],
    reference_csv: str | Path,
    *,
    calibration: CameraCalibration | Mapping[str, Any] | Path | str | None = None,
    channel_map: Mapping[str, str] | None = None,
    fps_override: float | None = None,
    ref_fs_hz: float | None = None,
    ref_quantity: QuantityType | None = None,
    ref_scale: float | None = None,
    nperseg: int = 128,
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "GLOBAL",
    exposure_us: float | None = 500.0,
    row_readout_us: float | None = None,
    nominal_rpm: float | None = None,
    min_zncc: float = 0.75,
    min_trials_coverage: int = 30,
) -> dict[str, Any]:
    """Run full V2 optical tracking and validate quantitatively against external reference CSV."""
    vid = Path(video_path)
    if isinstance(calibration, CameraCalibration):
        cal_obj: CameraCalibration | None = calibration
    else:
        cal_obj = resolve_calibration_from_spec(calibration, video_path=vid)

    ref_set = load_reference_csv(
        reference_csv,
        fs_hz=ref_fs_hz,
        quantity=ref_quantity,
        scale_to_mm_units=ref_scale,
    )

    mesh_res = analyse_video_mesh(
        vid,
        sensors,
        fps_override=fps_override,
        nperseg=nperseg,
        min_zncc=min_zncc,
        shutter_mode=shutter_mode,
        exposure_us=exposure_us,
        row_readout_us=row_readout_us,
        calibration=cal_obj,
        nominal_rpm=nominal_rpm,
    )

    freq_env = mesh_res["frequency_envelope"]
    f_min_hz = float(freq_env["f_min_hz"])
    f_max_hz = float(freq_env["f_max_hz"])

    ts = mesh_res["timeseries"]
    t_opt = np.asarray(ts.timestamps_s, dtype=np.float64)
    if len(t_opt) > 0:
        t_opt = t_opt - t_opt[0]

    target_ids = list(mesh_res["target_sensor_ids"])
    sensor_by_id = {s["spec"]["sensor_id"]: s for s in mesh_res["sensors"]}
    budgets = mesh_res["uncertainty_budgets"]
    ods_units = mesh_res.get("ods_units") or "px"

    # Match optical target sensors to reference channels
    matched_pairs: list[tuple[str, int, str, int]] = []
    for t_idx, sid in enumerate(target_ids):
        if channel_map is not None:
            if sid not in channel_map:
                continue
            ref_name = channel_map[sid]
            if ref_name not in ref_set.channel_names:
                raise ValueError(
                    f"Mapped reference channel '{ref_name}' not found in {ref_set.channel_names}"
                )
            ref_idx = ref_set.channel_names.index(ref_name)
        elif t_idx < len(ref_set.channel_names):
            ref_idx = t_idx
            ref_name = ref_set.channel_names[ref_idx]
        else:
            break
        matched_pairs.append((sid, t_idx, ref_name, ref_idx))

    if not matched_pairs:
        raise ValueError("No optical target sensors could be paired with reference CSV channels")

    per_channel_reports: list[dict[str, Any]] = []
    aligned_opt_traces: list[np.ndarray] = []
    aligned_ref_traces: list[np.ndarray] = []
    u95_for_cov: list[float] = []

    # Integrate all matched reference channels and extract band-limited optical signals
    ref_disp_by_pair: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    opt_disp_by_pair: list[tuple[np.ndarray, str]] = []

    fs_opt_est = float(mesh_res["fps_used"])
    df_target = fs_opt_est / max(int(nperseg), 32)
    ref_nperseg_target = max(64, int(round(ref_set.fs_hz / max(df_target, 1e-3))))

    ref_lags: list[tuple[float, float]] = []
    for sid, t_idx, _, ref_idx in matched_pairs:
        ref_disp_mm, ref_vel_mm_s = integrate_reference_to_displacement_mm(
            ref_set.signals_raw[ref_idx],
            ref_set.fs_hz,
            ref_set.quantity,
            f_min_hz,
            f_max_hz,
        )
        ref_psd = reference_psd_metrics(
            ref_set.signals_raw[ref_idx],
            ref_set.fs_hz,
            ref_set.quantity,
            f_min_hz,
            f_max_hz,
            nperseg=min(ref_nperseg_target, max(32, len(ref_disp_mm) // 2)),
        )
        opt_disp, opt_units = _extract_optical_channel_1d(
            mesh_res,
            t_idx,
            sensor_by_id[sid],
            ref_disp_mm,
            t_opt,
            ref_set.timestamps_s,
            f_min_hz,
            f_max_hz,
        )
        lag_s, corr_score = estimate_time_alignment_lag_s(
            t_opt, opt_disp, ref_set.timestamps_s, ref_disp_mm
        )
        ref_lags.append((lag_s, corr_score))
        ref_disp_by_pair.append((ref_disp_mm, ref_vel_mm_s, ref_psd))
        opt_disp_by_pair.append((opt_disp, opt_units))

    # Shared alignment lag from highest-correlation channel (fallback 0.0 if uncorrelated)
    best_lag_idx = int(np.argmax([sc for _, sc in ref_lags]))
    best_lag_s, best_corr = ref_lags[best_lag_idx]
    t_ref_aligned = ref_set.timestamps_s - best_lag_s

    t_start = max(float(t_opt[0]), float(t_ref_aligned[0]))
    t_end = min(float(t_opt[-1]), float(t_ref_aligned[-1]))
    fs_opt = float(mesh_res["fps_used"])
    t_common = (
        np.arange(t_start, t_end, 1.0 / fs_opt, dtype=np.float64)
        if t_end > t_start + 0.1
        else t_opt
    )

    for k, (sid, _, ref_name, _) in enumerate(matched_pairs):
        ref_disp_mm, _, ref_psd = ref_disp_by_pair[k]
        opt_disp, opt_units = opt_disp_by_pair[k]

        s_info = sensor_by_id[sid]
        x_ax = s_info.get("x_axis") or {}
        y_ax = s_info.get("y_axis") or {}
        dom_ax = x_ax if (x_ax.get("rms_displacement_px", 0.0) >= y_ax.get("rms_displacement_px", 0.0)) else y_ax

        opt_dom_freq = dom_ax.get("dominant_frequency_hz")
        ref_dom_freq = ref_psd["dominant_freq_hz"]
        freq_err_hz = (
            abs(float(opt_dom_freq) - float(ref_dom_freq))
            if opt_dom_freq is not None and ref_dom_freq > 0
            else None
        )
        freq_err_pct = (
            (freq_err_hz / ref_dom_freq * 100.0)
            if freq_err_hz is not None and ref_dom_freq > 0
            else None
        )

        # Compute optical RMS amplitude over common band-limited window
        o_common = np.interp(t_common, t_opt, opt_disp)
        r_common = np.interp(t_common, t_ref_aligned, ref_disp_mm)
        o_common = o_common - float(np.mean(o_common))
        r_common = r_common - float(np.mean(r_common))

        opt_rms_window = float(np.sqrt(np.mean(o_common ** 2)))
        ref_rms_window = float(np.sqrt(np.mean(r_common ** 2)))
        opt_vel_rms = (
            opt_rms_window * (2.0 * math.pi * float(opt_dom_freq))
            if opt_dom_freq is not None
            else None
        )
        ref_vel_rms = ref_psd["rms_vel_mm_s"]

        amp_ratio = (
            opt_rms_window / ref_rms_window
            if ref_rms_window > 1e-9
            else None
        )
        amp_rel_err_pct = (
            abs(opt_rms_window - ref_rms_window) / ref_rms_window * 100.0
            if ref_rms_window > 1e-9
            else None
        )

        bud = budgets.get(sid) or {}
        u95_disp_mm = bud.get("u_expanded_95_disp_mm")
        if u95_disp_mm is None or u95_disp_mm <= 0:
            # Fallback nominal pixel GUM proxy in pixel mode so coverage report can flag uncalibrated state
            u95_cov = max(float(bud.get("u_tracking_px", 0.05)) * float(bud.get("k_factor", 2.0)), 1e-4)
        else:
            u95_cov = float(u95_disp_mm)

        aligned_opt_traces.append(o_common)
        aligned_ref_traces.append(r_common)
        u95_for_cov.append(u95_cov)

        per_channel_reports.append(
            {
                "optical_sensor_id": sid,
                "reference_channel": ref_name,
                "optical_units": opt_units,
                "optical_dominant_freq_hz": float(opt_dom_freq) if opt_dom_freq is not None else None,
                "reference_dominant_freq_hz": float(ref_dom_freq),
                "freq_error_hz": float(freq_err_hz) if freq_err_hz is not None else None,
                "freq_error_pct": float(freq_err_pct) if freq_err_pct is not None else None,
                "optical_rms_disp": float(opt_rms_window),
                "reference_rms_disp_mm": float(ref_rms_window),
                "reference_peak_amp_mm": float(ref_psd["peak_amp_disp_mm"]),
                "optical_rms_vel_mm_s": float(opt_vel_rms) if opt_vel_rms is not None and opt_units == "mm" else None,
                "reference_rms_vel_mm_s": float(ref_vel_rms),
                "amplitude_ratio_opt_over_ref": float(amp_ratio) if amp_ratio is not None else None,
                "amplitude_rel_error_pct": float(amp_rel_err_pct) if amp_rel_err_pct is not None else None,
                "u_expanded_95_disp_mm": float(u95_disp_mm) if u95_disp_mm is not None else None,
                "valid_frame_fraction": float(s_info["valid_frame_fraction"]),
                "dof_mode": s_info["spec"]["dof_mode"],
            }
        )

    # Multi-channel ODS MAC against aligned reference accelerometer/displacement array
    ods_mac: float | None = None
    ods_query_freq_hz: float | None = None
    optical_ods_dict: dict[str, Any] | None = None
    reference_ods_dict: dict[str, Any] | None = None

    if len(matched_pairs) >= 2 and len(t_common) >= max(32, nperseg):
        opt_stack = np.vstack(aligned_opt_traces)  # (C, N)
        ref_stack = np.vstack(aligned_ref_traces)  # (C, N)
        paired_ids = [sid for sid, _, _, _ in matched_pairs]
        seg = min(int(nperseg), len(t_common) // 2)
        if seg >= 16:
            csd_opt = compute_csd_matrix(
                opt_stack,
                fs_hz=fs_opt,
                sensor_ids=paired_ids,
                nperseg=seg,
            )
            csd_ref = compute_csd_matrix(
                ref_stack,
                fs_hz=fs_opt,
                sensor_ids=paired_ids,
                nperseg=seg,
            )
            band_ref = (csd_ref.freqs_hz >= f_min_hz) & (csd_ref.freqs_hz <= f_max_hz)
            if np.any(band_ref):
                b_idx = np.flatnonzero(band_ref)
                pk = int(b_idx[np.argmax(np.sum(csd_ref.psd_matrix[b_idx], axis=1))])
                ods_query_freq_hz = float(csd_ref.freqs_hz[pk])
                opt_ods = extract_ods(
                    csd_opt,
                    ods_query_freq_hz,
                    reference_sensor_id=paired_ids[0],
                    min_coherence=0.5,
                )
                ref_ods = extract_ods(
                    csd_ref,
                    ods_query_freq_hz,
                    reference_sensor_id=paired_ids[0],
                    min_coherence=0.5,
                )
                ods_mac = float(compute_mac(opt_ods, ref_ods))
                optical_ods_dict = opt_ods.to_dict()
                reference_ods_dict = ref_ods.to_dict()

    # Windowed empirical coverage report via phasesight.metrology.compute_coverage_report
    cov_report: CoverageReport | None = None
    if ods_units == "mm" and aligned_opt_traces:
        _, _, _, cov_report = _window_amplitudes_and_coverage(
            t_common,
            np.vstack(aligned_opt_traces),
            np.vstack(aligned_ref_traces),
            u95_for_cov,
            min_trials=min_trials_coverage,
        )

    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "video": str(vid),
        "reference_csv": str(reference_csv),
        "reference_format": ref_set.source_format,
        "reference_quantity": ref_set.quantity,
        "reference_unit_native": ref_set.unit_native,
        "reference_fs_hz": float(ref_set.fs_hz),
        "optical_fps_used": float(mesh_res["fps_used"]),
        "frames_analysed": int(mesh_res["frames_analysed"]),
        "ods_units": ods_units,
        "calibration_state": mesh_res["measurement_validity"]["calibration_state"],
        "validity_state": mesh_res["measurement_validity"]["validity_state"],
        "uncertainty_state": mesh_res["measurement_validity"]["uncertainty_state"],
        "frequency_envelope": freq_env,
        "time_alignment_lag_s": float(best_lag_s),
        "time_alignment_xcorr": float(best_corr),
        "channels": per_channel_reports,
        "ods_mac": ods_mac,
        "ods_query_freq_hz": ods_query_freq_hz,
        "optical_ods": optical_ods_dict,
        "reference_ods": reference_ods_dict,
        "coverage_report": cov_report.to_dict() if cov_report is not None else None,
    }


def validate_batch_manifest(manifest_path: str | Path, min_trials: int = 30) -> dict[str, Any]:
    """Validate a manifest of multiple video + reference CSV trials and compute pooled coverage."""
    mpath = Path(manifest_path)
    items = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Batch manifest must be a non-empty JSON list")

    runs: list[dict[str, Any]] = []
    y_opt: list[float] = []
    y_ref: list[float] = []
    u95: list[float] = []

    for entry in items:
        specs = [VirtualSensorSpec.from_dict(sp) for sp in entry["sensors"]]
        rep = validate_video_against_reference(
            entry["video_path"],
            specs,
            entry["reference_csv"],
            calibration=entry.get("calibration"),
            channel_map=entry.get("channel_map"),
            fps_override=entry.get("fps_override"),
            ref_fs_hz=entry.get("ref_fs_hz"),
            ref_quantity=entry.get("ref_quantity"),
            ref_scale=entry.get("ref_scale"),
            nperseg=int(entry.get("nperseg", 128)),
            shutter_mode=entry.get("shutter_mode", "GLOBAL"),
            exposure_us=entry.get("exposure_us", 500.0),
            row_readout_us=entry.get("row_readout_us"),
            nominal_rpm=entry.get("nominal_rpm"),
            min_zncc=float(entry.get("min_zncc", 0.75)),
            min_trials_coverage=min_trials,
        )
        runs.append(rep)
        for ch in rep["channels"]:
            if ch["optical_units"] == "mm" and ch["u_expanded_95_disp_mm"]:
                y_opt.append(float(ch["optical_rms_disp"]))
                y_ref.append(float(ch["reference_rms_disp_mm"]))
                u95.append(float(ch["u_expanded_95_disp_mm"]))

    pooled_cov = (
        compute_coverage_report(y_opt, y_ref, u95, min_trials=min_trials).to_dict()
        if len(y_opt) >= 2
        else None
    )
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest": str(mpath),
        "n_runs": len(runs),
        "pooled_coverage": pooled_cov,
        "runs": runs,
    }


def render_validation_markdown(report: Mapping[str, Any]) -> str:
    """Format validation JSON result as an audit-ready Markdown summary."""
    lines = [
        "# PhaseSight V2 External Reference Validation Report",
        "",
        f"- **Generated:** `{report.get('generated_at', '')}`",
        f"- **Video:** `{report.get('video', '')}` (`{report.get('frames_analysed', 0)}` frames @ `{report.get('optical_fps_used', 0):.2f} Hz`)",
        f"- **Reference CSV:** `{report.get('reference_csv', '')}` ({report.get('reference_quantity', '')}, `{report.get('reference_fs_hz', 0):.2f} Hz`)",
        f"- **Metrology Status:** `{report.get('validity_state')}` · Calibration: `{report.get('calibration_state')}` · Uncertainty: `{report.get('uncertainty_state')}`",
        f"- **Cross-Correlation Alignment:** `dt = {report.get('time_alignment_lag_s', 0.0):+.4f} s` (`|r| = {report.get('time_alignment_xcorr', 0.0):.3f}`)",
        "",
        "## Per-Channel Comparison",
        "",
        "| Optical Sensor | Ref Channel | Opt Freq (Hz) | Ref Freq (Hz) | Freq Err (%) | Opt RMS | Ref RMS (mm) | Amp Ratio | U95 (mm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ch in report.get("channels", []):
        ofreq = f"{ch['optical_dominant_freq_hz']:.3f}" if ch.get("optical_dominant_freq_hz") is not None else "--"
        ferr = f"{ch['freq_error_pct']:.2f}%" if ch.get("freq_error_pct") is not None else "--"
        or_str = f"{ch['optical_rms_disp']:.4f} {ch['optical_units']}"
        ar_str = f"{ch['amplitude_ratio_opt_over_ref']:.3f}" if ch.get("amplitude_ratio_opt_over_ref") is not None else "--"
        u_str = f"{ch['u_expanded_95_disp_mm']:.4f}" if ch.get("u_expanded_95_disp_mm") is not None else "--"
        lines.append(
            f"| {ch['optical_sensor_id']} | {ch['reference_channel']} | {ofreq} | {ch['reference_dominant_freq_hz']:.3f} | {ferr} | {or_str} | {ch['reference_rms_disp_mm']:.4f} | {ar_str} | {u_str} |"
        )

    if report.get("ods_mac") is not None:
        lines.extend(
            [
                "",
                "## Spatial ODS Modal Assurance Criterion (MAC)",
                "",
                f"- **Query Frequency:** `{report['ods_query_freq_hz']:.3f} Hz`",
                f"- **ODS MAC (Optical vs. Reference Array):** **`{report['ods_mac']:.4f}`**",
            ]
        )

    cov = report.get("coverage_report")
    if cov:
        lines.extend(
            [
                "",
                "## GUM Empirical Coverage (`compute_coverage_report`)",
                "",
                f"- **Window Trials (`N`):** `{cov['n_trials']}`",
                f"- **Empirical 95% PICP:** `{cov['picp']:.3f}` (target `[0.90, 0.98]`)",
                f"- **$E_n \\le 1.0$ Pass Fraction:** `{cov['en_pass_fraction']:.3f}` (target `>= 0.90`)",
                f"- **OLS Calibration Slope / $R^2$:** `{cov['ols_slope']:.3f}` / `{cov['ols_r2']:.3f}`",
                f"- **Recommended State:** `{cov['recommended_uncertainty_state']}`",
            ]
        )
        if cov.get("reasons"):
            lines.append(f"- **Audit Notes:** `{'; '.join(cov['reasons'])}`")

    lines.append("")
    return "\n".join(lines)


def write_validation_outputs(
    report: Mapping[str, Any],
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    stem: str | None = None,
) -> tuple[Path, Path]:
    """Write validation JSON and Markdown reports under `reports/v2_benchmark/`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = stem or Path(str(report.get("video", "validation"))).stem
    json_path = out / f"{tag}_reference_validation.json"
    md_path = out / f"{tag}_REFERENCE_VALIDATION.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_validation_markdown(report), encoding="utf-8")
    return json_path, md_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate PhaseSight V2 video analysis against external reference CSV.")
    p.add_argument("--video", type=Path, help="Path to recorded optical video")
    p.add_argument("--ref-csv", type=Path, help="Path to Phyphox / LADISK / PoliTo reference CSV")
    p.add_argument("--sensors-json", type=Path, help="JSON list of VirtualSensorSpec dicts")
    p.add_argument("--calibration-json", type=Path, help="Optional calibration JSON (planar/checkerboard/CameraCalibration)")
    p.add_argument("--channel-map-json", type=Path, help="Optional JSON mapping optical_sensor_id -> reference column")
    p.add_argument("--batch-manifest", type=Path, help="Optional batch manifest JSON list for multi-run coverage")
    p.add_argument("--fps", type=float, default=None, help="Explicit camera FPS override")
    p.add_argument("--ref-fs", type=float, default=None, help="Reference CSV sampling frequency (for headerless files)")
    p.add_argument("--ref-quantity", choices=("acceleration", "velocity", "displacement"), default=None)
    p.add_argument("--ref-scale", type=float, default=None, help="Explicit multiplier to mm / mm/s / mm/s^2")
    p.add_argument("--nperseg", type=int, default=128)
    p.add_argument("--shutter-mode", choices=("GLOBAL", "ROLLING", "UNKNOWN"), default="GLOBAL")
    p.add_argument("--exposure-us", type=float, default=500.0)
    p.add_argument("--row-readout-us", type=float, default=None)
    p.add_argument("--nominal-rpm", type=float, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--out-stem", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.batch_manifest:
        res = validate_batch_manifest(args.batch_manifest)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        out_json = out / f"{args.out_stem or args.batch_manifest.stem}_batch_validation.json"
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote batch validation JSON: {out_json}")
        return 0

    if not args.video or not args.ref_csv or not args.sensors_json:
        raise SystemExit("Require --video, --ref-csv, and --sensors-json (or --batch-manifest).")

    sensors_raw = json.loads(args.sensors_json.read_text(encoding="utf-8"))
    sensors = [VirtualSensorSpec.from_dict(s) for s in sensors_raw]
    cmap = json.loads(args.channel_map_json.read_text(encoding="utf-8")) if args.channel_map_json else None

    rep = validate_video_against_reference(
        args.video,
        sensors,
        args.ref_csv,
        calibration=args.calibration_json,
        channel_map=cmap,
        fps_override=args.fps,
        ref_fs_hz=args.ref_fs,
        ref_quantity=args.ref_quantity,
        ref_scale=args.ref_scale,
        nperseg=args.nperseg,
        shutter_mode=args.shutter_mode,
        exposure_us=args.exposure_us,
        row_readout_us=args.row_readout_us,
        nominal_rpm=args.nominal_rpm,
    )
    jp, mp = write_validation_outputs(rep, out_dir=args.out_dir, stem=args.out_stem)
    print(f"Wrote validation JSON: {jp}")
    print(f"Wrote validation MD:   {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
