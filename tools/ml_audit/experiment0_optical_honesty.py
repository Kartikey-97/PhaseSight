#!/usr/bin/env python3
"""Experiment 0: Optical Honesty & Paired Eddy-Current Sensor Audit.

Executes two pre-flight empirical diagnostics prior to ML model development:
  - Experiment 0A: Pixel-locking and spurious harmonic (2X/3X/THD) audit of
    PhaseCorrelationTracker on exact Fourier-shifted band-limited speckle images.
  - Experiment 0B: Velocity-PSD equivalence sanity check + paired optical camera
    (500 FPS) vs. eddy-current displacement sensor (1,000 Hz) order-spectrum audit
    across the Kang dual-span rotor benchmark (1000/2000/3000 RPM, Unb1-Unb3).

Outputs:
  - reports/ml_audit/experiment0_report.json
  - reports/ml_audit/EXPERIMENT0_REPORT.md
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from scipy import signal

# Allow running as `python tools/ml_audit/experiment0_optical_honesty.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.analysis import analyse_displacement  # noqa: E402
from phasesight.tracker import PhaseCorrelationTracker, ROI  # noqa: E402


REPORTS_DIR = REPO_ROOT / "reports" / "ml_audit"
KANG_ROOT = REPO_ROOT / "data" / "rotor_dataset"
KANG_VIDEOS_DIR = KANG_ROOT / "Raw videos"
KANG_SENSORS_DIR = KANG_ROOT / "Sensor data"
KANG_BENCH_REPORTS = REPO_ROOT / "reports" / "rotor_dataset_benchmark"

PHYSICAL_CAMERA_FPS = 500.0
PHYSICAL_SENSOR_FS = 1000.0
ORDERS = (0.5, 1.0, 2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# Shared Dimensionless Noise-Floor-Normalized Order Band Helper
# ---------------------------------------------------------------------------


def compute_order_band_metrics(
    frequencies_hz: np.ndarray,
    psd: np.ndarray,
    nominal_f1_hz: float,
    sampling_rate_hz: float,
    *,
    orders: tuple[float, ...] = ORDERS,
) -> dict[str, Any]:
    """Refine 1X frequency and integrate order band powers with background noise floor.

    - Refines f1 via local peak search within +-5% of nominal_f1_hz (falling back
      to +-1.1*df when df > 0.05*nominal_f1_hz so coarse Welch bins still bracket f1),
      followed by 3-bin log-parabolic peak localization matching phasesight.analysis.
    - Integrates band power E(kX) over [k*f1 - bw, k*f1 + bw] where
      bw = max(0.08 * f1, 1.5 * df), along with band width M_k = n_bins * df (Hz).
    - Estimates background noise floor N_bg as median PSD outside all order bands
      over [2.0 Hz, 0.90 * Nyquist].
    """
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    df = float(freqs[1] - freqs[0])
    nyquist = float(sampling_rate_hz) / 2.0

    search_tol = max(0.05 * nominal_f1_hz, 0.0)
    mask_1x = (freqs >= nominal_f1_hz - search_tol) & (
        freqs <= nominal_f1_hz + search_tol
    )
    used_widened_bracket = False
    if not np.any(mask_1x):
        used_widened_bracket = True
        search_tol = max(0.05 * nominal_f1_hz, 1.15 * df)
        mask_1x = (freqs >= nominal_f1_hz - search_tol) & (
            freqs <= nominal_f1_hz + search_tol
        )

    cand_indices = np.flatnonzero(mask_1x)
    if len(cand_indices) > 0:
        peak_idx = int(cand_indices[np.argmax(p[cand_indices])])
        f1_refined = float(freqs[peak_idx])
        if 0 < peak_idx < len(p) - 1:
            y0, y1, y2 = np.log(np.maximum(p[peak_idx - 1 : peak_idx + 2], 1e-30))
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                offset = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
                f1_refined += offset * df
    else:
        f1_refined = float(nominal_f1_hz)

    bw = max(0.08 * f1_refined, 1.5 * df)
    in_any_order = np.zeros_like(freqs, dtype=bool)
    order_energy: dict[float, float] = {}
    order_bandwidth_hz: dict[float, float] = {}
    order_bin_counts: dict[float, int] = {}

    for k in orders:
        fk = k * f1_refined
        mk = (freqs >= fk - bw) & (freqs <= fk + bw)
        in_any_order |= mk
        n_bins = int(np.sum(mk))
        order_bin_counts[k] = n_bins
        order_bandwidth_hz[k] = float(max(n_bins, 1) * df)
        order_energy[k] = float(np.sum(p[mk]) * df) if n_bins > 0 else 0.0

    bg_mask = (freqs >= 2.0) & (freqs <= 0.90 * nyquist) & (~in_any_order)
    if np.any(bg_mask):
        n_bg = float(np.median(p[bg_mask]))
    else:
        n_bg = float(np.median(p[freqs >= 2.0])) if np.any(freqs >= 2.0) else 1e-30
    n_bg = max(n_bg, 1e-30)

    order_snr = {
        k: float(order_energy[k] / max(order_bandwidth_hz[k] * n_bg, 1e-30))
        for k in orders
    }
    order_excess_energy = {
        k: float(max(order_energy[k] - order_bandwidth_hz[k] * n_bg, 0.0))
        for k in orders
    }

    e1 = max(order_energy[1.0], 1e-30)
    ratio_2x_1x_db = float(10.0 * math.log10(max(order_energy[2.0], 1e-30) / e1))
    ratio_3x_1x_db = float(10.0 * math.log10(max(order_energy[3.0], 1e-30) / e1))

    return {
        "nominal_f1_hz": float(nominal_f1_hz),
        "refined_f1_hz": float(f1_refined),
        "df_hz": df,
        "bw_hz": float(bw),
        "used_widened_bracket": used_widened_bracket,
        "noise_floor_psd": float(n_bg),
        "order_energy": {str(k): order_energy[k] for k in orders},
        "order_bandwidth_hz": {str(k): order_bandwidth_hz[k] for k in orders},
        "order_bin_counts": {str(k): order_bin_counts[k] for k in orders},
        "order_snr": {str(k): order_snr[k] for k in orders},
        "order_excess_energy": {str(k): order_excess_energy[k] for k in orders},
        "ratio_2x_1x_db": ratio_2x_1x_db,
        "ratio_3x_1x_db": ratio_3x_1x_db,
    }


def displacement_psd_to_velocity_psd(
    frequencies_hz: np.ndarray, psd_disp: np.ndarray
) -> np.ndarray:
    """Convert displacement PSD P_xx(f) to velocity PSD P_vv(f) = (2*pi*f)^2 * P_xx(f)."""
    f = np.asarray(frequencies_hz, dtype=np.float64)
    p = np.asarray(psd_disp, dtype=np.float64)
    return ((2.0 * math.pi * f) ** 2) * p


def acceleration_psd_to_velocity_psd(
    frequencies_hz: np.ndarray, psd_acc: np.ndarray
) -> np.ndarray:
    """Convert acceleration PSD P_aa(f) to velocity PSD P_vv(f) = P_aa(f) / (2*pi*f)^2."""
    f = np.asarray(frequencies_hz, dtype=np.float64)
    p = np.asarray(psd_acc, dtype=np.float64)
    out = np.zeros_like(p, dtype=np.float64)
    pos = f > 0.0
    out[pos] = p[pos] / ((2.0 * math.pi * f[pos]) ** 2)
    return out


def compute_progressive_delta_db(
    e_now: float,
    e_base: float,
    m_k_hz: float,
    n_base: float,
) -> float:
    """Dimensionless noise-floor-clamped severity delta (dB) comparing Unb3 vs Unb1."""
    denom = max(m_k_hz * n_base, 1e-30)
    snr_now = max(e_now / denom, 1.0)
    snr_base = max(e_base / denom, 1.0)
    return float(10.0 * math.log10(snr_now / snr_base))


def vector_similarity(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (cosine_similarity, pearson_r) between two non-negative vectors."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a_arr))
    nb = float(np.linalg.norm(b_arr))
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0, 0.0
    cos_sim = float(np.dot(a_arr, b_arr) / (na * nb))
    if np.std(a_arr) <= 1e-30 or np.std(b_arr) <= 1e-30:
        pear_r = 0.0
    else:
        pear_r = float(np.corrcoef(a_arr, b_arr)[0, 1])
    return cos_sim, pear_r


# ---------------------------------------------------------------------------
# Experiment 0A: Pixel-Locking & Spurious Harmonic Audit
# ---------------------------------------------------------------------------


def _make_bandlimited_speckle(
    height: int = 256,
    width: int = 256,
    *,
    target_std: float = 45.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a strictly band-limited, unclipped 256x256 speckle image (std ~ 45).

    Uses POCS projection onto a smooth radial bandpass mask [0.015, 0.36] cycles/px
    with zero energy near Nyquist (0.5 cyc/px) so exact Fourier phase shifting
    introduces zero interpolation harmonics and uint8 quantization stays unclipped.
    """
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(height)
    kx = np.fft.fftfreq(width)
    ky_grid, kx_grid = np.meshgrid(ky, kx, indexing="ij")
    radius = np.sqrt(kx_grid**2 + ky_grid**2)

    spec_mask = (
        np.exp(-0.5 * ((radius - 0.14) / 0.06) ** 2)
        * (radius > 0.015)
        * (radius < 0.36)
    )
    spec_mask[height // 2, :] = 0.0
    spec_mask[:, width // 2] = 0.0

    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((height, width))) * spec_mask).real
    # Keep peaks strictly within [-118, +118] around 127.5 while converging to std ~ 45
    bound = 115.0
    for _ in range(30):
        z = z - float(np.mean(z))
        cur_std = float(np.std(z))
        if cur_std > 1e-9:
            z = z * (target_std / cur_std)
        z = np.clip(z, -bound, bound)
        z = np.fft.ifft2(np.fft.fft2(z) * spec_mask).real
    z = z - float(np.mean(z))
    # Rescale to target_std if inside [2, 253]; otherwise fit max safe std without clipping
    max_abs = float(np.max(np.abs(z)))
    scale = min(target_std / float(np.std(z)), 122.0 / max(max_abs, 1e-9))
    img = 127.5 + z * scale
    return img.astype(np.float64), kx_grid, ky_grid


def run_experiment_0a() -> dict[str, Any]:
    """Run Experiment 0A: synthetic sinusoidal Fourier-shift pixel-locking audit."""
    h, w = 256, 256
    target_speckle, kx_grid, _ = _make_bandlimited_speckle(
        h, w, target_std=45.0, seed=42
    )
    anchor_speckle, _, _ = _make_bandlimited_speckle(
        h, w, target_std=45.0, seed=99
    )

    f_target = np.fft.fft2(target_speckle)
    fs = 60.0
    n_frames = 600
    f_tone = 8.5
    nperseg = 256
    t = np.arange(n_frames, dtype=np.float64) / fs

    amplitudes = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00]
    roi_sizes = [64, 128]
    conditions = [
        ("float32_noise_free", "float32 noise-free"),
        ("uint8_noise_free", "uint8 quantized, noise-free"),
        ("uint8_sigma_0.5", "uint8 quantized + noise (sigma=0.5)"),
    ]

    rows: list[dict[str, Any]] = []
    anchor_broadcast = np.broadcast_to(anchor_speckle[None, :, :], (n_frames, h, w))

    for cond_key, cond_label in conditions:
        for roi_sz in roi_sizes:
            anchor_roi = ROI(128 - roi_sz // 2, 128 - roi_sz // 2, roi_sz, roi_sz)
            target_roi = ROI(
                w + 128 - roi_sz // 2, 128 - roi_sz // 2, roi_sz, roi_sz
            )
            for amp in amplitudes:
                dx_true = amp * np.sin(2.0 * math.pi * f_tone * t)
                phases = np.exp(
                    -2j * math.pi * kx_grid[None, :, :] * dx_true[:, None, None]
                )
                shifted_tgt = np.fft.ifft2(
                    f_target[None, :, :] * phases, axes=(-2, -1)
                ).real
                frames_f64 = np.concatenate([anchor_broadcast, shifted_tgt], axis=2)

                if cond_key == "float32_noise_free":
                    frames = frames_f64.astype(np.float32)
                elif cond_key == "uint8_noise_free":
                    frames = np.clip(np.rint(frames_f64), 0, 255).astype(np.uint8)
                else:
                    noise_rng = np.random.default_rng(1000 + roi_sz + int(round(amp * 100)))
                    noisy = frames_f64 + noise_rng.normal(0.0, 0.5, frames_f64.shape)
                    frames = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

                tracker = PhaseCorrelationTracker(
                    frames[0], target_roi, anchor_roi
                )
                samples = [tracker.process(frames[i], float(t[i])) for i in range(n_frames)]
                valid_count = sum(1 for s in samples if s.valid)
                measured_dx = np.array(
                    [s.relative_dx_px if s.valid else 0.0 for s in samples],
                    dtype=np.float64,
                )
                mean_resp = float(
                    np.mean([min(s.target_response, s.anchor_response) for s in samples])
                )

                spec = analyse_displacement(
                    t,
                    measured_dx,
                    min_frequency_hz=0.5,
                    max_frequency_hz=28.0,
                    nperseg=nperseg,
                )
                freqs = spec.frequencies_hz
                psd = spec.psd_px2_per_hz
                df = float(freqs[1] - freqs[0])
                bw = max(0.08 * f_tone, 1.5 * df)

                energies = {}
                for k in (1, 2, 3, 4):
                    fk = k * f_tone
                    mk = np.abs(freqs - fk) <= bw
                    energies[k] = float(np.sum(psd[mk]) * df) if np.any(mk) else 0.0

                e1 = max(energies[1], 1e-30)
                ratio_2x_1x_db = float(10.0 * math.log10(max(energies[2], 1e-30) / e1))
                ratio_3x_1x_db = float(10.0 * math.log10(max(energies[3], 1e-30) / e1))
                amp_2x_pct = float(100.0 * math.sqrt(max(energies[2], 0.0) / e1))
                amp_3x_pct = float(100.0 * math.sqrt(max(energies[3], 0.0) / e1))
                thd_pct = float(
                    100.0
                    * math.sqrt(max(energies[2] + energies[3] + energies[4], 0.0) / e1)
                )

                f1_err_hz = float(abs(spec.dominant_frequency_hz - f_tone))
                rmse_px = float(np.sqrt(np.mean((measured_dx - dx_true) ** 2)))
                gain_slope = float(
                    np.dot(measured_dx, dx_true) / max(np.dot(dx_true, dx_true), 1e-30)
                )

                in_gate = amp >= 0.10 - 1e-12
                if in_gate:
                    gate_pass = (amp_2x_pct < 5.0) and (amp_3x_pct < 5.0)
                    verdict = "PASS" if gate_pass else "FAIL"
                else:
                    gate_pass = None
                    verdict = "SUB_GATE (A<0.10)"

                rows.append(
                    {
                        "condition": cond_key,
                        "condition_label": cond_label,
                        "roi_size": roi_sz,
                        "amplitude_px": amp,
                        "valid_frames": valid_count,
                        "mean_min_response": mean_resp,
                        "dominant_freq_hz": float(spec.dominant_frequency_hz),
                        "f1_err_hz": f1_err_hz,
                        "rmse_px": rmse_px,
                        "gain_slope": gain_slope,
                        "ratio_2x_1x_db": ratio_2x_1x_db,
                        "amp_2x_pct": amp_2x_pct,
                        "ratio_3x_1x_db": ratio_3x_1x_db,
                        "amp_3x_pct": amp_3x_pct,
                        "thd_pct": thd_pct,
                        "in_registered_gate": in_gate,
                        "gate_pass": gate_pass,
                        "verdict": verdict,
                    }
                )

    gate_rows = [r for r in rows if r["in_registered_gate"]]
    gate_passed = sum(1 for r in gate_rows if r["gate_pass"])
    gate_failed = sum(1 for r in gate_rows if not r["gate_pass"])

    by_condition: dict[str, dict[str, Any]] = {}
    for cond_key, _ in conditions:
        sub = [r for r in gate_rows if r["condition"] == cond_key]
        by_condition[cond_key] = {
            "gate_total": len(sub),
            "gate_passed": sum(1 for r in sub if r["gate_pass"]),
            "gate_failed": sum(1 for r in sub if not r["gate_pass"]),
            "max_amp_2x_pct": max(r["amp_2x_pct"] for r in sub),
            "max_amp_3x_pct": max(r["amp_3x_pct"] for r in sub),
            "max_thd_pct": max(r["thd_pct"] for r in sub),
        }

    return {
        "speckle_stats": {
            "shape": [h, w],
            "target_std": float(np.std(target_speckle)),
            "target_min": float(np.min(target_speckle)),
            "target_max": float(np.max(target_speckle)),
            "anchor_std": float(np.std(anchor_speckle)),
            "anchor_min": float(np.min(anchor_speckle)),
            "anchor_max": float(np.max(anchor_speckle)),
        },
        "signal_params": {
            "f_tone_hz": f_tone,
            "fs_hz": fs,
            "n_frames": n_frames,
            "nperseg": nperseg,
            "amplitudes_px": amplitudes,
            "roi_sizes": roi_sizes,
            "gate_rule": "amp_2x_pct < 5.0% (<-26 dB) and amp_3x_pct < 5.0% for A >= 0.10 px",
        },
        "summary": {
            "gate_total": len(gate_rows),
            "gate_passed": gate_passed,
            "gate_failed": gate_failed,
            "by_condition": by_condition,
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Experiment 0B: Velocity-PSD Sanity Check & Kang Rotor Paired Sensor Audit
# ---------------------------------------------------------------------------


def run_velocity_psd_sanity_check() -> dict[str, Any]:
    """Verify P_vv_cam = (2*pi*f)^2 * P_xx matches P_vv_acc = P_aa / (2*pi*f)^2 within <0.2 dB."""
    fs = 500.0
    n_samples = 2000
    nperseg = 256
    t = np.arange(n_samples, dtype=np.float64) / fs

    f1 = 16.67
    f2 = 33.33
    f3 = 50.00
    a1 = 1.0
    a2 = 10.0 ** (-10.0 / 20.0)
    a3 = 10.0 ** (-18.0 / 20.0)
    p2, p3 = 0.35, 1.10

    x = (
        a1 * np.sin(2.0 * math.pi * f1 * t)
        + a2 * np.sin(2.0 * math.pi * f2 * t + p2)
        + a3 * np.sin(2.0 * math.pi * f3 * t + p3)
    )
    a = (
        -((2.0 * math.pi * f1) ** 2) * a1 * np.sin(2.0 * math.pi * f1 * t)
        - ((2.0 * math.pi * f2) ** 2) * a2 * np.sin(2.0 * math.pi * f2 * t + p2)
        - ((2.0 * math.pi * f3) ** 2) * a3 * np.sin(2.0 * math.pi * f3 * t + p3)
    )

    spec_x = analyse_displacement(
        t, x, min_frequency_hz=0.5, max_frequency_hz=225.0, nperseg=nperseg
    )
    spec_a = analyse_displacement(
        t, a, min_frequency_hz=0.5, max_frequency_hz=225.0, nperseg=nperseg
    )

    freqs = spec_x.frequencies_hz
    p_vv_cam = displacement_psd_to_velocity_psd(freqs, spec_x.psd_px2_per_hz)
    p_vv_acc = acceleration_psd_to_velocity_psd(freqs, spec_a.psd_px2_per_hz)

    m_cam = compute_order_band_metrics(freqs, p_vv_cam, f1, fs)
    m_acc = compute_order_band_metrics(freqs, p_vv_acc, f1, fs)

    diff_2x_db = abs(m_cam["ratio_2x_1x_db"] - m_acc["ratio_2x_1x_db"])
    diff_3x_db = abs(m_cam["ratio_3x_1x_db"] - m_acc["ratio_3x_1x_db"])
    passed = (diff_2x_db < 0.2) and (diff_3x_db < 0.2)

    return {
        "fs_hz": fs,
        "n_samples": n_samples,
        "nperseg": nperseg,
        "injected_displacement_db": {"1X": 0.0, "2X": -10.0, "3X": -18.0},
        "expected_velocity_db": {
            "2X_1X_db": -10.0 + 20.0 * math.log10(f2 / f1),
            "3X_1X_db": -18.0 + 20.0 * math.log10(f3 / f1),
        },
        "p_vv_cam": {
            "refined_f1_hz": m_cam["refined_f1_hz"],
            "ratio_2x_1x_db": m_cam["ratio_2x_1x_db"],
            "ratio_3x_1x_db": m_cam["ratio_3x_1x_db"],
        },
        "p_vv_acc": {
            "refined_f1_hz": m_acc["refined_f1_hz"],
            "ratio_2x_1x_db": m_acc["ratio_2x_1x_db"],
            "ratio_3x_1x_db": m_acc["ratio_3x_1x_db"],
        },
        "abs_diff_2x_1x_db": float(diff_2x_db),
        "abs_diff_3x_1x_db": float(diff_3x_db),
        "threshold_db": 0.2,
        "verdict": "PASS" if passed else "FAIL",
    }


def _load_motion_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load timestamp_s, relative_dx_px, relative_dy_px from a PhaseSight motion CSV."""
    ts, dxs, dys = [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("valid", "True").strip().lower() not in ("true", "1"):
                continue
            ts.append(float(row["timestamp_s"]))
            dxs.append(float(row["relative_dx_px"]))
            dys.append(float(row["relative_dy_px"]))
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(dxs, dtype=np.float64),
        np.asarray(dys, dtype=np.float64),
    )


def _locate_kang_artifacts() -> dict[str, Any]:
    """Inspect reports/rotor_dataset_benchmark/ and data/rotor_dataset/ on disk."""
    inventory_path = KANG_BENCH_REPORTS / "dataset_inventory.json"
    sensor_ref_path = KANG_BENCH_REPORTS / "sensor_reference_analysis.json"
    bench_results_path = KANG_BENCH_REPORTS / "benchmark_results.json"
    phase2_script_path = (
        REPO_ROOT / "tools" / "rotor_dataset_benchmark" / "phase2_sensor_analysis.py"
    )

    steady_conditions = [
        f"{rpm}rpm-Unb{unb}"
        for rpm in (1000, 2000, 3000)
        for unb in (1, 2, 3)
    ]

    raw_videos_found = {
        c: str((KANG_VIDEOS_DIR / f"{c}.avi").relative_to(REPO_ROOT))
        for c in steady_conditions
        if (KANG_VIDEOS_DIR / f"{c}.avi").is_file()
    }
    raw_sensors_found = {
        c: str((KANG_SENSORS_DIR / f"{c}.csv").relative_to(REPO_ROOT))
        for c in steady_conditions
        if (KANG_SENSORS_DIR / f"{c}.csv").is_file()
    }

    cached_motion_csvs = [
        p
        for p in sorted((REPO_ROOT / "reports").rglob("*_motion.csv"))
        if p.is_file()
    ]

    return {
        "metadata_files": {
            "dataset_inventory_json": str(inventory_path.relative_to(REPO_ROOT))
            if inventory_path.is_file()
            else None,
            "sensor_reference_analysis_json": str(sensor_ref_path.relative_to(REPO_ROOT))
            if sensor_ref_path.is_file()
            else None,
            "benchmark_results_json": str(bench_results_path.relative_to(REPO_ROOT))
            if bench_results_path.is_file()
            else None,
            "phase2_sensor_analysis_py": str(phase2_script_path.relative_to(REPO_ROOT))
            if phase2_script_path.is_file()
            else None,
        },
        "raw_videos_found": raw_videos_found,
        "raw_sensors_found": raw_sensors_found,
        "cached_motion_csvs": [str(p.relative_to(REPO_ROOT)) for p in cached_motion_csvs],
    }


def _match_roi_across_camera_shift(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    ref_roi: ROI,
    search_pad_x: int = 40,
    search_pad_y: int = 120,
) -> tuple[ROI, float]:
    """Align a physical ROI from 1000rpm-Unb1 onto another video frame via template match.

    In the Kang Unb2 videos, the camera tripod shifted ~85 px vertically relative to
    Unb1/Unb3. Aligning the physical rig coordinates preserves exact spatial correspondence.
    """
    h, w = curr_gray.shape[:2]
    x0 = max(0, ref_roi.x - search_pad_x)
    y0 = max(0, ref_roi.y - search_pad_y)
    x1 = min(w, ref_roi.x + ref_roi.width + search_pad_x)
    y1 = min(h, ref_roi.y + ref_roi.height + search_pad_y)

    tpl = ref_roi.crop(ref_gray)
    search_patch = curr_gray[y0:y1, x0:x1]
    res = cv2.matchTemplate(search_patch, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_corr, _, max_loc = cv2.minMaxLoc(res)
    matched_x = x0 + int(max_loc[0])
    matched_y = y0 + int(max_loc[1])
    return ROI(matched_x, matched_y, ref_roi.width, ref_roi.height), float(max_corr)


def _track_kang_video(
    video_path: Path, target_roi: ROI, anchor_roi: ROI, fps: float = PHYSICAL_CAMERA_FPS
) -> dict[str, Any]:
    """Run PhaseCorrelationTracker on a raw Kang high-speed AVI clip at 500 FPS."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames_gray: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_gray.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()

    tracker = PhaseCorrelationTracker(frames_gray[0], target_roi, anchor_roi)
    samples = [
        tracker.process(frames_gray[i], i / fps) for i in range(1, len(frames_gray))
    ]
    valid_samples = [s for s in samples if s.valid]
    if len(valid_samples) < len(samples):
        raise RuntimeError(
            f"Tracking rejected {len(samples) - len(valid_samples)}/{len(samples)} frames in {video_path.name}"
        )
    ts = np.asarray([s.timestamp_s for s in valid_samples], dtype=np.float64)
    dy = np.asarray([s.relative_dy_px for s in valid_samples], dtype=np.float64)
    dx = np.asarray([s.relative_dx_px for s in valid_samples], dtype=np.float64)
    mean_resp = float(
        np.mean([min(s.target_response, s.anchor_response) for s in valid_samples])
    )
    return {
        "timestamps_s": ts,
        "dy_px": dy,
        "dx_px": dx,
        "frames_total": len(frames_gray),
        "frames_valid": len(valid_samples),
        "mean_min_response": mean_resp,
    }


def _evaluate_paired_condition(
    *,
    condition: str,
    rpm: int,
    pairing_name: str,
    sensor_ch: int,
    cam_timestamps: np.ndarray,
    cam_disp: np.ndarray,
    sensor_disp: np.ndarray,
    source_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired camera vs eddy-current order spectrum comparison metrics."""
    nom_f1 = rpm / 60.0
    ts_sensor = np.arange(len(sensor_disp), dtype=np.float64) / PHYSICAL_SENSOR_FS

    spec_cam = analyse_displacement(
        cam_timestamps,
        cam_disp,
        min_frequency_hz=0.5,
        max_frequency_hz=0.92 * (PHYSICAL_CAMERA_FPS / 2.0),
        nperseg=256,
    )
    spec_sen = analyse_displacement(
        ts_sensor,
        sensor_disp,
        min_frequency_hz=0.5,
        max_frequency_hz=0.92 * (PHYSICAL_SENSOR_FS / 2.0),
        nperseg=512,  # df = 1000/512 = 1.953125 Hz, exact parity with 500/256
    )

    m_cam_disp = compute_order_band_metrics(
        spec_cam.frequencies_hz, spec_cam.psd_px2_per_hz, nom_f1, PHYSICAL_CAMERA_FPS
    )
    m_sen_disp = compute_order_band_metrics(
        spec_sen.frequencies_hz, spec_sen.psd_px2_per_hz, nom_f1, PHYSICAL_SENSOR_FS
    )

    pvv_cam = displacement_psd_to_velocity_psd(
        spec_cam.frequencies_hz, spec_cam.psd_px2_per_hz
    )
    pvv_sen = displacement_psd_to_velocity_psd(
        spec_sen.frequencies_hz, spec_sen.psd_px2_per_hz
    )
    m_cam_vel = compute_order_band_metrics(
        spec_cam.frequencies_hz, pvv_cam, nom_f1, PHYSICAL_CAMERA_FPS
    )
    m_sen_vel = compute_order_band_metrics(
        spec_sen.frequencies_hz, pvv_sen, nom_f1, PHYSICAL_SENSOR_FS
    )

    order_keys = [str(k) for k in ORDERS]
    vec_cam_raw = np.array(
        [m_cam_vel["order_energy"][k] for k in order_keys], dtype=np.float64
    )
    vec_sen_raw = np.array(
        [m_sen_vel["order_energy"][k] for k in order_keys], dtype=np.float64
    )
    cos_raw, pear_raw = vector_similarity(vec_cam_raw, vec_sen_raw)

    vec_cam_exc = np.array(
        [m_cam_vel["order_excess_energy"][k] for k in order_keys], dtype=np.float64
    )
    vec_sen_exc = np.array(
        [m_sen_vel["order_excess_energy"][k] for k in order_keys], dtype=np.float64
    )
    cos_exc, pear_exc = vector_similarity(vec_cam_exc, vec_sen_exc)

    f1_err_hz = float(abs(m_cam_disp["refined_f1_hz"] - m_sen_disp["refined_f1_hz"]))

    return {
        "condition": condition,
        "rpm": rpm,
        "pairing": pairing_name,
        "sensor_channel": sensor_ch,
        "source": source_meta,
        "cam_rms_px": float(spec_cam.rms_px),
        "sensor_rms_mm": float(spec_sen.rms_px),
        "cam_f1_hz": float(m_cam_disp["refined_f1_hz"]),
        "sensor_f1_hz": float(m_sen_disp["refined_f1_hz"]),
        "f1_diff_hz": f1_err_hz,
        "cam_2x_1x_db": float(m_cam_disp["ratio_2x_1x_db"]),
        "sensor_2x_1x_db": float(m_sen_disp["ratio_2x_1x_db"]),
        "cam_3x_1x_db": float(m_cam_disp["ratio_3x_1x_db"]),
        "sensor_3x_1x_db": float(m_sen_disp["ratio_3x_1x_db"]),
        "vel_psd_cos_sim_raw": cos_raw,
        "vel_psd_pearson_r_raw": pear_raw,
        "vel_psd_cos_sim_excess": cos_exc,
        "vel_psd_pearson_r_excess": pear_exc,
        "cam_disp_orders": m_cam_disp,
        "sensor_disp_orders": m_sen_disp,
        "cam_vel_orders": m_cam_vel,
        "sensor_vel_orders": m_sen_vel,
    }


def run_experiment_0b_kang_audit() -> dict[str, Any]:
    """Audit Kang 500 FPS camera vs. paired 1,000 Hz eddy-current displacement sensors."""
    artifacts = _locate_kang_artifacts()

    # Load saved JSON references for provenance / fallback awareness
    bench_results = {}
    bench_json = KANG_BENCH_REPORTS / "benchmark_results.json"
    if bench_json.is_file():
        bench_results = json.loads(bench_json.read_text(encoding="utf-8"))

    # Canonical physical ROIs defined on 1000rpm-Unb1 (unsaturated reference planes)
    ref_video = KANG_VIDEOS_DIR / "1000rpm-Unb1.avi"
    anchor_ref_roi = ROI(600, 560, 64, 64)
    target_d_ref_roi = ROI(250, 460, 64, 64)  # Left span near Sensor #1 (unsaturated all speeds)
    target_c_ref_roi = ROI(850, 460, 64, 64)  # Right span near Sensor #4 (unsaturated all speeds)

    ref_gray = None
    if ref_video.is_file():
        cap = cv2.VideoCapture(str(ref_video))
        ok, f0 = cap.read()
        cap.release()
        if ok:
            ref_gray = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

    pairings_spec = [
        ("Target_D_vs_Ch1", target_d_ref_roi, 1),
        ("Target_C_vs_Ch4", target_c_ref_roi, 4),
    ]

    comparisons: list[dict[str, Any]] = []
    cached_checks: list[dict[str, Any]] = []

    steady_conditions = [
        (f"{rpm}rpm-Unb{unb}", rpm, unb)
        for rpm in (1000, 2000, 3000)
        for unb in (1, 2, 3)
    ]

    for cond, rpm, unb in steady_conditions:
        v_path = KANG_VIDEOS_DIR / f"{cond}.avi"
        s_path = KANG_SENSORS_DIR / f"{cond}.csv"

        if v_path.is_file() and s_path.is_file() and ref_gray is not None:
            sensor_matrix = np.loadtxt(s_path, delimiter=",")
            cap = cv2.VideoCapture(str(v_path))
            ok, f0 = cap.read()
            cap.release()
            curr_gray = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

            if unb == 2:
                # Re-center physical rig ROIs to account for Unb2's ~85 px vertical camera shift
                anchor_roi, anc_corr = _match_roi_across_camera_shift(
                    ref_gray, curr_gray, anchor_ref_roi
                )
            else:
                anchor_roi, anc_corr = anchor_ref_roi, 1.0

            for pairing_name, ref_t_roi, ch in pairings_spec:
                if unb == 2:
                    t_roi, tgt_corr = _match_roi_across_camera_shift(
                        ref_gray, curr_gray, ref_t_roi
                    )
                else:
                    t_roi, tgt_corr = ref_t_roi, 1.0

                cam_res = _track_kang_video(v_path, t_roi, anchor_roi, PHYSICAL_CAMERA_FPS)
                comp = _evaluate_paired_condition(
                    condition=cond,
                    rpm=rpm,
                    pairing_name=pairing_name,
                    sensor_ch=ch,
                    cam_timestamps=cam_res["timestamps_s"],
                    cam_disp=cam_res["dy_px"],
                    sensor_disp=sensor_matrix[:, ch - 1],
                    source_meta={
                        "mode": "raw_avi_and_csv",
                        "video_file": str(v_path.relative_to(REPO_ROOT)),
                        "sensor_file": str(s_path.relative_to(REPO_ROOT)),
                        "target_roi": [t_roi.x, t_roi.y, t_roi.width, t_roi.height],
                        "anchor_roi": [
                            anchor_roi.x,
                            anchor_roi.y,
                            anchor_roi.width,
                            anchor_roi.height,
                        ],
                        "template_corr": {"target": tgt_corr, "anchor": anc_corr},
                        "mean_min_phase_response": cam_res["mean_min_response"],
                    },
                )
                comparisons.append(comp)
        else:
            # Clean fallback to cached CLI motion CSVs or saved benchmark_results.json
            cached_entry = next(
                (
                    item
                    for item in bench_results.get("comparisons", [])
                    if item.get("condition") == cond and item.get("status") == "VALID"
                ),
                None,
            )
            if cached_entry is not None:
                cached_checks.append(
                    {
                        "condition": cond,
                        "mode": "fallback_cached_benchmark_json",
                        "details": cached_entry,
                    }
                )

    # Also evaluate cached CLI validation motion CSVs explicitly if present
    cached_csv_specs = [
        (
            "1000rpm-Unb1",
            1000,
            "Cached_CLI_Target_A_vs_Ch2",
            2,
            REPO_ROOT / "reports" / "cli_validation_1000rpm_targetA" / "1000rpm-Unb1_motion.csv",
        ),
        (
            "2000rpm-Unb1",
            2000,
            "Cached_CLI_Target_C_vs_Ch4",
            4,
            REPO_ROOT / "reports" / "cli_validation_2000rpm_targetC" / "2000rpm-Unb1_motion.csv",
        ),
    ]
    for cond, rpm, pairing_name, ch, m_csv in cached_csv_specs:
        s_path = KANG_SENSORS_DIR / f"{cond}.csv"
        if m_csv.is_file() and s_path.is_file():
            ts_c, _, dy_c = _load_motion_csv(m_csv)
            sensor_matrix = np.loadtxt(s_path, delimiter=",")
            cached_checks.append(
                _evaluate_paired_condition(
                    condition=cond,
                    rpm=rpm,
                    pairing_name=pairing_name,
                    sensor_ch=ch,
                    cam_timestamps=ts_c,
                    cam_disp=dy_c,
                    sensor_disp=sensor_matrix[:, ch - 1],
                    source_meta={
                        "mode": "cached_motion_csv_and_raw_csv",
                        "motion_csv": str(m_csv.relative_to(REPO_ROOT)),
                        "sensor_file": str(s_path.relative_to(REPO_ROOT)),
                    },
                )
            )

    # Compute progressive severity delta (Unb3 relative to Unb1) per RPM and pairing
    by_key = {(c["condition"], c["pairing"]): c for c in comparisons}
    severity_deltas: list[dict[str, Any]] = []
    for rpm in (1000, 2000, 3000):
        for pairing_name, _, ch in pairings_spec:
            base = by_key.get((f"{rpm}rpm-Unb1", pairing_name))
            now = by_key.get((f"{rpm}rpm-Unb3", pairing_name))
            if base is None or now is None:
                continue

            cam_base = base["cam_disp_orders"]
            cam_now = now["cam_disp_orders"]
            sen_base = base["sensor_disp_orders"]
            sen_now = now["sensor_disp_orders"]

            deltas = {}
            for k in (1.0, 2.0, 3.0):
                ks = str(k)
                d_cam = compute_progressive_delta_db(
                    cam_now["order_energy"][ks],
                    cam_base["order_energy"][ks],
                    cam_now["order_bandwidth_hz"][ks],
                    cam_base["noise_floor_psd"],
                )
                d_sen = compute_progressive_delta_db(
                    sen_now["order_energy"][ks],
                    sen_base["order_energy"][ks],
                    sen_now["order_bandwidth_hz"][ks],
                    sen_base["noise_floor_psd"],
                )
                deltas[f"{int(k)}X"] = {
                    "cam_delta_db": d_cam,
                    "sensor_delta_db": d_sen,
                    "diff_db": float(d_cam - d_sen),
                    "cam_snr_unb1": cam_base["order_snr"][ks],
                    "cam_snr_unb3": cam_now["order_snr"][ks],
                    "sensor_snr_unb1": sen_base["order_snr"][ks],
                    "sensor_snr_unb3": sen_now["order_snr"][ks],
                }

            severity_deltas.append(
                {
                    "rpm": rpm,
                    "pairing": pairing_name,
                    "sensor_channel": ch,
                    "baseline_condition": f"{rpm}rpm-Unb1",
                    "severe_condition": f"{rpm}rpm-Unb3",
                    "deltas": deltas,
                }
            )

    return {
        "artifacts_discovered": artifacts,
        "pairings_evaluated": [p[0] for p in pairings_spec],
        "comparisons": comparisons,
        "cached_cli_checks": cached_checks,
        "progressive_severity_unb3_vs_unb1": severity_deltas,
    }


# ---------------------------------------------------------------------------
# Report Formatting & Printing
# ---------------------------------------------------------------------------


def build_markdown_report(report: dict[str, Any]) -> str:
    """Render concise, publication-grade Markdown tables for Experiment 0."""
    lines: list[str] = [
        "# Experiment 0: Optical Honesty & Paired Sensor Audit",
        "",
        "Pre-flight empirical diagnostic evaluating (A) `PhaseCorrelationTracker` sub-pixel pixel locking / spurious harmonics and (B) optical-vs-eddy-current order spectrum fidelity on the Kang 500 FPS rotor benchmark.",
        "",
        "---",
        "",
        "## Experiment 0A: Pixel-Locking & Spurious Harmonic Audit",
        "",
        f"- **Speckle Target:** `256x256` band-limited (`std={report['experiment_0a']['speckle_stats']['target_std']:.2f}`, `min={report['experiment_0a']['speckle_stats']['target_min']:.1f}`, `max={report['experiment_0a']['speckle_stats']['target_max']:.1f}`), exact Fourier shift `dx(t) = A * sin(2*pi*8.5*t)`, `fs = 60.0 Hz`, `N = 600` frames, `nperseg = 256`.",
        f"- **Pre-Registered Gate (`A >= 0.10 px`):** `amp_2x_pct < 5.0%` (`< -26 dB`) AND `amp_3x_pct < 5.0%`.",
        f"- **Gate Summary:** `{report['experiment_0a']['summary']['gate_passed']} / {report['experiment_0a']['summary']['gate_total']}` configurations passed.",
        "",
        "| Condition | ROI | Amp (px) | f1 Err (Hz) | RMSE (px) | 2X/1X (dB) | amp_2x (%) | 3X/1X (dB) | amp_3x (%) | THD (%) | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["experiment_0a"]["rows"]:
        lines.append(
            f"| {r['condition_label']} | {r['roi_size']}x{r['roi_size']} | {r['amplitude_px']:.2f} | "
            f"{r['f1_err_hz']:.4f} | {r['rmse_px']:.5f} | {r['ratio_2x_1x_db']:+.1f} | "
            f"{r['amp_2x_pct']:.2f}% | {r['ratio_3x_1x_db']:+.1f} | {r['amp_3x_pct']:.2f}% | "
            f"{r['thd_pct']:.2f}% | {r['verdict']} |"
        )

    sanity = report["experiment_0b"]["velocity_psd_sanity_check"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## Experiment 0B.1: Velocity PSD Mathematical Equivalence Sanity Check",
            "",
            f"- **Signal:** `1X = 16.67 Hz`, `2X = 33.33 Hz (-10 dB disp)`, `3X = 50.00 Hz (-18 dB disp)`, `fs = {sanity['fs_hz']:.0f} Hz`, `N = {sanity['n_samples']}`, `nperseg = {sanity['nperseg']}`.",
            "",
            "| Method | Refined 1X (Hz) | 2X/1X (dB) | 3X/1X (dB) |",
            "|---|---:|---:|---:|",
            f"| `P_vv_cam = (2*pi*f)^2 * P_xx` | {sanity['p_vv_cam']['refined_f1_hz']:.3f} | {sanity['p_vv_cam']['ratio_2x_1x_db']:+.3f} | {sanity['p_vv_cam']['ratio_3x_1x_db']:+.3f} |",
            f"| `P_vv_acc = P_aa / (2*pi*f)^2` | {sanity['p_vv_acc']['refined_f1_hz']:.3f} | {sanity['p_vv_acc']['ratio_2x_1x_db']:+.3f} | {sanity['p_vv_acc']['ratio_3x_1x_db']:+.3f} |",
            f"| **Abs Difference** | — | **{sanity['abs_diff_2x_1x_db']:.4f} dB** | **{sanity['abs_diff_3x_1x_db']:.4f} dB** |",
            "",
            f"- **Sanity Check Verdict:** **{sanity['verdict']}** (threshold `< {sanity['threshold_db']:.1f} dB`).",
            "",
            "---",
            "",
            "## Experiment 0B.2: Kang 500 FPS Rotor Benchmark — Camera vs. Eddy-Current Sensor",
            "",
        ]
    )

    arts = report["experiment_0b"]["kang_audit"]["artifacts_discovered"]
    lines.append(
        f"- **Raw Video & Sensor Files Found on Disk:** `{len(arts['raw_videos_found'])}/9` steady-state `.avi` files (`data/rotor_dataset/Raw videos/`), `{len(arts['raw_sensors_found'])}/9` steady-state `.csv` files (`data/rotor_dataset/Sensor data/`)."
    )
    lines.append(
        f"- **Cached Artifacts Inspected:** `{', '.join(v for v in arts['metadata_files'].values() if v)}` and `{len(arts['cached_motion_csvs'])}` cached `*_motion.csv` runs."
    )
    lines.append(
        "- **Unsaturated Pairing Policy:** `data/rotor_dataset/README.md` flags Ch #2 and Ch #3 as saturated at 2000 RPM, so both unsaturated channels (`Target_D <-> Ch#1` and `Target_C <-> Ch#4`) are audited across all 9 conditions (with template-matched ROI alignment compensating for `Unb2`'s ~85 px vertical camera shift)."
    )
    lines.extend(
        [
            "",
            "| Condition | Pairing | Cam 1X (Hz) | Sen 1X (Hz) | Δf1 (Hz) | Cam 2X/1X (dB) | Sen 2X/1X (dB) | Cam 3X/1X (dB) | Sen 3X/1X (dB) | Vel Cos (Raw) | Vel r (Raw) | Vel Cos (Excess) | Vel r (Excess) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in report["experiment_0b"]["kang_audit"]["comparisons"]:
        lines.append(
            f"| {c['condition']} | {c['pairing']} | {c['cam_f1_hz']:.2f} | {c['sensor_f1_hz']:.2f} | "
            f"{c['f1_diff_hz']:.3f} | {c['cam_2x_1x_db']:+.1f} | {c['sensor_2x_1x_db']:+.1f} | "
            f"{c['cam_3x_1x_db']:+.1f} | {c['sensor_3x_1x_db']:+.1f} | "
            f"{c['vel_psd_cos_sim_raw']:.4f} | {c['vel_psd_pearson_r_raw']:.4f} | "
            f"{c['vel_psd_cos_sim_excess']:.4f} | {c['vel_psd_pearson_r_excess']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Progressive Severity Delta: `Unb3` relative to `Unb1` (Noise-Floor-Clamped ΔOrder dB)",
            "",
            "| RPM | Pairing | Δ1X Cam (dB) | Δ1X Sen (dB) | Δ2X Cam (dB) | Δ2X Sen (dB) | Δ3X Cam (dB) | Δ3X Sen (dB) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for d in report["experiment_0b"]["kang_audit"]["progressive_severity_unb3_vs_unb1"]:
        dd = d["deltas"]
        lines.append(
            f"| {d['rpm']} | {d['pairing']} | "
            f"{dd['1X']['cam_delta_db']:+.2f} | {dd['1X']['sensor_delta_db']:+.2f} | "
            f"{dd['2X']['cam_delta_db']:+.2f} | {dd['2X']['sensor_delta_db']:+.2f} | "
            f"{dd['3X']['cam_delta_db']:+.2f} | {dd['3X']['sensor_delta_db']:+.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Experiment 0A: Pixel-Locking & Spurious Harmonic Audit...")
    exp0a = run_experiment_0a()

    print("Running Experiment 0B.1: Velocity-PSD Equivalence Sanity Check...")
    sanity = run_velocity_psd_sanity_check()

    print("Running Experiment 0B.2: Kang 500 FPS Camera vs. Eddy-Current Sensor Audit...")
    kang_audit = run_experiment_0b_kang_audit()

    report = {
        "experiment_0a": exp0a,
        "experiment_0b": {
            "velocity_psd_sanity_check": sanity,
            "kang_audit": kang_audit,
        },
    }

    json_path = REPORTS_DIR / "experiment0_report.json"
    md_path = REPORTS_DIR / "EXPERIMENT0_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = build_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved JSON report to: {json_path.relative_to(REPO_ROOT)}")
    print(f"Saved Markdown report to: {md_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
