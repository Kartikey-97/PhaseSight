#!/usr/bin/env python3
"""Experiment 0C Part 1: Benchmark 3 Sub-Pixel Translation Estimators.

Compares three drop-in 2D sub-pixel displacement estimators on:
  1. Experiment 0A (exact Fourier-shifted band-limited speckle: float32,
     uint8_noise_free, uint8_sigma_0.5; 64x64 & 128x128; A = 0.02..1.00 px)
  2. Experiment 0B (Kang 500 FPS Rotor Benchmark 1000/2000/3000 RPM,
     Target_D <-> Ch#1 and Target_C <-> Ch#4)
  3. Per-patch CPU latency (ms/patch and ms/Target+Anchor pair) for 64x64 & 128x128

Estimators evaluated:
  - phase_correlate : OpenCV cv2.phaseCorrelate baseline
  - upsampled_zncc  : Two-stage Guizar-Sicairos matrix-multiply DFT upsampling
                      (usfac=100) on zero-mean Hann-windowed unwhitened cross-power
                      spectrum F_cur * conj(F_ref)
  - ic_lucas_kanade : Coarse integer FFT shift + 6-iter Inverse Compositional
                      Gauss-Newton Lucas-Kanade with precomputed Hann gradients,
                      2x2 Hessian, and cv2.INTER_CUBIC warping
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.analysis import analyse_displacement  # noqa: E402
from phasesight.tracker import ROI, _normalise_patch  # noqa: E402
from tools.ml_audit.experiment0_optical_honesty import (  # noqa: E402
    KANG_SENSORS_DIR,
    KANG_VIDEOS_DIR,
    ORDERS,
    PHYSICAL_CAMERA_FPS,
    PHYSICAL_SENSOR_FS,
    _make_bandlimited_speckle,
    _match_roi_across_camera_shift,
    compute_order_band_metrics,
    displacement_psd_to_velocity_psd,
    vector_similarity,
)


# ---------------------------------------------------------------------------
# Three Drop-In Patch Estimators
# ---------------------------------------------------------------------------


class _PhaseCorrelateEstimator:
    """Baseline OpenCV cv2.phaseCorrelate estimator."""

    name = "phase_correlate"

    def __init__(self, ref_norm: np.ndarray, window: np.ndarray) -> None:
        self.ref_norm = np.ascontiguousarray(ref_norm, dtype=np.float32)
        self.window = np.ascontiguousarray(window, dtype=np.float32)

    def estimate(self, cur_norm: np.ndarray) -> tuple[float, float, float]:
        (dx, dy), raw_resp = cv2.phaseCorrelate(self.ref_norm, cur_norm, self.window)
        return float(dx), float(dy), float(np.clip(raw_resp, 0.0, 1.0))


class _UpsampledZnccEstimator:
    """Two-stage Guizar-Sicairos DFT upsampling (usfac=100) on unwhitened Hann ZNCC."""

    name = "upsampled_zncc"

    def __init__(
        self, ref_norm: np.ndarray, window: np.ndarray, upsample_factor: int = 100
    ) -> None:
        self.h, self.w = ref_norm.shape[:2]
        self.window = np.ascontiguousarray(window, dtype=np.float32)
        self.usfac = int(upsample_factor)

        rw = ref_norm.astype(np.float32, copy=False) * self.window
        rw = rw - float(np.mean(rw))
        self.ref_energy = float(np.sum(rw * rw))
        self.f_ref_conj = np.conj(np.fft.fft2(rw)).astype(np.complex64)

        self.ky = np.fft.fftfreq(self.h).astype(np.float32)
        self.kx = np.fft.fftfreq(self.w).astype(np.float32)

        # Stage 1: coarse 0.1 px grid over [-0.6, +0.6] (13 points)
        self.g1 = np.linspace(-0.6, 0.6, 13, dtype=np.float32)
        self.ker_y1 = np.exp(
            2j * math.pi * self.g1[:, None] * self.ky[None, :]
        ).astype(np.complex64)
        self.ker_x1 = np.exp(
            2j * math.pi * self.kx[:, None] * self.g1[None, :]
        ).astype(np.complex64)

        # Stage 2: fine 1/usfac px grid over [-0.10, +0.10] (21 points at usfac=100)
        n_fine = int(round(0.20 * self.usfac)) + 1
        self.g2 = np.linspace(-0.10, 0.10, n_fine, dtype=np.float32)
        self.ker_y2 = np.exp(
            2j * math.pi * self.g2[:, None] * self.ky[None, :]
        ).astype(np.complex64)
        self.ker_x2 = np.exp(
            2j * math.pi * self.kx[:, None] * self.g2[None, :]
        ).astype(np.complex64)

    def estimate(self, cur_norm: np.ndarray) -> tuple[float, float, float]:
        cw = cur_norm.astype(np.float32, copy=False) * self.window
        cw = cw - float(np.mean(cw))
        cur_energy = float(np.sum(cw * cw))
        denom = math.sqrt(self.ref_energy * cur_energy)
        if denom <= 1e-12:
            return 0.0, 0.0, 0.0

        cc_spec = np.fft.fft2(cw).astype(np.complex64) * self.f_ref_conj
        cc_coarse = np.fft.ifft2(cc_spec).real
        iy, ix = divmod(int(np.argmax(cc_coarse)), self.w)
        ry0 = iy if iy < self.h // 2 else iy - self.h
        rx0 = ix if ix < self.w // 2 else ix - self.w

        # Stage 1 (0.1 px resolution)
        sy1 = np.exp(2j * math.pi * self.ky * ry0).astype(np.complex64)[:, None]
        sx1 = np.exp(2j * math.pi * self.kx * rx0).astype(np.complex64)[None, :]
        cc1 = (self.ker_y1 @ (cc_spec * sy1 * sx1) @ self.ker_x1).real
        s1y, s1x = divmod(int(np.argmax(cc1)), len(self.g1))
        ry1 = ry0 + float(self.g1[s1y])
        rx1 = rx0 + float(self.g1[s1x])

        # Stage 2 (0.01 px resolution)
        sy2 = np.exp(2j * math.pi * self.ky * ry1).astype(np.complex64)[:, None]
        sx2 = np.exp(2j * math.pi * self.kx * rx1).astype(np.complex64)[None, :]
        cc2 = (self.ker_y2 @ (cc_spec * sy2 * sx2) @ self.ker_x2).real / float(
            self.h * self.w
        )
        s2y, s2x = divmod(int(np.argmax(cc2)), len(self.g2))
        peak_val = float(cc2[s2y, s2x])
        dx = float(rx1 + self.g2[s2x])
        dy = float(ry1 + self.g2[s2y])
        resp = float(np.clip(peak_val / denom, 0.0, 1.0))
        return dx, dy, resp


class _ICLucasKanadeEstimator:
    """Coarse FFT integer shift + 6-iter Inverse Compositional Gauss-Newton LK."""

    name = "ic_lucas_kanade"

    def __init__(
        self,
        ref_norm: np.ndarray,
        window: np.ndarray,
        *,
        max_iters: int = 6,
        min_response: float = 0.15,
    ) -> None:
        self.h, self.w = ref_norm.shape[:2]
        self.ref_norm = np.ascontiguousarray(ref_norm, dtype=np.float32)
        self.window = np.ascontiguousarray(window, dtype=np.float32)
        self.max_iters = int(max_iters)
        self.min_response = float(min_response)

        rw = self.ref_norm * self.window
        rw = rw - float(np.mean(rw))
        self.f_ref_conj = np.conj(np.fft.fft2(rw)).astype(np.complex64)

        self.w_sum = float(np.sum(self.window))
        t_mean = float(np.sum(self.window * self.ref_norm)) / max(self.w_sum, 1e-12)
        self.ref_w_centered = self.ref_norm - t_mean
        self.ref_w_energy = float(np.sum(self.window * (self.ref_w_centered ** 2)))

        iy_grad, ix_grad = np.gradient(self.ref_norm.astype(np.float64))
        self.w_ix = np.ascontiguousarray(self.window * ix_grad, dtype=np.float32)
        self.w_iy = np.ascontiguousarray(self.window * iy_grad, dtype=np.float32)

        hxx = float(np.sum(self.w_ix * ix_grad))
        hxy = float(np.sum(self.w_ix * iy_grad))
        hyy = float(np.sum(self.w_iy * iy_grad))

        trace_h = hxx + hyy
        ridge = max(1e-6, 1e-4 * trace_h)
        hxx_d = hxx + ridge
        hyy_d = hyy + ridge
        det = hxx_d * hyy_d - hxy * hxy
        if det <= 1e-12:
            self.h_inv = None
        else:
            inv_det = 1.0 / det
            self.h_inv = (hyy_d * inv_det, -hxy * inv_det, hxx_d * inv_det)

    def _coarse_integer_shift(self, cur_norm: np.ndarray) -> tuple[int, int]:
        cw = cur_norm * self.window
        cw = cw - float(np.mean(cw))
        cc = np.fft.ifft2(np.fft.fft2(cw).astype(np.complex64) * self.f_ref_conj).real
        iy, ix = divmod(int(np.argmax(cc)), self.w)
        ry0 = iy if iy < self.h // 2 else iy - self.h
        rx0 = ix if ix < self.w // 2 else ix - self.w
        return rx0, ry0

    def _compute_weighted_zncc(self, warped: np.ndarray) -> float:
        i_mean = float(np.sum(self.window * warped)) / max(self.w_sum, 1e-12)
        i_c = warped - i_mean
        i_energy = float(np.sum(self.window * (i_c * i_c)))
        denom = math.sqrt(self.ref_w_energy * i_energy)
        if denom <= 1e-12:
            return 0.0
        num = float(np.sum(self.window * self.ref_w_centered * i_c))
        return float(np.clip(num / denom, 0.0, 1.0))

    def estimate(self, cur_norm: np.ndarray) -> tuple[float, float, float]:
        cur_f32 = np.ascontiguousarray(cur_norm, dtype=np.float32)
        if self.h_inv is None or self.ref_w_energy <= 1e-12:
            return 0.0, 0.0, 0.0

        dx0, dy0 = self._coarse_integer_shift(cur_f32)
        px = float(dx0)
        py = float(dy0)
        h00, h01, h11 = self.h_inv

        m = np.array([[1.0, 0.0, px], [0.0, 1.0, py]], dtype=np.float32)
        diverged = False

        for _ in range(self.max_iters):
            m[0, 2] = px
            m[1, 2] = py
            warped = cv2.warpAffine(
                cur_f32,
                m,
                (self.w, self.h),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            err = warped - self.ref_norm
            bx = float(np.sum(self.w_ix * err))
            by = float(np.sum(self.w_iy * err))
            dp_x = h00 * bx + h01 * by
            dp_y = h01 * bx + h11 * by

            step = math.hypot(dp_x, dp_y)
            if not math.isfinite(step) or step > 2.0:
                diverged = True
                break

            px -= dp_x
            py -= dp_y
            if math.hypot(px - dx0, py - dy0) > 2.5:
                diverged = True
                break
            if step < 1e-4:
                break

        if diverged:
            m[0, 2] = float(dx0)
            m[1, 2] = float(dy0)
            warped_coarse = cv2.warpAffine(
                cur_f32,
                m,
                (self.w, self.h),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            coarse_ncc = self._compute_weighted_zncc(warped_coarse)
            return float(dx0), float(dy0), float(min(coarse_ncc, self.min_response * 0.5))

        m[0, 2] = px
        m[1, 2] = py
        warped_final = cv2.warpAffine(
            cur_f32,
            m,
            (self.w, self.h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return float(px), float(py), self._compute_weighted_zncc(warped_final)


ESTIMATOR_FACTORIES: dict[str, Callable[[np.ndarray, np.ndarray], Any]] = {
    "phase_correlate": _PhaseCorrelateEstimator,
    "upsampled_zncc": _UpsampledZnccEstimator,
    "ic_lucas_kanade": _ICLucasKanadeEstimator,
}


# ---------------------------------------------------------------------------
# Single-Pass Benchmarks Across All 3 Estimators
# ---------------------------------------------------------------------------


def run_exp0a_comparison(
    estimators: list[str],
    target_speckle: np.ndarray,
    anchor_speckle: np.ndarray,
    kx_grid: np.ndarray,
) -> dict[str, Any]:
    """Generate each Exp 0A video stack once and evaluate all estimators on it."""
    h, w = target_speckle.shape
    f_target = np.fft.fft2(target_speckle)
    fs = 60.0
    n_frames = 600
    f_tone = 8.5
    nperseg = 256
    t = np.arange(n_frames, dtype=np.float64) / fs
    amplitudes = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00]
    roi_sizes = [64, 128]
    conditions = ["float32_noise_free", "uint8_noise_free", "uint8_sigma_0.5"]
    anchor_b = np.broadcast_to(anchor_speckle[None, :, :], (n_frames, h, w))

    per_est: dict[str, dict[str, Any]] = {
        est: {"rows": [], "latencies_ms": {64: [], 128: []}} for est in estimators
    }

    for cond in conditions:
        for amp in amplitudes:
            dx_true = amp * np.sin(2.0 * math.pi * f_tone * t)
            phases = np.exp(-2j * math.pi * kx_grid[None, :, :] * dx_true[:, None, None])
            shifted_tgt = np.fft.ifft2(f_target[None, :, :] * phases, axes=(-2, -1)).real
            frames_f64 = np.concatenate([anchor_b, shifted_tgt], axis=2)

            if cond == "float32_noise_free":
                frames = frames_f64.astype(np.float32)
            elif cond == "uint8_noise_free":
                frames = np.clip(np.rint(frames_f64), 0, 255).astype(np.uint8)
            else:
                rng = np.random.default_rng(1000 + int(round(amp * 100)))
                frames = np.clip(
                    np.rint(frames_f64 + rng.normal(0.0, 0.5, frames_f64.shape)), 0, 255
                ).astype(np.uint8)

            for sz in roi_sizes:
                a_roi = ROI(128 - sz // 2, 128 - sz // 2, sz, sz)
                t_roi = ROI(w + 128 - sz // 2, 128 - sz // 2, sz, sz)
                win = cv2.createHanningWindow((sz, sz), cv2.CV_32F)

                # Pre-crop and normalize patches once per stack
                t_patches = [_normalise_patch(t_roi.crop(frames[i])) for i in range(n_frames)]
                a_patches = [_normalise_patch(a_roi.crop(frames[i])) for i in range(n_frames)]

                for est in estimators:
                    factory = ESTIMATOR_FACTORIES[est]
                    t_est = factory(t_patches[0], win)
                    a_est = factory(a_patches[0], win)

                    meas = np.empty(n_frames, dtype=np.float64)
                    t0 = time.perf_counter()
                    for i in range(n_frames):
                        tdx, _, tresp = t_est.estimate(t_patches[i])
                        adx, _, aresp = a_est.estimate(a_patches[i])
                        meas[i] = 0.0 if (tresp < 0.15 or aresp < 0.15) else (tdx - adx)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    per_est[est]["latencies_ms"][sz].append(elapsed_ms / n_frames)

                    spec = analyse_displacement(
                        t, meas, min_frequency_hz=0.5, max_frequency_hz=28.0, nperseg=nperseg
                    )
                    freqs, psd = spec.frequencies_hz, spec.psd_px2_per_hz
                    df = float(freqs[1] - freqs[0])
                    bw = max(0.08 * f_tone, 1.5 * df)
                    energies = {
                        k: float(np.sum(psd[np.abs(freqs - k * f_tone) <= bw]) * df)
                        for k in (1, 2, 3, 4)
                    }
                    e1 = max(energies[1], 1e-30)
                    amp_2x_pct = float(100.0 * math.sqrt(max(energies[2], 0.0) / e1))
                    amp_3x_pct = float(100.0 * math.sqrt(max(energies[3], 0.0) / e1))
                    thd_pct = float(
                        100.0
                        * math.sqrt(max(energies[2] + energies[3] + energies[4], 0.0) / e1)
                    )
                    rmse_px = float(np.sqrt(np.mean((meas - dx_true) ** 2)))
                    in_gate = amp >= 0.10 - 1e-12
                    passed = (amp_2x_pct < 5.0 and amp_3x_pct < 5.0) if in_gate else None

                    per_est[est]["rows"].append(
                        {
                            "condition": cond,
                            "roi_size": sz,
                            "amplitude_px": amp,
                            "rmse_px": rmse_px,
                            "amp_2x_pct": amp_2x_pct,
                            "amp_3x_pct": amp_3x_pct,
                            "thd_pct": thd_pct,
                            "in_gate": in_gate,
                            "passed": passed,
                        }
                    )

    summaries: dict[str, Any] = {}
    for est in estimators:
        rows = per_est[est]["rows"]
        gc = {
            cond: {
                "passed": sum(1 for r in rows if r["condition"] == cond and r["in_gate"] and r["passed"]),
                "total": sum(1 for r in rows if r["condition"] == cond and r["in_gate"]),
            }
            for cond in conditions
        }
        noisy_rows = [r for r in rows if r["condition"] == "uint8_sigma_0.5"]
        rmse_by_amp = {
            amp: float(np.mean([r["rmse_px"] for r in noisy_rows if r["amplitude_px"] == amp]))
            for amp in (0.10, 0.20, 0.35, 1.00)
        }
        summaries[est] = {
            "rows": rows,
            "gate_by_condition": gc,
            "noisy_mean_rmse_by_amp": rmse_by_amp,
            "median_pair_latency_ms_64": float(np.median(per_est[est]["latencies_ms"][64])),
            "median_pair_latency_ms_128": float(np.median(per_est[est]["latencies_ms"][128])),
        }
    return summaries


def run_kang_comparison(estimators: list[str]) -> dict[str, Any]:
    """Decode each Kang steady-state video once and evaluate all 3 estimators."""
    ref_cap = cv2.VideoCapture(str(KANG_VIDEOS_DIR / "1000rpm-Unb1.avi"))
    _, f0_ref = ref_cap.read()
    ref_cap.release()
    ref_gray = cv2.cvtColor(f0_ref, cv2.COLOR_BGR2GRAY)

    anchor_ref = ROI(600, 560, 64, 64)
    target_d_ref = ROI(250, 460, 64, 64)
    target_c_ref = ROI(850, 460, 64, 64)
    pairings = [("Target_D_vs_Ch1", target_d_ref, 1), ("Target_C_vs_Ch4", target_c_ref, 4)]
    win = cv2.createHanningWindow((64, 64), cv2.CV_32F)

    per_est_rows: dict[str, list[dict[str, Any]]] = {est: [] for est in estimators}

    for rpm in (1000, 2000, 3000):
        nom_f1 = rpm / 60.0
        for unb in (1, 2, 3):
            cond = f"{rpm}rpm-Unb{unb}"
            s_data = np.loadtxt(KANG_SENSORS_DIR / f"{cond}.csv", delimiter=",")
            cap = cv2.VideoCapture(str(KANG_VIDEOS_DIR / f"{cond}.avi"))
            frames_gray = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            cap.release()

            if unb == 2:
                a_roi, _ = _match_roi_across_camera_shift(ref_gray, frames_gray[0], anchor_ref)
            else:
                a_roi = anchor_ref
            a_patches = [_normalise_patch(a_roi.crop(fr)) for fr in frames_gray]

            for p_name, ref_t_roi, ch in pairings:
                if unb == 2:
                    t_roi, _ = _match_roi_across_camera_shift(
                        ref_gray, frames_gray[0], ref_t_roi
                    )
                else:
                    t_roi = ref_t_roi
                t_patches = [_normalise_patch(t_roi.crop(fr)) for fr in frames_gray]

                ts_s = np.arange(len(s_data), dtype=np.float64) / PHYSICAL_SENSOR_FS
                spec_s = analyse_displacement(ts_s, s_data[:, ch - 1], nperseg=512)
                ms_disp = compute_order_band_metrics(
                    spec_s.frequencies_hz, spec_s.psd_px2_per_hz, nom_f1, PHYSICAL_SENSOR_FS
                )
                pvv_s = displacement_psd_to_velocity_psd(
                    spec_s.frequencies_hz, spec_s.psd_px2_per_hz
                )
                ms_vel = compute_order_band_metrics(
                    spec_s.frequencies_hz, pvv_s, nom_f1, PHYSICAL_SENSOR_FS
                )
                okeys = [str(k) for k in ORDERS]
                vs = np.array([ms_vel["order_energy"][k] for k in okeys])

                ts_c = np.arange(1, len(frames_gray), dtype=np.float64) / PHYSICAL_CAMERA_FPS

                for est in estimators:
                    factory = ESTIMATOR_FACTORIES[est]
                    t_est = factory(t_patches[0], win)
                    a_est = factory(a_patches[0], win)

                    dys = np.empty(len(frames_gray) - 1, dtype=np.float64)
                    rejected = 0
                    for i in range(1, len(frames_gray)):
                        _, tdy, tresp = t_est.estimate(t_patches[i])
                        _, ady, aresp = a_est.estimate(a_patches[i])
                        if tresp < 0.15 or aresp < 0.15:
                            rejected += 1
                            dys[i - 1] = 0.0
                        else:
                            dys[i - 1] = tdy - ady

                    spec_c = analyse_displacement(ts_c, dys, nperseg=256)
                    mc_disp = compute_order_band_metrics(
                        spec_c.frequencies_hz,
                        spec_c.psd_px2_per_hz,
                        nom_f1,
                        PHYSICAL_CAMERA_FPS,
                    )
                    pvv_c = displacement_psd_to_velocity_psd(
                        spec_c.frequencies_hz, spec_c.psd_px2_per_hz
                    )
                    mc_vel = compute_order_band_metrics(
                        spec_c.frequencies_hz, pvv_c, nom_f1, PHYSICAL_CAMERA_FPS
                    )
                    vc = np.array([mc_vel["order_energy"][k] for k in okeys])
                    cos_raw, _ = vector_similarity(vc, vs)

                    per_est_rows[est].append(
                        {
                            "condition": cond,
                            "rpm": rpm,
                            "pairing": p_name,
                            "rejected_frames": rejected,
                            "vel_cos_raw": cos_raw,
                            "abs_2x_1x_err_db": abs(
                                mc_disp["ratio_2x_1x_db"] - ms_disp["ratio_2x_1x_db"]
                            ),
                            "cam_2x_1x_db": mc_disp["ratio_2x_1x_db"],
                            "sen_2x_1x_db": ms_disp["ratio_2x_1x_db"],
                        }
                    )

    out: dict[str, Any] = {}
    for est in estimators:
        rows = per_est_rows[est]
        by_rpm = {
            rpm: {
                "mean_vel_cos": float(np.mean([r["vel_cos_raw"] for r in rows if r["rpm"] == rpm])),
                "mean_2x_1x_err_db": float(
                    np.mean([r["abs_2x_1x_err_db"] for r in rows if r["rpm"] == rpm])
                ),
                "total_rejected": sum(r["rejected_frames"] for r in rows if r["rpm"] == rpm),
            }
            for rpm in (1000, 2000, 3000)
        }
        out[est] = {"rows": rows, "by_rpm": by_rpm}
    return out


def main() -> None:
    tgt, kx_grid, _ = _make_bandlimited_speckle(256, 256, target_std=45.0, seed=42)
    anc, _, _ = _make_bandlimited_speckle(256, 256, target_std=45.0, seed=99)

    estimators = ["phase_correlate", "upsampled_zncc", "ic_lucas_kanade"]
    print("Running Exp 0A benchmark across all 3 estimators...")
    exp0a_all = run_exp0a_comparison(estimators, tgt, anc, kx_grid)
    print("Running Kang 500 FPS benchmark across all 3 estimators...")
    kang_all = run_kang_comparison(estimators)

    all_out = {
        est: {"exp0a": exp0a_all[est], "kang": kang_all[est]} for est in estimators
    }

    lines = [
        "",
        "### Sub-Pixel Estimator Benchmark Summary",
        "",
        "| Estimator | Exp0A f32 | Exp0A u8 | Exp0A u8+0.5 | RMSE@0.10 | RMSE@0.20 | RMSE@0.35 | RMSE@1.00 | Kang 1000 Cos | Kang 2000 Cos | Kang 3000 Cos | Kang 3000 2X Err (dB) | Rejected | Lat 64 (ms/pair) | Lat 128 (ms/pair) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for est in estimators:
        e0 = all_out[est]["exp0a"]
        kg = all_out[est]["kang"]
        gc = e0["gate_by_condition"]
        rm = e0["noisy_mean_rmse_by_amp"]
        by_rpm = kg["by_rpm"]
        rej = sum(v["total_rejected"] for v in by_rpm.values())
        lines.append(
            f"| `{est}` | "
            f"{gc['float32_noise_free']['passed']}/{gc['float32_noise_free']['total']} | "
            f"{gc['uint8_noise_free']['passed']}/{gc['uint8_noise_free']['total']} | "
            f"{gc['uint8_sigma_0.5']['passed']}/{gc['uint8_sigma_0.5']['total']} | "
            f"{rm[0.10]:.4f} | {rm[0.20]:.4f} | {rm[0.35]:.4f} | {rm[1.00]:.4f} | "
            f"{by_rpm[1000]['mean_vel_cos']:.4f} | {by_rpm[2000]['mean_vel_cos']:.4f} | "
            f"{by_rpm[3000]['mean_vel_cos']:.4f} | {by_rpm[3000]['mean_2x_1x_err_db']:.2f} | "
            f"{rej} | {e0['median_pair_latency_ms_64']:.3f} | {e0['median_pair_latency_ms_128']:.3f} |"
        )
    lines.append("")
    summary_md = "\n".join(lines)
    print(summary_md)

    out_dir = REPO_ROOT / "reports" / "ml_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "estimator_benchmark.json").write_text(
        json.dumps(all_out, indent=2), encoding="utf-8"
    )
    print(f"Saved: {(out_dir / 'estimator_benchmark.json').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
