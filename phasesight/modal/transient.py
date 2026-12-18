"""Non-stationary multi-point STFT spectrogram, Campbell order analysis, and localized ODS slices."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy import signal

from phasesight.metrology.validity import CROSS_PHASE, MeasurementValidity
from phasesight.modal.csd import _max_false_run
from phasesight.virtual_sensors.models import OdsResult


CampbellMode = Literal["TACHOMETER_ASSISTED", "TACHOMETER_LESS_RIDGE_ESTIMATE"]
OrderTrackingMethod = Literal["STFT_RPM_SLICED_ORDER_TRACKING", "RIDGE_TRACKING_ESTIMATE"]


@dataclass(frozen=True)
class MultipointStftResult:
    """Synchronized complex STFT and magnitude spectrogram across M virtual sensors."""

    freqs_hz: np.ndarray  # (F,) float64
    times_s: np.ndarray  # (K_t,) float64
    sensor_ids: list[str]  # (M,)
    stft_complex: np.ndarray  # (M, F, K_t) complex128 (one-sided peak amplitude scaling)
    magnitude_spectrogram: np.ndarray  # (F, K_t) float64 aggregated valid RMS magnitude across sensors
    ridge_freqs_hz: np.ndarray  # (K_t,) float64 instantaneous dominant ridge
    ridge_amplitudes: np.ndarray  # (K_t,) float64
    fs_hz: float
    df_hz: float
    dt_s: float
    channel_valid: list[bool]
    overlap_frac: float = 0.75
    nperseg: int = 256

    def to_dict(self, *, include_complex: bool = False) -> dict[str, Any]:
        """Serialize STFT summary and time-frequency spectrogram arrays to JSON-safe dict."""
        payload: dict[str, Any] = {
            "freqs_hz": np.asarray(self.freqs_hz, dtype=np.float64).tolist(),
            "times_s": np.asarray(self.times_s, dtype=np.float64).tolist(),
            "sensor_ids": list(self.sensor_ids),
            "magnitude_spectrogram": np.asarray(self.magnitude_spectrogram, dtype=np.float64).tolist(),
            "ridge_freqs_hz": np.asarray(self.ridge_freqs_hz, dtype=np.float64).tolist(),
            "ridge_amplitudes": np.asarray(self.ridge_amplitudes, dtype=np.float64).tolist(),
            "fs_hz": float(self.fs_hz),
            "df_hz": float(self.df_hz),
            "dt_s": float(self.dt_s),
            "channel_valid": list(self.channel_valid),
            "overlap_frac": float(self.overlap_frac),
            "nperseg": int(self.nperseg),
        }
        if include_complex:
            z = np.asarray(self.stft_complex, dtype=np.complex128)
            payload["stft_real"] = z.real.tolist()
            payload["stft_imag"] = z.imag.tolist()
        return payload


@dataclass(frozen=True)
class OrderCurve:
    """Instantaneous frequency and STFT amplitude tracked along one harmonic order."""

    order_multiple: float
    times_s: list[float]
    rpms: list[float]
    order_freqs_hz: list[float]
    amplitudes: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize order-tracking curve to JSON-safe dictionary."""
        return {
            "order_multiple": float(self.order_multiple),
            "times_s": list(self.times_s),
            "rpms": list(self.rpms),
            "order_freqs_hz": list(self.order_freqs_hz),
            "amplitudes": list(self.amplitudes),
        }


@dataclass(frozen=True)
class ResonanceCrossing:
    """Candidate resonance crossing identified on Campbell order tracks or ridges."""

    time_s: float
    frequency_hz: float
    amplitude: float
    prominence_db: float
    rpm: float | None
    order_multiple: float | None
    aligns_with_structural_ridge: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize resonance crossing candidate to JSON-safe dictionary."""
        return {
            "time_s": float(self.time_s),
            "frequency_hz": float(self.frequency_hz),
            "amplitude": float(self.amplitude),
            "prominence_db": float(self.prominence_db),
            "rpm": float(self.rpm) if self.rpm is not None else None,
            "order_multiple": float(self.order_multiple) if self.order_multiple is not None else None,
            "aligns_with_structural_ridge": bool(self.aligns_with_structural_ridge),
            "note": self.note,
        }


@dataclass(frozen=True)
class CampbellResult:
    """Transient Campbell diagram and resonance-crossing summary."""

    mode: CampbellMode
    order_tracking_method: OrderTrackingMethod
    mode_disclosure: str
    times_s: list[float]
    freqs_hz: list[float]
    rpms_at_times: list[float] | None
    ridge_freqs_hz: list[float]
    ridge_amplitudes: list[float]
    structural_ridge_freqs_hz: list[float]
    order_curves: list[OrderCurve] = field(default_factory=list)
    candidate_crossings: list[ResonanceCrossing] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Campbell diagram metadata, order tracks, and crossings to JSON."""
        return {
            "mode": self.mode,
            "order_tracking_method": self.order_tracking_method,
            "mode_disclosure": self.mode_disclosure,
            "times_s": list(self.times_s),
            "freqs_hz": list(self.freqs_hz),
            "rpms_at_times": list(self.rpms_at_times) if self.rpms_at_times is not None else None,
            "ridge_freqs_hz": list(self.ridge_freqs_hz),
            "ridge_amplitudes": list(self.ridge_amplitudes),
            "structural_ridge_freqs_hz": list(self.structural_ridge_freqs_hz),
            "order_curves": [o.to_dict() for o in self.order_curves],
            "candidate_crossings": [c.to_dict() for c in self.candidate_crossings],
        }


def compute_multipoint_stft(
    signals: np.ndarray,
    fs_hz: float,
    sensor_ids: Sequence[str],
    nperseg: int = 256,
    overlap_frac: float = 0.75,
    f_max_hz: float | None = None,
    *,
    axis_valid_mask: np.ndarray | None = None,
    max_consecutive_gap: int = 3,
    min_valid_fraction: float = 0.50,
) -> MultipointStftResult:
    """Compute synchronized complex one-sided STFT across M channels plus dominant frequency ridge."""
    sig = np.asarray(signals, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"signals must have shape (M, T), got {sig.shape}")
    n_channels, n_samples = sig.shape
    if n_channels < 1:
        raise ValueError("compute_multipoint_stft requires at least 1 channel")
    if n_samples < 16:
        raise ValueError(f"compute_multipoint_stft requires >= 16 time samples, got {n_samples}")

    fs = float(fs_hz)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs_hz must be finite and > 0, got {fs_hz}")

    clean_ids = [str(s).strip() for s in sensor_ids]
    if len(clean_ids) != n_channels or any(not s for s in clean_ids):
        raise ValueError("sensor_ids length must match M and contain non-empty strings")
    if len(set(clean_ids)) != len(clean_ids):
        raise ValueError("sensor_ids must be unique")

    ov = float(overlap_frac)
    if not math.isfinite(ov) or ov < 0.0 or ov >= 1.0:
        raise ValueError(f"overlap_frac must lie in [0, 1), got {overlap_frac}")

    eff_nperseg = min(max(16, int(nperseg)), n_samples)
    noverlap = min(eff_nperseg - 1, max(0, int(round(ov * eff_nperseg))))
    step = eff_nperseg - noverlap

    if axis_valid_mask is not None:
        ext_mask = np.asarray(axis_valid_mask, dtype=bool)
        if ext_mask.shape != (n_channels, n_samples):
            raise ValueError(
                f"axis_valid_mask shape {ext_mask.shape} must match signals shape {(n_channels, n_samples)}"
            )
    else:
        ext_mask = None

    channel_valid: list[bool] = []
    min_needed = max(16, int(math.ceil(float(min_valid_fraction) * n_samples)))

    stft_list: list[np.ndarray | None] = []
    freqs_ref: np.ndarray | None = None
    times_ref: np.ndarray | None = None

    for m in range(n_channels):
        finite_m = np.isfinite(sig[m])
        mask_m = finite_m & ext_mask[m] if ext_mask is not None else finite_m
        n_valid = int(np.sum(mask_m))
        max_gap = _max_false_run(mask_m)
        if n_valid < min_needed or max_gap > int(max_consecutive_gap) or n_valid < 2:
            channel_valid.append(False)
            stft_list.append(None)
            continue

        if np.all(mask_m):
            trace_m = sig[m]
        else:
            valid_idx = np.flatnonzero(mask_m)
            trace_m = np.interp(np.arange(n_samples), valid_idx, sig[m, valid_idx])

        f_arr, t_arr, z_m = signal.stft(
            trace_m,
            fs=fs,
            window="hann",
            nperseg=eff_nperseg,
            noverlap=noverlap,
            detrend="constant",
            return_onesided=True,
            boundary=None,
            padded=False,
            scaling="spectrum",
        )
        # Convert scipy one-sided spectrum (A/2 at interior positive bins) to peak sinusoid amplitude A
        z_scaled = np.asarray(z_m, dtype=np.complex128).copy()
        if eff_nperseg % 2 == 0 and len(f_arr) > 2:
            z_scaled[1:-1, :] *= 2.0
        elif len(f_arr) > 1:
            z_scaled[1:, :] *= 2.0

        freqs_ref = np.asarray(f_arr, dtype=np.float64)
        times_ref = np.asarray(t_arr, dtype=np.float64)
        channel_valid.append(True)
        stft_list.append(z_scaled)

    if freqs_ref is None or times_ref is None:
        # Fallback grid when every channel was invalid
        freqs_ref = np.fft.rfftfreq(eff_nperseg, d=1.0 / fs)
        n_wins = max(1, 1 + (n_samples - eff_nperseg) // max(1, step))
        times_ref = (np.arange(n_wins, dtype=np.float64) * step + 0.5 * eff_nperseg) / fs

    eff_f_max = min(float(f_max_hz), 0.49 * fs) if f_max_hz is not None else 0.45 * fs
    keep_f = freqs_ref <= max(eff_f_max, freqs_ref[1] if len(freqs_ref) > 1 else fs * 0.45)
    if not np.any(keep_f):
        keep_f = np.ones(len(freqs_ref), dtype=bool)
    freqs_out = freqs_ref[keep_f]
    n_f = len(freqs_out)
    n_t = len(times_ref)

    z_all = np.zeros((n_channels, n_f, n_t), dtype=np.complex128)
    for m, z_m in enumerate(stft_list):
        if z_m is not None:
            z_all[m] = z_m[keep_f, :]

    valid_idx_m = [m for m, ok in enumerate(channel_valid) if ok]
    if valid_idx_m:
        pow_spec = np.mean(np.abs(z_all[valid_idx_m]) ** 2, axis=0)
        mag_spec = np.sqrt(np.maximum(pow_spec, 0.0))
    else:
        mag_spec = np.zeros((n_f, n_t), dtype=np.float64)

    df_hz = float(freqs_out[1] - freqs_out[0]) if n_f >= 2 else (fs / float(eff_nperseg))
    dt_s = float(times_ref[1] - times_ref[0]) if n_t >= 2 else (step / fs)

    pos_f_mask = freqs_out > 0.0
    pos_idx = np.flatnonzero(pos_f_mask)
    ridge_freqs = np.zeros(n_t, dtype=np.float64)
    ridge_amps = np.zeros(n_t, dtype=np.float64)

    if pos_idx.size > 0 and n_t > 0:
        freqs_pos = freqs_out[pos_idx]
        log_mag = np.log(np.maximum(mag_spec[pos_idx, :], 1e-12))
        # Viterbi DP continuous ridge tracking prevents instantaneous multi-harmonic jumps
        # while easily following real speed ramps (scaling slew allowance with frame step dt_s).
        step_scale_hz = max(2.5, 28.0 * max(dt_s, 0.04))
        df_mat = freqs_pos[:, None] - freqs_pos[None, :]
        trans_cost = -0.5 * (df_mat / step_scale_hz) ** 2

        n_pos = pos_idx.size
        dp = np.empty((n_pos, n_t), dtype=np.float64)
        back = np.zeros((n_pos, n_t), dtype=np.int32)
        dp[:, 0] = log_mag[:, 0]
        for ti in range(1, n_t):
            cand = dp[:, ti - 1][None, :] + trans_cost
            best_prev = np.argmax(cand, axis=1)
            back[:, ti] = best_prev
            dp[:, ti] = cand[np.arange(n_pos), best_prev] + log_mag[:, ti]

        best_path = np.zeros(n_t, dtype=np.int32)
        best_path[-1] = int(np.argmax(dp[:, -1]))
        for ti in range(n_t - 1, 0, -1):
            best_path[ti - 1] = back[best_path[ti], ti]

        for ti in range(n_t):
            k = int(pos_idx[best_path[ti]])
            peak_amp = float(mag_spec[k, ti])
            ridge_amps[ti] = peak_amp
            # Sub-bin parabolic interpolation around STFT ridge bin
            if 0 < k < n_f - 1 and freqs_out[k - 1] > 0.0:
                y0, y1, y2 = float(mag_spec[k - 1, ti]), peak_amp, float(mag_spec[k + 1, ti])
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
                delta = max(-0.5, min(0.5, delta))
                ridge_freqs[ti] = float(freqs_out[k] + delta * df_hz)
            else:
                ridge_freqs[ti] = float(freqs_out[k])

    return MultipointStftResult(
        freqs_hz=freqs_out,
        times_s=times_ref,
        sensor_ids=clean_ids,
        stft_complex=z_all,
        magnitude_spectrogram=mag_spec,
        ridge_freqs_hz=ridge_freqs,
        ridge_amplitudes=ridge_amps,
        fs_hz=fs,
        df_hz=df_hz,
        dt_s=dt_s,
        channel_valid=channel_valid,
        overlap_frac=float(noverlap) / float(eff_nperseg),
        nperseg=int(eff_nperseg),
    )


def _detect_fixed_structural_ridges(
    freqs_hz: np.ndarray,
    mag_spec: np.ndarray,
    df_hz: float,
) -> list[float]:
    """Identify nearly stationary horizontal resonance frequencies across a transient sweep."""
    pos = np.flatnonzero(freqs_hz > max(0.5, 1.5 * df_hz))
    if pos.size < 5 or mag_spec.shape[1] < 3:
        return []
    # 75th-percentile and max envelope isolate persistent structural magnification zones
    p75 = np.percentile(mag_spec[pos, :], 75.0, axis=1)
    med_floor = max(float(np.median(p75)), 1e-12)
    peaks, _ = signal.find_peaks(p75, height=1.8 * med_floor, prominence=0.5 * med_floor, distance=max(2, int(round(1.5 / max(df_hz, 0.1)))))
    if peaks.size == 0 and float(np.max(p75)) >= 2.2 * med_floor:
        peaks = np.array([int(np.argmax(p75))], dtype=int)
    return [float(freqs_hz[pos[p]]) for p in peaks]


def build_campbell_analysis(
    stft: MultipointStftResult,
    rpm_trace_t_s: np.ndarray | Sequence[float] | None = None,
    rpm_trace_rpm: np.ndarray | Sequence[float] | None = None,
    orders: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
) -> CampbellResult:
    """Build transient Campbell diagram in TACHOMETER_ASSISTED or TACHOMETER_LESS_RIDGE_ESTIMATE mode."""
    times = np.asarray(stft.times_s, dtype=np.float64)
    freqs = np.asarray(stft.freqs_hz, dtype=np.float64)
    mag_spec = np.asarray(stft.magnitude_spectrogram, dtype=np.float64)
    structural_ridges = _detect_fixed_structural_ridges(freqs, mag_spec, stft.df_hz)

    if rpm_trace_t_s is not None and rpm_trace_rpm is not None:
        t_rpm = np.asarray(rpm_trace_t_s, dtype=np.float64)
        v_rpm = np.asarray(rpm_trace_rpm, dtype=np.float64)
        valid_rpm = np.isfinite(t_rpm) & np.isfinite(v_rpm)
        t_rpm = t_rpm[valid_rpm]
        v_rpm = v_rpm[valid_rpm]
        if len(t_rpm) < 2:
            raise ValueError("rpm_trace requires at least 2 valid finite (time_s, rpm) points")
        order_sort = np.argsort(t_rpm)
        t_rpm = t_rpm[order_sort]
        v_rpm = v_rpm[order_sort]

        rpm_at_t = np.interp(times, t_rpm, v_rpm)
        f1x_at_t = np.maximum(rpm_at_t, 0.0) / 60.0

        order_curves: list[OrderCurve] = []
        crossings: list[ResonanceCrossing] = []

        for ord_val in orders:
            ord_f = float(ord_val)
            ord_freqs = ord_f * f1x_at_t
            t_list: list[float] = []
            r_list: list[float] = []
            f_list: list[float] = []
            a_list: list[float] = []

            for ti in range(len(times)):
                fq = float(ord_freqs[ti])
                if fq <= 0.0 or fq > float(freqs[-1]):
                    continue
                tol = max(1.25 * stft.df_hz, 0.04 * fq)
                band = np.flatnonzero((freqs > 0.0) & (np.abs(freqs - fq) <= tol))
                if band.size == 0:
                    continue
                amp_val = float(np.max(mag_spec[band, ti]))
                t_list.append(float(times[ti]))
                r_list.append(float(rpm_at_t[ti]))
                f_list.append(fq)
                a_list.append(amp_val)

            if len(a_list) < 3:
                continue
            order_curves.append(
                OrderCurve(
                    order_multiple=ord_f,
                    times_s=t_list,
                    rpms=r_list,
                    order_freqs_hz=f_list,
                    amplitudes=a_list,
                )
            )

            amp_arr = np.asarray(a_list, dtype=np.float64)
            med_amp = max(float(np.median(amp_arr)), 1e-12)
            pks, _ = signal.find_peaks(
                amp_arr,
                height=1.5 * med_amp,
                prominence=max(0.20 * float(np.max(amp_arr) - med_amp), 0.3 * med_amp),
                distance=max(2, len(amp_arr) // 10),
            )
            if pks.size == 0 and float(np.max(amp_arr)) >= 1.8 * med_amp:
                pks = np.array([int(np.argmax(amp_arr))], dtype=int)

            for pk in pks:
                pk_i = int(pk)
                pk_amp = float(amp_arr[pk_i])
                pk_f = float(f_list[pk_i])
                prom_db = float(20.0 * math.log10(max(pk_amp, 1e-12) / med_amp))
                aligns = any(
                    abs(pk_f - sr_f) <= max(2.0 * stft.df_hz, 2.0)
                    for sr_f in structural_ridges
                )
                crossings.append(
                    ResonanceCrossing(
                        time_s=float(t_list[pk_i]),
                        frequency_hz=pk_f,
                        amplitude=pk_amp,
                        prominence_db=prom_db,
                        rpm=float(r_list[pk_i]),
                        order_multiple=ord_f,
                        aligns_with_structural_ridge=aligns,
                        note=(
                            f"{ord_f:.1f}X order peaks at {pk_f:.2f} Hz ({r_list[pk_i]:.0f} RPM, +{prom_db:.1f} dB)"
                            + ("; aligns with stationary structural ridge." if aligns else ".")
                        ),
                    )
                )

        crossings.sort(key=lambda c: c.prominence_db, reverse=True)
        return CampbellResult(
            mode="TACHOMETER_ASSISTED",
            order_tracking_method="STFT_RPM_SLICED_ORDER_TRACKING",
            mode_disclosure=(
                "Tachometer-assisted STFT RPM-sliced order tracking (STFT_RPM_SLICED_ORDER_TRACKING); "
                "extracts amplitudes along synchronous RPM-derived frequency bands rather than computed angle-domain resampling."
            ),
            times_s=times.tolist(),
            freqs_hz=freqs.tolist(),
            rpms_at_times=rpm_at_t.tolist(),
            ridge_freqs_hz=np.asarray(stft.ridge_freqs_hz, dtype=np.float64).tolist(),
            ridge_amplitudes=np.asarray(stft.ridge_amplitudes, dtype=np.float64).tolist(),
            structural_ridge_freqs_hz=structural_ridges,
            order_curves=order_curves,
            candidate_crossings=crossings,
        )

    # Mode B: Tachometer-less dominant ridge tracking
    r_amps = np.asarray(stft.ridge_amplitudes, dtype=np.float64)
    r_freqs = np.asarray(stft.ridge_freqs_hz, dtype=np.float64)
    crossings_b: list[ResonanceCrossing] = []
    if len(r_amps) >= 4:
        med_r = max(float(np.median(r_amps)), 1e-12)
        pks_b, _ = signal.find_peaks(
            r_amps,
            height=1.5 * med_r,
            prominence=max(0.20 * float(np.max(r_amps) - med_r), 0.3 * med_r),
            distance=max(2, len(r_amps) // 10),
        )
        if pks_b.size == 0 and float(np.max(r_amps)) >= 1.8 * med_r:
            pks_b = np.array([int(np.argmax(r_amps))], dtype=int)
        for pk in pks_b:
            pk_i = int(pk)
            pk_amp = float(r_amps[pk_i])
            pk_f = float(r_freqs[pk_i])
            prom_db = float(20.0 * math.log10(max(pk_amp, 1e-12) / med_r))
            aligns = any(abs(pk_f - sr_f) <= max(2.0 * stft.df_hz, 2.0) for sr_f in structural_ridges)
            crossings_b.append(
                ResonanceCrossing(
                    time_s=float(times[pk_i]),
                    frequency_hz=pk_f,
                    amplitude=pk_amp,
                    prominence_db=prom_db,
                    rpm=None,
                    order_multiple=None,
                    aligns_with_structural_ridge=aligns,
                    note=(
                        f"Tachometer-less ridge amplitude peak at t={times[pk_i]:.2f}s, {pk_f:.2f} Hz (+{prom_db:.1f} dB)."
                    ),
                )
            )
        crossings_b.sort(key=lambda c: c.prominence_db, reverse=True)

    return CampbellResult(
        mode="TACHOMETER_LESS_RIDGE_ESTIMATE",
        order_tracking_method="RIDGE_TRACKING_ESTIMATE",
        mode_disclosure=(
            "Tachometer-less ridge tracking estimate (RIDGE_TRACKING_ESTIMATE / TACHOMETER_LESS_RIDGE_ESTIMATE); "
            "instantaneous dominant frequencies do NOT guarantee absolute shaft RPM."
        ),
        times_s=times.tolist(),
        freqs_hz=freqs.tolist(),
        rpms_at_times=None,
        ridge_freqs_hz=r_freqs.tolist(),
        ridge_amplitudes=r_amps.tolist(),
        structural_ridge_freqs_hz=structural_ridges,
        order_curves=[],
        candidate_crossings=crossings_b,
    )


def _effective_stft_segments(k_slices: int, nperseg: int, overlap_frac: float) -> float:
    """Estimate Welch Hann-overlap effective independent spectral averages across k_slices frames."""
    if k_slices <= 1:
        return float(k_slices)
    step = max(1, int(round((1.0 - float(overlap_frac)) * max(4, int(nperseg)))))
    win = signal.windows.hann(max(4, int(nperseg)), sym=False)
    denom = float(np.sum(win * win))
    if denom <= 1e-12:
        return float(k_slices)
    corr_sum = 0.0
    for lag in range(1, k_slices):
        shift = lag * step
        if shift >= len(win):
            break
        rho = float(np.sum(win[:-shift] * win[shift:])) / denom
        corr_sum += (1.0 - float(lag) / float(k_slices)) * (rho * rho)
    return max(1.0, float(k_slices) / (1.0 + 2.0 * corr_sum))


def extract_transient_ods_at_time(
    stft: MultipointStftResult,
    time_s: float,
    freq_hz: float,
    validity: MeasurementValidity | None = None,
    *,
    neighbor_time_bins: int = 4,
    reference_sensor_id: str | None = None,
    min_coherence: float = 0.65,
    order_multiple: float | None = None,
) -> OdsResult:
    """Extract localized complex ODS phasors across >= 4 STFT slices around (time_s, freq_hz)."""
    req_t = float(time_s)
    req_f = float(freq_hz)
    if not (math.isfinite(req_t) and math.isfinite(req_f) and req_f > 0.0):
        raise ValueError(f"time_s and positive freq_hz must be finite, got ({time_s}, {freq_hz})")

    times = np.asarray(stft.times_s, dtype=np.float64)
    freqs = np.asarray(stft.freqs_hz, dtype=np.float64)
    if len(times) == 0 or len(freqs) < 2:
        raise ValueError("STFT result contains insufficient bins for ODS slice extraction")

    pos_idx = np.flatnonzero(freqs > 0.0)
    if pos_idx.size == 0:
        raise ValueError("No positive frequency bins available in STFT")

    t_idx = int(np.argmin(np.abs(times - req_t)))
    f_idx = int(pos_idx[np.argmin(np.abs(freqs[pos_idx] - req_f))])
    bin_freq_hz = float(freqs[f_idx])

    # Average a statistically valid multi-frame STFT window (never 1-frame where gamma^2 == 1.0 identically)
    n_t = len(times)
    target_win = min(n_t, max(9, 2 * max(0, int(neighbor_time_bins)) + 1))
    half_l = target_win // 2
    t_lo = max(0, min(n_t - target_win, t_idx - half_l))
    t_hi = min(n_t, t_lo + target_win)
    k_slices = max(1, t_hi - t_lo)
    k_eff = _effective_stft_segments(k_slices, int(stft.nperseg), float(stft.overlap_frac))
    enough_slices = k_slices >= 4 and k_eff >= 2.2

    # Localized short-time complex STFT vectors Z(m, f_idx, tau) across window tau in [t_lo, t_hi)
    z_slice = stft.stft_complex[:, f_idx, t_lo:t_hi]  # (M, K_w)
    local_rms_amps = np.sqrt(np.mean(np.abs(z_slice) ** 2, axis=1))

    if reference_sensor_id is not None:
        if reference_sensor_id not in stft.sensor_ids:
            raise ValueError(
                f"reference_sensor_id '{reference_sensor_id}' not found in stft.sensor_ids"
            )
        ref_idx = stft.sensor_ids.index(reference_sensor_id)
    else:
        valid_candidates = [m for m, ok in enumerate(stft.channel_valid) if ok]
        ref_idx = (
            max(valid_candidates, key=lambda m: float(local_rms_amps[m]))
            if valid_candidates
            else 0
        )
        reference_sensor_id = stft.sensor_ids[ref_idx]

    phase_blocked = False
    if validity is not None:
        phase_max = validity.frequency_envelope.phase_f_max_hz
        if CROSS_PHASE not in validity.permitted_analyses:
            phase_blocked = True
        elif phase_max is None or req_f > float(phase_max) or bin_freq_hz > float(phase_max):
            phase_blocked = True

    ref_active = bool(stft.channel_valid[ref_idx] and local_rms_amps[ref_idx] > 1e-12)
    z_ref = z_slice[ref_idx]
    pow_ref = float(np.mean(np.abs(z_ref) ** 2))

    amplitudes: list[float] = []
    phases_deg: list[float] = []
    phase_unc_deg: list[float | None] = []
    coherences: list[float] = []
    valid_mask: list[bool] = []

    for i in range(len(stft.sensor_ids)):
        ch_active = bool(stft.channel_valid[i] and local_rms_amps[i] > 1e-12)
        amp_i = float(local_rms_amps[i]) if ch_active else 0.0
        amplitudes.append(amp_i)

        if i == ref_idx:
            ref_ok = bool(ref_active and enough_slices)
            coherences.append(1.0 if ref_active else 0.0)
            phases_deg.append(0.0)
            phase_unc_deg.append(0.0 if ref_ok else None)
            valid_mask.append(ref_ok)
            continue

        if not (ch_active and ref_active) or not enough_slices:
            coherences.append(0.0)
            phases_deg.append(0.0)
            phase_unc_deg.append(None)
            valid_mask.append(False)
            continue

        pow_i = float(np.mean(np.abs(z_slice[i]) ** 2))
        g_ir = complex(np.mean(z_slice[i] * np.conj(z_ref)))
        denom = pow_i * pow_ref
        coh_i = float(np.clip((abs(g_ir) ** 2) / max(denom, 1e-30), 0.0, 1.0)) if denom > 1e-30 else 0.0
        coherences.append(coh_i)
        raw_phase = float(np.rad2deg(np.angle(g_ir)))

        is_ok = bool(
            not phase_blocked
            and coh_i >= float(min_coherence)
            and math.isfinite(raw_phase)
        )
        if is_ok:
            phases_deg.append(raw_phase)
            if k_eff > 1.2 and coh_i > 0.0:
                sigma_rad = math.sqrt(max(1.0 - coh_i, 0.0)) / (
                    math.sqrt(max(coh_i, 1e-9)) * math.sqrt(2.0 * float(k_eff))
                )
                phase_unc_deg.append(float(np.rad2deg(sigma_rad)))
            else:
                phase_unc_deg.append(None)
            valid_mask.append(True)
        else:
            phases_deg.append(0.0)
            phase_unc_deg.append(None)
            valid_mask.append(False)

    return OdsResult(
        frequency_hz=bin_freq_hz,
        order_multiple=order_multiple,
        reference_sensor_id=reference_sensor_id,
        sensor_ids=list(stft.sensor_ids),
        amplitudes=amplitudes,
        phases_deg=phases_deg,
        phase_unc_deg=phase_unc_deg,
        coherences=coherences,
        valid_mask=valid_mask,
    )


def project_target_displacements(
    sensors_meta: Sequence[Mapping[str, Any]],
    target_sensor_ids: Sequence[str],
    disp_2d: np.ndarray,
    valid_mask_all: np.ndarray,
    all_sensor_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]], int]:
    """Project (M_t, T, 2) target displacements onto consistent scalar axes and extract centers."""
    disp = np.asarray(disp_2d, dtype=np.float64)
    n_targets, n_frames, _ = disp.shape

    x_pow = 0.0
    y_pow = 0.0
    for ti in range(n_targets):
        fin = np.all(np.isfinite(disp[ti]), axis=1)
        if np.any(fin):
            cx = disp[ti, fin, 0] - np.mean(disp[ti, fin, 0])
            cy = disp[ti, fin, 1] - np.mean(disp[ti, fin, 1])
            x_pow += float(np.mean(cx * cx))
            y_pow += float(np.mean(cy * cy))
    axis_col = 1 if y_pow > x_pow else 0

    spec_by_id: dict[str, Mapping[str, Any]] = {}
    default_order_ids: list[str] = []
    for entry in sensors_meta:
        spec = entry.get("spec", entry)
        sid = str(spec["sensor_id"])
        spec_by_id[sid] = spec
        default_order_ids.append(sid)

    mask_order = list(all_sensor_ids) if all_sensor_ids is not None else default_order_ids
    mask_idx_by_id = {sid: idx for idx, sid in enumerate(mask_order)}
    vm_arr = np.asarray(valid_mask_all, dtype=bool)

    sig_mat = np.full((n_targets, n_frames), np.nan, dtype=np.float64)
    mask_mat = np.zeros((n_targets, n_frames), dtype=bool)
    pos_map: dict[str, tuple[float, float]] = {}

    for ti, sid in enumerate(target_sensor_ids):
        spec = spec_by_id.get(sid, {})
        center = spec.get("ref_center_px")
        if center is not None:
            pos_map[sid] = (float(center[0]), float(center[1]))
        trace = disp[ti]
        m_idx = mask_idx_by_id.get(sid, ti)
        raw_ok = vm_arr[m_idx] if m_idx < vm_arr.shape[0] else np.ones(n_frames, dtype=bool)

        if spec.get("dof_mode") == "REJECTED":
            continue
        if spec.get("dof_mode") == "1D_DIRECTIONAL" and spec.get("valid_axis_unit") is not None:
            ux, uy = float(spec["valid_axis_unit"][0]), float(spec["valid_axis_unit"][1])
            norm = math.hypot(ux, uy)
            if norm > 1e-9:
                ux, uy = ux / norm, uy / norm
            else:
                ux, uy = (0.0, 1.0) if axis_col == 1 else (1.0, 0.0)
            # Align sign ambiguity along primary vibration direction
            if (axis_col == 1 and uy < 0.0) or (axis_col == 0 and ux < 0.0):
                ux, uy = -ux, -uy
            proj = trace[:, 0] * ux + trace[:, 1] * uy
        else:
            proj = trace[:, axis_col]

        sig_mat[ti] = proj
        mask_mat[ti] = raw_ok & np.isfinite(proj)

    return sig_mat, mask_mat, pos_map, axis_col
