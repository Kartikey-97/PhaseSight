from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class SpectrumResult:
    frequencies_hz: np.ndarray
    psd_px2_per_hz: np.ndarray
    dominant_frequency_hz: float
    peak_power: float
    peak_to_median_db: float
    second_harmonic_ratio: float | None
    rms_px: float
    sampling_rate_hz: float
    frequency_resolution_hz: float
    sample_count: int


def compute_window_enbw_hz(fs_hz: float, window_vals: np.ndarray) -> float:
    """Compute Equivalent Noise Bandwidth (Hz) for a window vector at sampling rate fs_hz."""
    w = np.asarray(window_vals, dtype=np.float64)
    if fs_hz <= 0.0 or not math.isfinite(fs_hz):
        raise ValueError(f"fs_hz must be finite and > 0, got {fs_hz}")
    if w.ndim != 1 or w.size == 0:
        raise ValueError("window_vals must be a non-empty 1D array")
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    if abs(sum_w) <= 1e-18 or sum_w2 <= 0.0:
        raise ValueError("window_vals has zero sum or zero energy")
    return float(fs_hz * sum_w2 / (sum_w * sum_w))


def compute_welch_effective_segments(
    n_samples: int,
    nperseg: int,
    noverlap: int,
    window_vals: np.ndarray,
) -> tuple[int, float]:
    """Return (n_segments, effective_independent_segments) for mean-averaged overlapped Welch."""
    if nperseg <= 0 or n_samples < nperseg:
        raise ValueError(f"Require n_samples ({n_samples}) >= nperseg ({nperseg}) > 0")
    step = nperseg - noverlap
    if step <= 0:
        raise ValueError(f"noverlap ({noverlap}) must be strictly less than nperseg ({nperseg})")

    k_seg = 1 + (n_samples - nperseg) // step
    w = np.asarray(window_vals, dtype=np.float64)
    w_energy = float(np.sum(w * w))
    if w_energy <= 0.0:
        raise ValueError("window_vals must have positive energy")

    if k_seg <= 1:
        return k_seg, float(k_seg)

    corr_sum = 0.0
    max_lag = min(k_seg - 1, (nperseg - 1) // step)
    for lag in range(1, max_lag + 1):
        shift = lag * step
        rho = float(np.sum(w[:-shift] * w[shift:]) / w_energy)
        corr_sum += ((k_seg - lag) / float(k_seg)) * (rho * rho)

    n_eff = float(k_seg) / (1.0 + 2.0 * corr_sum)
    return k_seg, n_eff


def resolve_mm_per_px(scale_calibration: dict[str, Any] | None) -> float | None:
    """Extract a validated positive mm_per_px scale factor from a calibration payload."""
    if not isinstance(scale_calibration, dict):
        return None
    raw_mm_per_px = scale_calibration.get("mm_per_px")
    if raw_mm_per_px is None:
        pix = scale_calibration.get("pixel_distance")
        phys = scale_calibration.get("physical_mm")
        if pix is not None and phys is not None and float(pix) > 0 and float(phys) > 0:
            raw_mm_per_px = float(phys) / float(pix)
    if raw_mm_per_px is None:
        return None
    val = float(raw_mm_per_px)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def compute_calibrated_axis_metrics(
    rms_displacement_px: float | None,
    dominant_frequency_hz: float | None,
    signal_quality: str | None,
    scale_calibration: dict[str, Any] | None,
) -> dict[str, float | None]:
    """Convert pixel RMS to physical mm/um and estimate narrowband peak velocity (mm/s) when VALID."""
    mm_per_px = resolve_mm_per_px(scale_calibration)
    if mm_per_px is None or rms_displacement_px is None or not math.isfinite(float(rms_displacement_px)):
        return {
            "rms_displacement_mm": None,
            "rms_displacement_um": None,
            "estimated_velocity_mm_s": None,
        }

    rms_mm = float(rms_displacement_px) * mm_per_px
    rms_um = rms_mm * 1000.0
    est_vel_mm_s: float | None = None
    if (
        signal_quality == "VALID"
        and dominant_frequency_hz is not None
        and math.isfinite(float(dominant_frequency_hz))
        and float(dominant_frequency_hz) > 0.0
    ):
        est_vel_mm_s = float(
            2.0 * math.pi * float(dominant_frequency_hz) * (math.sqrt(2.0) * rms_mm)
        )

    return {
        "rms_displacement_mm": rms_mm,
        "rms_displacement_um": rms_um,
        "estimated_velocity_mm_s": est_vel_mm_s,
    }


def classify_signal_quality(
    result: SpectrumResult,
    *,
    min_peak_to_median_db: float = 10.0,
    mean_phase_response: float | None = None,
    min_phase_response: float = 0.15,
    min_rms_px: float = 0.015,
    anchor_result: SpectrumResult | None = None,
    min_anchor_peak_to_median_db: float = 10.0,
) -> str:
    """Return VALID, LOW_SIGNAL, or CONTAMINATED using prominence, ZNCC, RMS, and anchor gates.

    The 10 dB spectral prominence gate is paired with a sub-pixel RMS floor
    (0.015 px, ~0.021 px peak sine) so that sub-hundredth-pixel H.264/mp4v
    quantization and aliased lighting-flicker residuals (~0.007-0.009 px RMS)
    are not promoted to VALID when broadband tracker noise drops below ~0.01 px.
    When an active ``anchor_result`` PSD is provided, shared spectral tones
    exceeding ``min_anchor_peak_to_median_db`` (with non-trivial anchor motion
    ``>= min_rms_px``) classify the residual peak as ``CONTAMINATED``.
    """
    if result.peak_to_median_db < min_peak_to_median_db:
        return "LOW_SIGNAL"
    if result.rms_px < min_rms_px:
        return "LOW_SIGNAL"
    if mean_phase_response is not None and mean_phase_response < min_phase_response:
        return "LOW_SIGNAL"
    if (
        anchor_result is not None
        and anchor_result.rms_px >= min_rms_px
        and is_anchor_contaminated(
            result,
            anchor_result,
            min_anchor_peak_to_median_db=min_anchor_peak_to_median_db,
        )
    ):
        return "CONTAMINATED"
    return "VALID"


def is_anchor_contaminated(
    relative_result: SpectrumResult,
    anchor_result: SpectrumResult,
    *,
    frequency_tolerance_hz: float | None = None,
    min_anchor_peak_to_median_db: float = 10.0,
) -> bool:
    """Flag a relative peak also strongly present in the static anchor ROI.

    This is a conservative environmental/shared-motion check. It does not
    prove the cause; the operator should inspect the anchor ROI and recording.
    """
    # Require physically significant anchor motion (>= 0.025 px RMS and >= 20% of target RMS)
    # so microscopic H.264/bench floor noise (e.g. 0.015 px on a 0.11 px shaft) never flags CONTAMINATED_ANCHOR.
    if float(anchor_result.rms_px) < 0.025:
        return False
    if float(relative_result.rms_px) > 0.0 and (
        float(anchor_result.rms_px) / max(float(relative_result.rms_px), 1e-6)
    ) < 0.20:
        return False

    tolerance = (
        float(frequency_tolerance_hz)
        if frequency_tolerance_hz is not None
        else max(
            relative_result.frequency_resolution_hz,
            anchor_result.frequency_resolution_hz,
        )
    )

    # Condition A: existing global peak check
    same_peak = (
        abs(relative_result.dominant_frequency_hz - anchor_result.dominant_frequency_hz)
        <= tolerance
    )
    if same_peak and anchor_result.peak_to_median_db >= min_anchor_peak_to_median_db:
        return True

    # Condition B: DEF-01 secondary anchor peak check
    freqs = anchor_result.frequencies_hz
    psd = anchor_result.psd_px2_per_hz
    if (
        freqs is not None
        and psd is not None
        and len(freqs) >= 5
        and len(freqs) == len(psd)
    ):
        window_indices = np.flatnonzero(
            np.abs(freqs - relative_result.dominant_frequency_hz) <= tolerance
        )
        if len(window_indices) > 0:
            cand_idx = int(window_indices[np.argmax(psd[window_indices])])
            is_interior = 0 < cand_idx < len(psd) - 1
            if is_interior:
                is_local_peak = (
                    psd[cand_idx] >= psd[cand_idx - 1]
                    and psd[cand_idx] >= psd[cand_idx + 1]
                    and (
                        psd[cand_idx] > psd[cand_idx - 1]
                        or psd[cand_idx] > psd[cand_idx + 1]
                    )
                )
                if is_local_peak:
                    nyquist = (
                        (anchor_result.sampling_rate_hz / 2.0)
                        if anchor_result.sampling_rate_hz > 0
                        else float(freqs[-1])
                    )
                    in_band_mask = (freqs >= 0.5) & (freqs <= 0.95 * nyquist)
                    in_band_indices = np.flatnonzero(in_band_mask)

                    anchor_dom_idx = int(
                        np.argmin(np.abs(freqs - anchor_result.dominant_frequency_hz))
                    )

                    bg_indices = [
                        i
                        for i in in_band_indices
                        if abs(i - cand_idx) > 2 and abs(i - anchor_dom_idx) > 2
                    ]
                    if len(bg_indices) < 3:
                        bg_indices = [
                            i for i in in_band_indices if abs(i - cand_idx) > 2
                        ]

                    bg_median = (
                        float(np.median(psd[bg_indices]))
                        if len(bg_indices) > 0
                        else 0.0
                    )
                    cand_prominence_db = float(
                        10.0
                        * np.log10(
                            max(float(psd[cand_idx]), 1e-30) / max(bg_median, 1e-30)
                        )
                    )
                    if cand_prominence_db >= min_anchor_peak_to_median_db:
                        return True

    return False


def analyse_displacement(
    timestamps_s: np.ndarray,
    displacement_px: np.ndarray,
    *,
    min_frequency_hz: float = 0.5,
    max_frequency_hz: float | None = None,
    nperseg: int = 256,
    min_harmonic_prominence_db: float = 10.0,
    max_tolerated_gap_ratio: float = 1.5,
    max_tolerated_jitter: float = 0.15,
) -> SpectrumResult:
    """Estimate dominant frequency and displacement RMS from a video trace.

    The function accepts timestamped data, checks sample timing, and resamples
    small timestamp irregularities onto a uniform grid before Welch analysis.
    It rejects severe timing jitter or large missing intervals (>1.5x median dt)
    to prevent unvalidated interpolation from creating false vibration peaks.
    It never reports mm/s: the output remains in image pixels.
    """
    t = np.asarray(timestamps_s, dtype=np.float64)
    x = np.asarray(displacement_px, dtype=np.float64)
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x):
        raise ValueError("timestamps_s and displacement_px must be 1D arrays of equal length")
    if len(t) < 32:
        raise ValueError("At least 32 samples are required for spectral analysis")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        raise ValueError("Input arrays contain NaN or infinite values")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("timestamps_s must be strictly increasing")

    median_dt = float(np.median(dt))
    fs = 1.0 / median_dt
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Could not estimate a valid sampling rate")

    max_gap_ratio = float(np.max(dt) / median_dt) if median_dt > 0 else 0.0
    jitter_fraction = float(np.std(dt) / median_dt) if median_dt > 0 else 0.0

    if max_gap_ratio > max_tolerated_gap_ratio:
        raise ValueError(
            f"Severe timestamp gap detected: max frame interval {float(np.max(dt)):.4f}s is {max_gap_ratio:.1f}x "
            f"the median interval {median_dt:.4f}s (> {max_tolerated_gap_ratio:.1f}x threshold). "
            "Cannot interpolate unvalidated missing intervals for vibration analysis."
        )
    if jitter_fraction > max_tolerated_jitter:
        raise ValueError(
            f"Severe timestamp jitter detected: jitter ratio {jitter_fraction:.2%} exceeds "
            f"stability threshold {max_tolerated_jitter:.2%}. Resampling would distort spectral estimation."
        )

    # Welch assumes uniformly sampled data. Resample only when minor timestamp
    # jitter is present; the report exposes the inferred sampling rate.
    uniform_t = np.linspace(t[0], t[-1], len(t), dtype=np.float64)
    if jitter_fraction > 0.002 or not np.allclose(dt, median_dt, rtol=2e-3, atol=1e-9):
        x = np.interp(uniform_t, t, x)
        t = uniform_t
        fs = (len(t) - 1) / (t[-1] - t[0])

    x = signal.detrend(x, type="linear")
    rms = float(np.sqrt(np.mean(np.square(x))))
    segment_length = int(min(max(32, nperseg), len(x)))
    if segment_length < 32:
        raise ValueError("Not enough samples for Welch analysis")
    frequencies, psd = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=segment_length,
        noverlap=segment_length // 2,
        detrend="constant",
        scaling="density",
        average="median",
    )

    nyquist = fs / 2.0
    upper = min(max_frequency_hz if max_frequency_hz is not None else nyquist * 0.9, nyquist * 0.95)
    if min_frequency_hz < 0 or upper <= min_frequency_hz:
        raise ValueError("Frequency band must satisfy 0 <= min_frequency_hz < max_frequency_hz < Nyquist")
    band = (frequencies >= min_frequency_hz) & (frequencies <= upper)
    if not np.any(band):
        raise ValueError("No Welch frequency bins fall inside the requested analysis band")
    band_indices = np.flatnonzero(band)
    peak_index = int(band_indices[np.argmax(psd[band])])
    peak_frequency = float(frequencies[peak_index])
    background_bins = band_indices[np.abs(band_indices - peak_index) > 2]
    background_median = float(np.median(psd[background_bins])) if len(background_bins) else 0.0
    peak_to_median_db = float(10.0 * np.log10(max(float(psd[peak_index]), 1e-30) / max(background_median, 1e-30)))

    # Three-bin parabolic interpolation improves peak localization but does
    # not create additional physical frequency resolution.
    if 0 < peak_index < len(psd) - 1:
        y0, y1, y2 = np.log(np.maximum(psd[peak_index - 1 : peak_index + 2], np.finfo(float).tiny))
        denominator = y0 - 2.0 * y1 + y2
        if abs(denominator) > 1e-12:
            offset = float(np.clip(0.5 * (y0 - y2) / denominator, -1.0, 1.0))
            peak_frequency += offset * (frequencies[1] - frequencies[0])

    second_harmonic_ratio = None
    second_harmonic_hz = 2.0 * peak_frequency
    if second_harmonic_hz < upper:
        half_width = max(1.5 * (frequencies[1] - frequencies[0]), 0.15)
        fundamental_band = np.abs(frequencies - peak_frequency) <= half_width
        harmonic_band = np.abs(frequencies - second_harmonic_hz) <= half_width
        harmonic_indices = np.flatnonzero(harmonic_band)

        if len(harmonic_indices) > 0:
            cand_idx = int(harmonic_indices[np.argmax(psd[harmonic_indices])])
            cand_power = float(psd[cand_idx])

            # Require strict local maximum within spectrum to reject monotonic sidelobes
            is_local_max = bool(
                0 < cand_idx < len(psd) - 1
                and psd[cand_idx] > psd[cand_idx - 1]
                and psd[cand_idx] > psd[cand_idx + 1]
            )

            # Measure local background around 2x harmonic (+- 3.0 Hz excluding cand peak & fundamental)
            local_mask = (frequencies >= max(min_frequency_hz, second_harmonic_hz - 3.0)) & (
                frequencies <= min(upper, second_harmonic_hz + 3.0)
            )
            local_indices = np.flatnonzero(local_mask)
            local_bg_indices = [
                i for i in local_indices
                if abs(i - cand_idx) > 2 and abs(i - peak_index) > 3
            ]
            if len(local_bg_indices) >= 3:
                local_bg = float(np.median(psd[local_bg_indices]))
            else:
                bg_indices = band_indices[np.abs(band_indices - peak_index) > 2]
                local_bg = float(np.median(psd[bg_indices])) if len(bg_indices) else 1e-30

            harmonic_prominence_db = float(
                10.0 * np.log10(max(cand_power, 1e-30) / max(local_bg, 1e-30))
            )

            if is_local_max and harmonic_prominence_db >= min_harmonic_prominence_db:
                fundamental_power = float(np.sum(psd[fundamental_band]))
                harmonic_power = float(np.sum(psd[harmonic_band]))
                if fundamental_power > 1e-20:
                    second_harmonic_ratio = harmonic_power / fundamental_power

    return SpectrumResult(
        frequencies_hz=frequencies,
        psd_px2_per_hz=psd,
        dominant_frequency_hz=peak_frequency,
        peak_power=float(psd[peak_index]),
        peak_to_median_db=peak_to_median_db,
        second_harmonic_ratio=second_harmonic_ratio,
        rms_px=rms,
        sampling_rate_hz=float(fs),
        frequency_resolution_hz=float(fs / segment_length),
        sample_count=len(x),
    )


@dataclass(frozen=True)
class ComparisonResult:
    baseline_rms_px: float
    current_rms_px: float
    rms_change_percent: float
    baseline_frequency_hz: float
    current_frequency_hz: float
    frequency_change_hz: float
    status: str


def compare_to_baseline(
    baseline: SpectrumResult,
    current: SpectrumResult,
    *,
    warning_rms_change_percent: float = 25.0,
    alert_rms_change_percent: float = 50.0,
    frequency_tolerance_hz: float | None = None,
) -> ComparisonResult:
    """Compare two captures. Status means change, not a diagnosed fault."""
    if baseline.sampling_rate_hz <= 0 or current.sampling_rate_hz <= 0:
        raise ValueError("Sampling rates must be positive")
    if baseline.rms_px <= 1e-9:
        raise ValueError("Baseline RMS is too close to zero for a stable percentage comparison")

    change = 100.0 * (current.rms_px - baseline.rms_px) / baseline.rms_px
    abs_change = abs(change)
    tolerance = frequency_tolerance_hz or max(
        baseline.frequency_resolution_hz, current.frequency_resolution_hz
    )
    frequency_delta = abs(current.dominant_frequency_hz - baseline.dominant_frequency_hz)

    if abs_change >= alert_rms_change_percent or frequency_delta > 2.0 * tolerance:
        status = "ALERT_CHANGE"
    elif abs_change >= warning_rms_change_percent or frequency_delta > tolerance:
        status = "WARNING_CHANGE"
    else:
        status = "NO_MAJOR_CHANGE"

    return ComparisonResult(
        baseline_rms_px=baseline.rms_px,
        current_rms_px=current.rms_px,
        rms_change_percent=change,
        baseline_frequency_hz=baseline.dominant_frequency_hz,
        current_frequency_hz=current.dominant_frequency_hz,
        frequency_change_hz=frequency_delta,
        status=status,
    )


def compare_inspection_summaries(
    baseline: dict,
    current: dict,
    *,
    axis: str = "x",
    warning_rms_change_percent: float = 25.0,
    alert_rms_change_percent: float = 50.0,
    noise_floor_summary: dict | None = None,
    noise_floor_multiple: float = 3.0,
    baseline_label: str = "baseline",
    current_label: str = "current",
) -> dict:
    """Compare two video inspection summary dictionaries.

    Returns a report dictionary containing the comparison status and metrics.
    A change flag (WARNING_CHANGE / ALERT_CHANGE) is a screening result indicating
    measured signal change relative to baseline, not a diagnosed mechanical fault.
    """
    axis_key = f"{axis.lower()}_axis"
    if axis_key not in baseline or axis_key not in current:
        raise ValueError(f"Summary dictionaries must contain '{axis_key}'")

    base_axis = baseline[axis_key]
    curr_axis = current[axis_key]

    noise_floor_rms = None
    noise_floor_ok = True
    if noise_floor_summary is not None:
        if axis_key not in noise_floor_summary:
            raise ValueError(f"Noise floor summary must contain '{axis_key}'")
        noise_floor_rms = float(noise_floor_summary[axis_key]["rms_displacement_px"])
        required_rms = noise_floor_multiple * noise_floor_rms
        noise_floor_ok = (
            base_axis["rms_displacement_px"] >= required_rms
            and curr_axis["rms_displacement_px"] >= required_rms
        )

    if (
        base_axis.get("signal_quality") != "VALID"
        or curr_axis.get("signal_quality") != "VALID"
        or not noise_floor_ok
    ):
        status = "INSUFFICIENT_SIGNAL"
        rms_change = None
        frequency_change = None
    elif base_axis["rms_displacement_px"] <= 1e-9:
        status = "INVALID_BASELINE"
        rms_change = None
        frequency_change = None
    else:
        rms_change = 100.0 * (
            curr_axis["rms_displacement_px"] - base_axis["rms_displacement_px"]
        ) / base_axis["rms_displacement_px"]
        frequency_change = abs(
            curr_axis["dominant_frequency_hz"] - base_axis["dominant_frequency_hz"]
        )
        tolerance = max(
            base_axis.get("frequency_resolution_hz", 0.0),
            curr_axis.get("frequency_resolution_hz", 0.0),
        )
        if abs(rms_change) >= alert_rms_change_percent or frequency_change > 2.0 * tolerance:
            status = "ALERT_CHANGE"
        elif abs(rms_change) >= warning_rms_change_percent or frequency_change > tolerance:
            status = "WARNING_CHANGE"
        else:
            status = "NO_MAJOR_CHANGE"

    return {
        "baseline": baseline_label,
        "current": current_label,
        "axis": axis.lower(),
        "baseline_rms_px": float(base_axis["rms_displacement_px"]),
        "current_rms_px": float(curr_axis["rms_displacement_px"]),
        "baseline_frequency_hz": float(base_axis["dominant_frequency_hz"]),
        "current_frequency_hz": float(curr_axis["dominant_frequency_hz"]),
        "rms_change_percent": rms_change,
        "frequency_change_hz": frequency_change,
        "noise_floor_rms_px": noise_floor_rms,
        "noise_floor_multiple": noise_floor_multiple if noise_floor_summary is not None else None,
        "status": status,
        "interpretation": "A change flag is a screening result, not a diagnosis of a specific fault.",
    }


def max_false_run(valid_mask: np.ndarray) -> int:
    """Return length of longest contiguous False run in a 1D boolean mask."""
    max_run = 0
    cur_run = 0
    for flag in valid_mask:
        if not bool(flag):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def interpolate_short_gaps(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate short (<= 3 frame) invalid gaps for spectral evaluation only."""
    arr = np.asarray(values, dtype=np.float64).copy()
    if np.all(valid_mask):
        return arr
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return arr
    all_idx = np.arange(len(arr))
    return np.interp(all_idx, valid_idx, arr[valid_idx])


def compute_synchronous_1x_metrics(
    res_px: SpectrumResult,
    nominal_rpm: float | None,
    *,
    res_mm: SpectrumResult | None = None,
) -> dict[str, Any]:
    """Compute synchronous 1X frequency, narrowband RMS amplitude, and SNR within +/-15% of RPM/60."""
    if nominal_rpm is None or not math.isfinite(float(nominal_rpm)) or float(nominal_rpm) <= 0.0:
        return {}

    f_nom = float(nominal_rpm) / 60.0
    freqs = res_px.frequencies_hz
    psd = np.maximum(res_px.psd_px2_per_hz, 0.0)
    band = (freqs > 0.0) & (freqs >= 0.85 * f_nom) & (freqs <= 1.15 * f_nom)
    if not np.any(band):
        out_empty: dict[str, Any] = {
            "synchronous_1x_frequency_hz": None,
            "synchronous_1x_amplitude": None,
            "synchronous_1x_snr_db": None,
        }
        if res_mm is not None:
            out_empty["synchronous_1x_amplitude_mm"] = None
            out_empty["synchronous_1x_amplitude_um"] = None
        return out_empty

    idx_band = np.flatnonzero(band)
    pk = int(idx_band[np.argmax(psd[idx_band])])
    df = float(freqs[1] - freqs[0]) if len(freqs) >= 2 else float(res_px.frequency_resolution_hz)
    f_1x = float(freqs[pk])
    if 0 < pk < len(psd) - 1 and df > 0.0:
        y0, y1, y2 = np.log(np.maximum(psd[pk - 1 : pk + 2], np.finfo(float).tiny))
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            offset = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
            cand_f = f_1x + offset * df
            f_1x = float(np.clip(cand_f, 0.85 * f_nom, 1.15 * f_nom))

    half_bw = max(1.5 * df, 0.05 * f_1x)
    local_mask = (freqs > 0.0) & (np.abs(freqs - f_1x) <= half_bw)
    amp_1x_px = float(math.sqrt(max(0.0, float(np.sum(psd[local_mask])) * max(df, 0.0))))

    all_pos = np.flatnonzero(freqs > 0.0)
    bg_bins = all_pos[np.abs(all_pos - pk) > 2]
    bg_median = float(np.median(psd[bg_bins])) if len(bg_bins) else 0.0
    snr_1x_db = float(
        10.0 * math.log10(max(float(psd[pk]), 1e-30) / max(bg_median, 1e-30))
    )

    out: dict[str, Any] = {
        "synchronous_1x_frequency_hz": f_1x,
        "synchronous_1x_amplitude": amp_1x_px,
        "synchronous_1x_snr_db": snr_1x_db,
    }
    if res_mm is not None and len(res_mm.psd_px2_per_hz) == len(freqs):
        psd_mm = np.maximum(res_mm.psd_px2_per_hz, 0.0)
        amp_1x_mm = float(math.sqrt(max(0.0, float(np.sum(psd_mm[local_mask])) * max(df, 0.0))))
        out["synchronous_1x_amplitude_mm"] = amp_1x_mm
        out["synchronous_1x_amplitude_um"] = amp_1x_mm * 1000.0
    return out


def summarise_axis_trace(
    timestamps: np.ndarray,
    trace_px: np.ndarray,
    active_mask: np.ndarray,
    mean_zncc: float,
    *,
    min_frequency_hz: float,
    max_frequency_hz: float | None,
    nperseg: int,
    max_tolerated_gap_ratio: float,
    trace_mm: np.ndarray | None = None,
    anchor_trace_px: np.ndarray | None = None,
    nominal_rpm: float | None = None,
) -> dict[str, Any]:
    """Compute pixel (and optional calibrated mm) PSD summary for a single valid axis."""
    series_px = interpolate_short_gaps(trace_px, active_mask)
    res_px = analyse_displacement(
        timestamps,
        series_px,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        nperseg=nperseg,
        max_tolerated_gap_ratio=max_tolerated_gap_ratio,
    )
    anchor_res: SpectrumResult | None = None
    if anchor_trace_px is not None:
        anc_series = interpolate_short_gaps(anchor_trace_px, active_mask)
        if np.all(np.isfinite(anc_series)):
            anchor_res = analyse_displacement(
                timestamps,
                anc_series,
                min_frequency_hz=min_frequency_hz,
                max_frequency_hz=max_frequency_hz,
                nperseg=nperseg,
                max_tolerated_gap_ratio=max_tolerated_gap_ratio,
            )

    summary: dict[str, Any] = {
        "dominant_frequency_hz": res_px.dominant_frequency_hz,
        "rms_displacement_px": res_px.rms_px,
        "peak_to_median_db": res_px.peak_to_median_db,
        "signal_quality": classify_signal_quality(
            res_px,
            mean_phase_response=mean_zncc,
            anchor_result=anchor_res,
        ),
    }
    res_mm: SpectrumResult | None = None
    if trace_mm is not None:
        series_mm = interpolate_short_gaps(trace_mm, active_mask)
        res_mm = analyse_displacement(
            timestamps,
            series_mm,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=max_tolerated_gap_ratio,
        )
        summary["rms_displacement_mm"] = float(res_mm.rms_px)
        summary["rms_displacement_um"] = float(res_mm.rms_px * 1000.0)
    summary.update(compute_synchronous_1x_metrics(res_px, nominal_rpm, res_mm=res_mm))
    return summary
