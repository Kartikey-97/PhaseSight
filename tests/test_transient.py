"""Tests and negative controls for transient STFT, Campbell methods, and windowed coherence."""

from __future__ import annotations

import math

import numpy as np

from phasesight.metrology.validity import (
    CROSS_PHASE,
    PIXEL_SPECTRUM,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    FrequencyEnvelope,
    MeasurementValidity,
)
from phasesight.modal.transient import (
    build_campbell_analysis,
    compute_multipoint_stft,
    extract_transient_ods_at_time,
)


def _synthetic_sweep_signals(
    fs_hz: float = 250.0,
    duration_s: float = 8.0,
    f_start_hz: float = 6.0,
    f_end_hz: float = 40.0,
    f_res_hz: float = 22.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-sensor chirp amplified by a single-DOF structural resonance at f_res_hz."""
    n = int(fs_hz * duration_s)
    t = np.arange(n, dtype=np.float64) / fs_hz
    sweep_rate = (f_end_hz - f_start_hz) / duration_s
    inst_freq = f_start_hz + sweep_rate * t
    phase = 2.0 * math.pi * (f_start_hz * t + 0.5 * sweep_rate * t * t)

    zeta = 0.045
    r = inst_freq / f_res_hz
    gain = 1.0 / np.sqrt((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)

    mode = np.array([1.0, 0.75, -0.5, 0.3], dtype=np.float64)
    base_wave = 0.15 * gain * np.sin(phase)
    signals = mode[:, None] * base_wave[None, :]
    rpm_trace = inst_freq * 60.0
    return signals, t, rpm_trace


def test_multipoint_stft_and_campbell_modes_detect_resonance_crossing() -> None:
    fs_hz = 250.0
    signals, t, rpm_trace = _synthetic_sweep_signals(fs_hz=fs_hz, f_res_hz=22.0)
    sensor_ids = ["S1", "S2", "S3", "S4"]

    stft = compute_multipoint_stft(
        signals,
        fs_hz=fs_hz,
        sensor_ids=sensor_ids,
        nperseg=128,
        overlap_frac=0.75,
        f_max_hz=60.0,
    )
    assert stft.stft_complex.shape[0] == 4
    assert all(stft.channel_valid)
    assert stft.magnitude_spectrogram.shape == (len(stft.freqs_hz), len(stft.times_s))

    # Mode A: Explicitly disclosed as STFT_RPM_SLICED_ORDER_TRACKING (not computed angle resampling)
    campbell_a = build_campbell_analysis(stft, rpm_trace_t_s=t, rpm_trace_rpm=rpm_trace, orders=(1.0, 2.0))
    assert campbell_a.mode == "TACHOMETER_ASSISTED"
    assert campbell_a.order_tracking_method == "STFT_RPM_SLICED_ORDER_TRACKING"
    assert "stft_rpm_sliced_order_tracking" in campbell_a.mode_disclosure.lower()
    assert campbell_a.rpms_at_times is not None
    cross_1x = [c for c in campbell_a.candidate_crossings if c.order_multiple == 1.0]
    assert cross_1x
    best_a = max(cross_1x, key=lambda c: c.prominence_db)
    assert abs(best_a.frequency_hz - 22.0) <= stft.df_hz * 1.1

    # Mode B: Tachometer-less ridge estimate
    campbell_b = build_campbell_analysis(stft)
    assert campbell_b.mode == "TACHOMETER_LESS_RIDGE_ESTIMATE"
    assert campbell_b.order_tracking_method == "RIDGE_TRACKING_ESTIMATE"
    assert campbell_b.rpms_at_times is None
    assert "tachometer-less" in campbell_b.mode_disclosure.lower()
    assert campbell_b.candidate_crossings
    best_b = max(campbell_b.candidate_crossings, key=lambda c: c.prominence_db)
    assert abs(best_b.frequency_hz - 22.0) <= stft.df_hz * 1.1


def test_transient_ods_slice_preserves_phase_sign_and_respects_rolling_shutter_gate() -> None:
    fs_hz = 250.0
    signals, t, rpm_trace = _synthetic_sweep_signals(fs_hz=fs_hz, f_res_hz=22.0)
    sensor_ids = ["S1", "S2", "S3", "S4"]
    stft = compute_multipoint_stft(signals, fs_hz=fs_hz, sensor_ids=sensor_ids, nperseg=128, f_max_hz=60.0)
    campbell = build_campbell_analysis(stft, rpm_trace_t_s=t, rpm_trace_rpm=rpm_trace)
    best_c = max(campbell.candidate_crossings, key=lambda c: c.prominence_db)

    env_ok = FrequencyEnvelope(
        f_min_hz=1.0,
        f_max_hz=120.0,
        nyquist_hz=125.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=100.0,
    )
    val_ok = MeasurementValidity(
        calibration_state="PIXEL_ONLY",
        validity_state="VALID",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_ok,
        permitted_analyses=[PIXEL_SPECTRUM, CROSS_PHASE],
        reasons=[],
    )
    ods = extract_transient_ods_at_time(
        stft,
        time_s=best_c.time_s,
        freq_hz=best_c.frequency_hz,
        validity=val_ok,
        reference_sensor_id="S1",
        min_coherence=0.80,
    )
    assert all(ods.valid_mask)
    assert abs(ods.phases_deg[1]) < 12.0  # S2 in phase with S1
    assert abs(abs(ods.phases_deg[2]) - 180.0) < 12.0  # S3 inverted 180 deg

    # Rolling shutter blocking cross-phase above 10 Hz
    env_rs = FrequencyEnvelope(
        f_min_hz=1.0,
        f_max_hz=120.0,
        nyquist_hz=125.0,
        limiting_factor="ROLLING_SHUTTER_PHASE",
        phase_f_max_hz=10.0,
    )
    val_rs = MeasurementValidity(
        calibration_state="PIXEL_ONLY",
        validity_state="DEGRADED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_rs,
        permitted_analyses=[PIXEL_SPECTRUM],
        reasons=[REASON_ROLLING_SHUTTER_PHASE_GATED],
    )
    ods_rs = extract_transient_ods_at_time(
        stft,
        time_s=best_c.time_s,
        freq_hz=best_c.frequency_hz,
        validity=val_rs,
        reference_sensor_id="S1",
    )
    assert ods_rs.valid_mask[0] is True
    assert all(m is False for m in ods_rs.valid_mask[1:])
    assert all(u is None for u in ods_rs.phase_unc_deg[1:])


def test_transient_ods_rejects_uncorrelated_white_noise_and_short_stft_slices() -> None:
    """Negative control: multi-frame windowing rejects uncorrelated white noise even if neighbor_time_bins=0."""
    rng = np.random.default_rng(707)
    noise = rng.normal(0.0, 1.0, (4, 1024))
    stft = compute_multipoint_stft(
        noise,
        fs_hz=200.0,
        sensor_ids=["N0", "N1", "N2", "N3"],
        nperseg=128,
        overlap_frac=0.75,
    )
    t_mid = float(stft.times_s[len(stft.times_s) // 2])
    rejected_nonref = 0
    total_nonref = 0
    for f in stft.freqs_hz[2:-2]:
        # Even passing neighbor_time_bins=0 must still average >= 5 STFT frames (never 1-frame gamma^2 == 1.0)
        ods = extract_transient_ods_at_time(
            stft,
            time_s=t_mid,
            freq_hz=float(f),
            neighbor_time_bins=0,
            reference_sensor_id="N0",
        )
        for is_ok in ods.valid_mask[1:]:
            total_nonref += 1
            if not is_ok:
                rejected_nonref += 1
    assert total_nonref > 0
    # Strictly >= 95% of uncorrelated white-noise frequency/channel checks must be rejected
    assert (rejected_nonref / total_nonref) >= 0.95

    # If the entire STFT has < 4 time slices, statistical coherence is undefined -> reject every channel
    tiny_stft = compute_multipoint_stft(
        noise[:2, :160],
        fs_hz=200.0,
        sensor_ids=["N0", "N1"],
        nperseg=128,
        overlap_frac=0.5,
    )
    assert len(tiny_stft.times_s) < 4
    ods_tiny = extract_transient_ods_at_time(
        tiny_stft,
        time_s=float(tiny_stft.times_s[0]),
        freq_hz=20.0,
        reference_sensor_id="N0",
    )
    assert all(m is False for m in ods_tiny.valid_mask)
    assert all(u is None for u in ods_tiny.phase_unc_deg)


def test_sliding_window_live_fft_tracks_upward_frequency_shift_on_sweep() -> None:
    """Confirm sliding-window live FFT peak shifts upward cleanly on speed-ramp signals (t=0.25s -> t=0.80s)."""
    fs_hz = 250.0
    signals, t, _ = _synthetic_sweep_signals(
        fs_hz=fs_hz,
        duration_s=1.5,
        f_start_hz=12.0,
        f_end_hz=48.0,
        f_res_hz=60.0,
    )
    sig = signals[0]

    def _window_peak_hz(target_t_s: float, win_len: int = 64) -> float:
        center = int(np.argmin(np.abs(t - target_t_s)))
        lo = max(0, center - win_len // 2)
        hi = min(len(sig), lo + win_len)
        seg = sig[lo:hi] - np.mean(sig[lo:hi])
        win = np.hanning(len(seg))
        fft_mag = np.abs(np.fft.rfft(seg * win)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / fs_hz)
        mask = freqs >= 6.0
        return float(freqs[mask][int(np.argmax(fft_mag[mask]))])

    pk_early = _window_peak_hz(0.25)
    pk_late = _window_peak_hz(0.80)
    assert pk_late > pk_early + 8.0, f"Expected live FFT shift t=0.25s ({pk_early}) -> t=0.80s ({pk_late})"


def test_viterbi_ridge_avoids_distant_harmonic_teleport() -> None:
    """Continuous Viterbi ridge tracking follows the smooth 1X sweep without jumping to a brief distant 3X burst."""
    fs_hz = 250.0
    signals, _, _ = _synthetic_sweep_signals(fs_hz=fs_hz, duration_s=8.0, f_start_hz=8.0, f_end_hz=30.0, f_res_hz=20.0)
    n = signals.shape[1]
    t = np.arange(n, dtype=np.float64) / fs_hz
    # Inject a brief localized high-frequency 95 Hz spike near t=6.0s that would fool naive column argmax
    burst_env = np.exp(-0.5 * ((t - 6.0) / 0.25) ** 2)
    signals = signals + 1.4 * burst_env[None, :] * np.sin(2.0 * math.pi * 95.0 * t)[None, :]

    stft = compute_multipoint_stft(
        signals,
        fs_hz=fs_hz,
        sensor_ids=["S1", "S2", "S3", "S4"],
        nperseg=128,
        overlap_frac=0.75,
        f_max_hz=110.0,
    )
    max_step_hz = float(np.max(np.abs(np.diff(stft.ridge_freqs_hz))))
    assert max_step_hz < 15.0, f"Viterbi ridge teleported unexpectedly: max step {max_step_hz:.2f} Hz"
    assert float(np.max(stft.ridge_freqs_hz)) < 45.0, "Ridge jumped to the distant 95 Hz burst"
