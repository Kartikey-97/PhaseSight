"""Multichannel mean-averaged Welch Cross-Spectral Density (CSD) and Bendat-Piersol phase uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from phasesight.analysis import compute_welch_effective_segments, compute_window_enbw_hz


def _max_false_run(mask: np.ndarray) -> int:
    max_run = 0
    cur = 0
    for ok in mask:
        if not ok:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return max_run


def _choose_default_nperseg(n_samples: int) -> int:
    if n_samples < 16:
        raise ValueError(f"At least 16 samples are required for CSD estimation, got {n_samples}")
    if n_samples < 32:
        cand = max(8, (n_samples // 2) - ((n_samples // 2) % 2))
        return min(n_samples, cand)
    # Target ~9 overlapped segments (50% overlap -> nperseg ~ 2 * T / 10)
    cand = (2 * n_samples) // 10
    cand -= cand % 2
    return int(max(16, min(256, min(n_samples, cand))))


@dataclass(frozen=True)
class CrossSpectralResult:
    """Mean-averaged one-sided multichannel Welch CSD matrix, coherence, and phase uncertainty."""

    freqs_hz: np.ndarray  # (F,) float64
    sensor_ids: list[str]  # (M,)
    csd_matrix: np.ndarray  # (F, M, M) complex128
    psd_matrix: np.ndarray  # (F, M) float64
    coherence_matrix: np.ndarray  # (F, M, M) float64
    phase_deg_matrix: np.ndarray  # (F, M, M) float64
    phase_unc_deg_matrix: np.ndarray  # (F, M, M) float64
    n_segments_eff: float
    df_hz: float
    enbw_hz: float
    channel_valid: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        m = len(self.sensor_ids)
        if not self.channel_valid:
            object.__setattr__(self, "channel_valid", [True] * m)


def compute_csd_matrix(
    signals: np.ndarray,
    fs_hz: float,
    sensor_ids: Sequence[str],
    nperseg: int | None = None,
    window: str = "hann",
    overlap_frac: float = 0.5,
    axis_valid_mask: np.ndarray | None = None,
    *,
    min_coherence: float = 0.70,
    max_consecutive_gap: int = 3,
    min_valid_fraction: float = 0.50,
) -> CrossSpectralResult:
    """Compute Hermitian positive semi-definite mean-averaged Welch CSD matrix G_xx(f).

    Note: Uses segment mean averaging (`average="mean"`) rather than V1's median
    single-channel Welch PSD so G_xx(f) remains Hermitian PSD and supports exact
    Bendat-Piersol effective degrees of freedom `n_segments_eff`.
    """
    sig = np.asarray(signals, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"signals must have shape (M, T), got {sig.shape}")
    n_channels, n_samples = sig.shape
    if n_channels < 1:
        raise ValueError("At least one channel is required")
    if n_samples < 16:
        raise ValueError(f"At least 16 time samples are required, got {n_samples}")

    fs = float(fs_hz)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs_hz must be finite and > 0, got {fs_hz}")

    clean_ids = [str(sid).strip() for sid in sensor_ids]
    if len(clean_ids) != n_channels or any(not sid for sid in clean_ids):
        raise ValueError("sensor_ids length must match M and contain non-empty IDs")
    if len(set(clean_ids)) != len(clean_ids):
        raise ValueError("sensor_ids must be unique")

    ov_frac = float(overlap_frac)
    if not math.isfinite(ov_frac) or ov_frac < 0.0 or ov_frac >= 1.0:
        raise ValueError(f"overlap_frac must be in [0, 1), got {overlap_frac}")

    eff_nperseg = _choose_default_nperseg(n_samples) if nperseg is None else int(min(max(8, int(nperseg)), n_samples))
    if eff_nperseg < 8:
        raise ValueError(f"nperseg must be >= 8, got {eff_nperseg}")

    noverlap = min(eff_nperseg - 1, max(0, int(round(ov_frac * eff_nperseg))))
    step = eff_nperseg - noverlap

    win_vals = np.asarray(signal.get_window(window, eff_nperseg, fftbins=True), dtype=np.float64)
    win_energy = float(np.sum(win_vals * win_vals))
    if win_energy <= 0.0:
        raise ValueError(f"Invalid zero-energy window {window!r}")
    df_hz = fs / float(eff_nperseg)
    enbw_hz = compute_window_enbw_hz(fs, win_vals)
    k_segments, n_segments_eff = compute_welch_effective_segments(
        n_samples, eff_nperseg, noverlap, win_vals
    )

    if axis_valid_mask is not None:
        ext_mask = np.asarray(axis_valid_mask, dtype=bool)
        if ext_mask.shape != (n_channels, n_samples):
            raise ValueError(
                f"axis_valid_mask shape {ext_mask.shape} must match signals shape {(n_channels, n_samples)}"
            )
    else:
        ext_mask = None

    freqs_hz = np.fft.rfftfreq(eff_nperseg, d=1.0 / fs)
    n_freqs = len(freqs_hz)
    x_spec = np.zeros((n_channels, k_segments, n_freqs), dtype=np.complex128)
    channel_valid: list[bool] = []
    min_needed_samples = max(16, int(math.ceil(float(min_valid_fraction) * n_samples)))

    for m in range(n_channels):
        finite_m = np.isfinite(sig[m])
        mask_m = finite_m & ext_mask[m] if ext_mask is not None else finite_m
        n_valid = int(np.sum(mask_m))
        max_gap = _max_false_run(mask_m)
        if n_valid < min_needed_samples or max_gap > max_consecutive_gap or n_valid < 2:
            channel_valid.append(False)
            continue

        if np.all(mask_m):
            trace_m = sig[m]
        else:
            valid_idx = np.flatnonzero(mask_m)
            trace_m = np.interp(np.arange(n_samples), valid_idx, sig[m, valid_idx])

        # Slice overlapping windows and subtract per-segment constant mean (matches scipy.signal.csd)
        segs = sliding_window_view(trace_m, eff_nperseg)[::step]
        segs_detrended = segs - np.mean(segs, axis=1, keepdims=True)
        win_segs = segs_detrended * win_vals[None, :]
        x_spec[m] = np.fft.rfft(win_segs, axis=1)
        channel_valid.append(True)

    # One-sided density scaling: DC and Nyquist (even nperseg) get factor 1, others factor 2
    scale = np.full(n_freqs, 2.0 / (fs * win_energy), dtype=np.float64)
    scale[0] = 1.0 / (fs * win_energy)
    if eff_nperseg % 2 == 0 and n_freqs > 1:
        scale[-1] = 1.0 / (fs * win_energy)

    # G_xx[f, i, j] = <X_i(f) * conj(X_j(f))> -> Hermitian PSD
    csd_matrix = np.einsum("mkf,nkf->fmn", x_spec, np.conj(x_spec)) * (
        scale[:, None, None] / float(k_segments)
    )
    return complete_csd_result_from_matrix(
        freqs_hz=freqs_hz,
        sensor_ids=clean_ids,
        csd_matrix=csd_matrix,
        n_segments_eff=float(n_segments_eff),
        df_hz=float(df_hz),
        enbw_hz=float(enbw_hz),
        channel_valid=channel_valid,
        min_coherence=min_coherence,
    )


def complete_csd_result_from_matrix(
    *,
    freqs_hz: np.ndarray,
    sensor_ids: Sequence[str],
    csd_matrix: np.ndarray,
    n_segments_eff: float,
    df_hz: float,
    enbw_hz: float,
    channel_valid: Sequence[bool] | None = None,
    min_coherence: float = 0.70,
) -> CrossSpectralResult:
    """Reconstruct PSD, coherence, phase, and Bendat-Piersol phase uncertainty from Hermitian CSD."""
    freqs_arr = np.asarray(freqs_hz, dtype=np.float64)
    n_freqs = len(freqs_arr)
    clean_ids = [str(s) for s in sensor_ids]
    n_channels = len(clean_ids)
    valid_flags = list(channel_valid) if channel_valid is not None else [True] * n_channels

    csd_clean = np.asarray(csd_matrix, dtype=np.complex128).copy()
    csd_clean = 0.5 * (csd_clean + np.conj(np.swapaxes(csd_clean, 1, 2)))
    diag_idx = np.arange(n_channels)
    csd_clean[:, diag_idx, diag_idx] = csd_clean[:, diag_idx, diag_idx].real + 0.0j

    psd_matrix = np.maximum(csd_clean[:, diag_idx, diag_idx].real, 0.0)
    denom = psd_matrix[:, :, None] * psd_matrix[:, None, :]
    mag_sq = np.abs(csd_clean) ** 2
    coherence_matrix = np.where(denom > 1e-30, mag_sq / np.maximum(denom, 1e-30), 0.0)
    coherence_matrix = np.clip(coherence_matrix, 0.0, 1.0)
    for i in range(n_channels):
        active_i = psd_matrix[:, i] > 1e-30 if valid_flags[i] else np.zeros(n_freqs, dtype=bool)
        coherence_matrix[:, i, i] = np.where(active_i, 1.0, 0.0)

    phase_deg_matrix = np.full((n_freqs, n_channels, n_channels), np.nan, dtype=np.float64)
    phase_unc_deg_matrix = np.full((n_freqs, n_channels, n_channels), np.nan, dtype=np.float64)

    if float(n_segments_eff) >= 4.0:
        valid_pair = np.zeros((n_freqs, n_channels, n_channels), dtype=bool)
        for i in range(n_channels):
            if not valid_flags[i]:
                continue
            for j in range(n_channels):
                if not valid_flags[j]:
                    continue
                valid_pair[:, i, j] = (denom[:, i, j] > 1e-30) & (
                    coherence_matrix[:, i, j] >= float(min_coherence)
                )

        raw_phase_deg = np.rad2deg(np.angle(csd_clean))
        phase_deg_matrix = np.where(valid_pair, raw_phase_deg, np.nan)

        safe_g2 = np.where(valid_pair, np.clip(coherence_matrix, float(min_coherence), 1.0), 1.0)
        sigma_phi_rad = np.sqrt(np.maximum(1.0 - safe_g2, 0.0)) / (
            np.sqrt(safe_g2) * math.sqrt(2.0 * float(n_segments_eff))
        )
        phase_unc_deg_matrix = np.where(valid_pair, np.rad2deg(sigma_phi_rad), np.nan)

        for i in range(n_channels):
            if valid_flags[i]:
                active_i = psd_matrix[:, i] > 1e-30
                phase_deg_matrix[active_i, i, i] = 0.0
                phase_unc_deg_matrix[active_i, i, i] = 0.0

    return CrossSpectralResult(
        freqs_hz=freqs_arr,
        sensor_ids=clean_ids,
        csd_matrix=csd_clean,
        psd_matrix=psd_matrix,
        coherence_matrix=coherence_matrix,
        phase_deg_matrix=phase_deg_matrix,
        phase_unc_deg_matrix=phase_unc_deg_matrix,
        n_segments_eff=float(n_segments_eff),
        df_hz=float(df_hz),
        enbw_hz=float(enbw_hz),
        channel_valid=valid_flags,
    )
