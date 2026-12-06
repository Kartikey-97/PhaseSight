"""[Experimental] Basic Frequency Domain Decomposition (FDD) with harmonic-vs-broadband gating."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy import signal
from scipy.stats import kurtosis

from phasesight.modal.csd import CrossSpectralResult


PeakType = Literal["FORCED_HARMONIC_ODS", "NATURAL_MODE_CANDIDATE"]

_DEFAULT_EXPERIMENTAL_FDD_NOTE = (
    "[Experimental] Basic FDD spectral-peak candidates only (experimental_candidate_only=True); "
    "assumes stationary broadband excitation and does not perform full operational modal identification. "
    "Sharp sinusoidal peaks are labeled FORCED_HARMONIC_ODS rather than structural resonances."
)


@dataclass(frozen=True)
class FddModeCandidate:
    """Experimental candidate spectral peak extracted from FDD S_0(f) (not full modal ID)."""

    frequency_hz: float
    singular_value: float
    dominance_ratio: float
    sensor_ids: list[str]
    mode_shape_mag: list[float]
    mode_shape_phase_deg: list[float]
    mode_shape_complex: list[complex]
    peak_type: PeakType
    harmonic_indicator_c3: float
    p2s_db: float
    spectral_kurtosis: float
    experimental_candidate_only: bool = True
    experimental_note: str = _DEFAULT_EXPERIMENTAL_FDD_NOTE

    def to_dict(self) -> dict[str, Any]:
        """Serialize FDD peak candidate to JSON with explicit experimental_candidate_only marker."""
        return {
            "frequency_hz": float(self.frequency_hz),
            "singular_value": float(self.singular_value),
            "dominance_ratio": float(self.dominance_ratio),
            "sensor_ids": list(self.sensor_ids),
            "mode_shape_mag": [float(v) for v in self.mode_shape_mag],
            "mode_shape_phase_deg": [float(v) for v in self.mode_shape_phase_deg],
            "mode_shape_complex": [[float(z.real), float(z.imag)] for z in self.mode_shape_complex],
            "peak_type": self.peak_type,
            "harmonic_indicator_c3": float(self.harmonic_indicator_c3),
            "p2s_db": float(self.p2s_db),
            "spectral_kurtosis": float(self.spectral_kurtosis),
            "experimental_candidate_only": bool(self.experimental_candidate_only),
            "experimental_note": self.experimental_note,
        }


@dataclass(frozen=True)
class FddResult:
    """Result of [Experimental] Basic FDD SVD peak screening across CSD bins (candidate-only)."""

    freqs_hz: np.ndarray  # (F_band,) float64
    singular_values: np.ndarray  # (F_band, min(M, 3)) float64
    candidate_modes: list[FddModeCandidate]
    experimental_candidate_only: bool = True
    experimental_note: str = _DEFAULT_EXPERIMENTAL_FDD_NOTE

    def to_dict(self) -> dict[str, Any]:
        """Serialize Basic FDD screening result with explicit experimental_candidate_only marker."""
        return {
            "experimental_candidate_only": bool(self.experimental_candidate_only),
            "experimental_note": self.experimental_note,
            "freqs_hz": np.asarray(self.freqs_hz, dtype=np.float64).tolist(),
            "singular_values": np.asarray(self.singular_values, dtype=np.float64).tolist(),
            "candidate_modes": [m.to_dict() for m in self.candidate_modes],
        }


def _classify_peak_type(s0: np.ndarray, idx: int) -> tuple[PeakType, float, float, float]:
    """Classify peak on S_0(f) as FORCED_HARMONIC_ODS vs NATURAL_MODE_CANDIDATE."""
    n = len(s0)
    lo = max(0, idx - 6)
    hi = min(n, idx + 7)
    outer_l = s0[max(0, idx - 6) : max(0, idx - 3)]
    outer_r = s0[min(n, idx + 4) : min(n, idx + 7)]
    outer = np.concatenate([outer_l, outer_r]) if (outer_l.size + outer_r.size) > 0 else s0[lo:hi]
    floor = float(np.median(outer)) if outer.size > 0 else float(np.min(s0[lo:hi]))

    excess = np.maximum(s0 - floor, 0.0)
    ex_total = float(np.sum(excess[lo:hi]))
    ex_3bin = float(np.sum(excess[max(0, idx - 1) : min(n, idx + 2)]))
    c3_ex = ex_3bin / max(ex_total, 1e-30)

    sh_l = excess[max(0, idx - 3) : max(0, idx - 1)]
    sh_r = excess[min(n, idx + 2) : min(n, idx + 4)]
    shoulders = np.concatenate([sh_l, sh_r])
    ex_shoulder = float(np.max(shoulders)) if shoulders.size > 0 else 0.0
    p2s_db = float(10.0 * np.log10(max(float(excess[idx]), 1e-30) / max(ex_shoulder, 1e-30)))

    local_slice = s0[lo:hi]
    sk = float(kurtosis(local_slice, fisher=True)) if local_slice.size >= 4 else 0.0
    if not math.isfinite(sk):
        sk = 0.0

    # Pure steady sinusoids (even worst-case half-bin scalloped under Hann) concentrate >= 93% of
    # excess energy within [idx-1, idx+1] and drop >= 11 dB by +-2..3 bins (or >= 96% overall).
    is_forced_harmonic = (c3_ex >= 0.93 and p2s_db >= 11.0) or (c3_ex >= 0.96)
    peak_type: PeakType = "FORCED_HARMONIC_ODS" if is_forced_harmonic else "NATURAL_MODE_CANDIDATE"
    return peak_type, float(c3_ex), float(p2s_db), float(sk)


def compute_basic_fdd(
    csd: CrossSpectralResult,
    f_min_hz: float,
    f_max_hz: float,
    max_modes: int = 3,
    *,
    min_peak_prominence_db: float = 4.0,
) -> FddResult:
    """[Experimental] Perform Basic FDD via batched SVD of G_xx(f) with harmonic peak gating."""
    if f_min_hz < 0.0 or f_max_hz <= f_min_hz:
        raise ValueError(f"Require 0 <= f_min_hz < f_max_hz, got [{f_min_hz}, {f_max_hz}]")
    if max_modes < 1:
        raise ValueError(f"max_modes must be >= 1, got {max_modes}")

    band_mask = (csd.freqs_hz >= float(f_min_hz)) & (csd.freqs_hz <= float(f_max_hz))
    band_idx = np.flatnonzero(band_mask)
    if band_idx.size < 3:
        raise ValueError("Fewer than 3 CSD frequency bins fall inside [f_min_hz, f_max_hz]")

    freqs_band = np.asarray(csd.freqs_hz[band_idx], dtype=np.float64)
    g_band = np.asarray(csd.csd_matrix[band_idx], dtype=np.complex128)
    n_channels = len(csd.sensor_ids)
    k_sv = min(n_channels, 3)

    # Batched Hermitian/complex SVD: G(f) = U @ diag(S) @ Vh
    u_mats, s_vals, _ = np.linalg.svd(g_band, full_matrices=True)
    singular_values = np.asarray(s_vals[:, :k_sv], dtype=np.float64)
    s0 = singular_values[:, 0]

    # Locate prominent local peaks in S_0(f)
    med_s0 = max(float(np.median(s0)), 1e-30)
    min_height = med_s0 * (10.0 ** (float(min_peak_prominence_db) / 10.0))
    peaks, _ = signal.find_peaks(s0, height=min_height, distance=3)
    if peaks.size == 0 and float(np.max(s0)) >= min_height:
        peaks = np.array([int(np.argmax(s0))], dtype=int)

    # Sort descending by S_0 magnitude
    ranked_peaks = sorted((int(p) for p in peaks), key=lambda p: float(s0[p]), reverse=True)
    candidates: list[FddModeCandidate] = []

    for p_idx in ranked_peaks[: int(max_modes)]:
        freq_p = float(freqs_band[p_idx])
        if freq_p <= 0.0:
            continue
        s0_p = float(s0[p_idx])
        s1_p = float(s_vals[p_idx, 1]) if n_channels >= 2 else 0.0
        dom_ratio = float(s0_p / max(s1_p, 1e-30)) if n_channels >= 2 else 1.0

        u1 = np.asarray(u_mats[p_idx, :, 0], dtype=np.complex128)
        ref_m = int(np.argmax(np.abs(u1)))
        if abs(u1[ref_m]) > 1e-18:
            u1_aligned = u1 * np.exp(-1j * np.angle(u1[ref_m]))
        else:
            u1_aligned = u1.copy()
        norm_u = float(np.linalg.norm(u1_aligned))
        if norm_u > 1e-18:
            u1_aligned = u1_aligned / norm_u

        # Force inactive channels to zero cleanly
        for m, is_ok in enumerate(csd.channel_valid):
            if not is_ok:
                u1_aligned[m] = 0.0 + 0.0j

        peak_type, c3_ex, p2s_db, sk = _classify_peak_type(s0, p_idx)
        candidates.append(
            FddModeCandidate(
                frequency_hz=freq_p,
                singular_value=s0_p,
                dominance_ratio=dom_ratio,
                sensor_ids=list(csd.sensor_ids),
                mode_shape_mag=[float(abs(z)) for z in u1_aligned],
                mode_shape_phase_deg=[float(np.rad2deg(np.angle(z))) for z in u1_aligned],
                mode_shape_complex=[complex(z) for z in u1_aligned],
                peak_type=peak_type,
                harmonic_indicator_c3=c3_ex,
                p2s_db=p2s_db,
                spectral_kurtosis=sk,
            )
        )

    return FddResult(
        freqs_hz=freqs_band,
        singular_values=singular_values,
        candidate_modes=candidates,
    )
