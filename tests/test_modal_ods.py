"""Tests for multichannel CSD, Bendat-Piersol phase uncertainty, ODS, MAC, and Basic FDD."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal

from phasesight.metrology import (
    CROSS_PHASE,
    PIXEL_SPECTRUM,
    FrequencyEnvelope,
    MeasurementValidity,
)
from phasesight.modal import (
    compute_basic_fdd,
    compute_csd_matrix,
    compute_mac,
    extract_ods,
    ods_to_complex_vector,
)


def _make_multichannel_harmonic(
    weights_complex: np.ndarray,
    *,
    freq_hz: float = 20.0,
    fs_hz: float = 200.0,
    n_samples: int = 2048,
    noise_sigma: float = 0.01,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)
    n_ch = len(weights_complex)
    signals = np.zeros((n_ch, n_samples), dtype=np.float64)
    for i, w in enumerate(weights_complex):
        amp = abs(w)
        phi = np.angle(w)
        signals[i] = amp * np.cos(2.0 * math.pi * freq_hz * t + phi)
    if noise_sigma > 0.0:
        signals += rng.normal(0.0, noise_sigma, size=signals.shape)
    return t, signals


def test_csd_matches_scipy_mean_average_and_hermitian_psd():
    """compute_csd_matrix matches scipy.signal.csd(..., average='mean') and stays Hermitian PSD."""
    w_shape = np.array([1.0, 0.8 * np.exp(1j * math.radians(45.0)), -0.6, 0.4 * np.exp(-1j * math.radians(70.0))])
    _, sigs = _make_multichannel_harmonic(w_shape, freq_hz=25.0, fs_hz=200.0, n_samples=1024, noise_sigma=0.05)

    # Inject a short 2-frame NaN gap into ch 1 and an excessive gap into none
    sigs_gap = sigs.copy()
    sigs_gap[1, 300:302] = np.nan

    res = compute_csd_matrix(
        sigs_gap,
        fs_hz=200.0,
        sensor_ids=["s0", "s1", "s2", "s3"],
        nperseg=256,
    )
    assert res.n_segments_eff == pytest.approx(7.0 / (1.0 + 2.0 * (6.0 / 7.0) * (1.0 / 36.0)), rel=1e-6)
    assert res.df_hz == pytest.approx(200.0 / 256.0)
    assert res.enbw_hz == pytest.approx(1.5 * 200.0 / 256.0, rel=1e-4)

    # Exact Hermitian and positive semi-definite across all frequency bins
    for k in range(len(res.freqs_hz)):
        g_k = res.csd_matrix[k]
        assert np.allclose(g_k, g_k.conj().T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(g_k)
        assert float(np.min(eigvals)) >= -1e-12

    # Compare against scipy.signal.csd(s_j, s_i, average='mean') on gap-free channel pair (0, 2)
    f_scipy, p_20 = signal.csd(
        sigs_gap[2],
        sigs_gap[0],
        fs=200.0,
        window="hann",
        nperseg=256,
        noverlap=128,
        detrend="constant",
        scaling="density",
        average="mean",
    )
    assert np.allclose(res.freqs_hz, f_scipy, atol=1e-12)
    assert np.allclose(res.csd_matrix[:, 0, 2], p_20, rtol=1e-10, atol=1e-12)

    # Excessively dropped channel (>3 frame NaN blackout) is cleanly isolated
    sigs_drop = sigs.copy()
    sigs_drop[3, 100:112] = np.nan
    res_drop = compute_csd_matrix(sigs_drop, fs_hz=200.0, sensor_ids=["s0", "s1", "s2", "s3"], nperseg=128)
    assert res_drop.channel_valid == [True, True, True, False]
    assert np.allclose(res_drop.psd_matrix[:, 3], 0.0)


def test_four_channel_beam_ods_bending_and_rocking():
    """4-channel bending [1, 1, 1, 1] & rocking [1, 0.3, -0.3, -1] yield MAC >= 0.99 and phase err <= 2 deg."""
    sensor_ids = ["b0", "b1", "b2", "b3"]

    # 1. Pure bending mode [1, 1, 1, 1] at 25 Hz (exact bin 200/256 * 32 = 25 Hz)
    bend_shape = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.complex128)
    _, sig_bend = _make_multichannel_harmonic(bend_shape, freq_hz=25.0, fs_hz=200.0, n_samples=2048, noise_sigma=0.02)
    csd_bend = compute_csd_matrix(sig_bend, fs_hz=200.0, sensor_ids=sensor_ids, nperseg=256)
    ods_bend = extract_ods(csd_bend, frequency_hz=25.0, order_multiple=1.0)

    assert all(ods_bend.valid_mask)
    assert ods_bend.coherences == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=0.01)
    assert compute_mac(ods_to_complex_vector(ods_bend), bend_shape) >= 0.99
    for ph in ods_bend.phases_deg:
        assert abs(ph) <= 2.0

    # 2. Rocking mode [1, 0.3, -0.3, -1] vs scaled/perturbed baseline
    rock_shape = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.complex128)
    _, sig_rock = _make_multichannel_harmonic(rock_shape, freq_hz=25.0, fs_hz=200.0, n_samples=2048, noise_sigma=0.015)
    csd_rock = compute_csd_matrix(sig_rock, fs_hz=200.0, sensor_ids=sensor_ids, nperseg=256)
    ods_rock = extract_ods(csd_rock, frequency_hz=25.0, reference_sensor_id="b0")

    assert compute_mac(ods_to_complex_vector(ods_rock), rock_shape) >= 0.99
    expected_phases = [0.0, 0.0, 180.0, 180.0]
    for got, exp in zip(ods_rock.phases_deg, expected_phases):
        err = abs(((got - exp + 180.0) % 360.0) - 180.0)
        assert err <= 2.0

    # Amplitude ratio vs baseline matches 2.0x scale
    _, sig_rock_2x = _make_multichannel_harmonic(
        2.0 * rock_shape, freq_hz=25.0, fs_hz=200.0, n_samples=2048, noise_sigma=0.015, seed=99
    )
    csd_2x = compute_csd_matrix(sig_rock_2x, fs_hz=200.0, sensor_ids=sensor_ids, nperseg=256)
    ods_2x = extract_ods(csd_2x, frequency_hz=25.0, reference_sensor_id="b0", baseline_ods=ods_rock)
    assert ods_2x.baseline_mac is not None and ods_2x.baseline_mac >= 0.99
    assert ods_2x.amplitude_ratio_vs_baseline == pytest.approx(2.0, rel=0.03)


def test_bendat_piersol_phase_unc_matches_monte_carlo():
    """Bendat-Piersol sigma_phi agrees with Monte Carlo empirical phase std within +/- 20%."""
    rng = np.random.default_rng(7)
    fs = 200.0
    nperseg = 128
    n_samples = 1024  # K = 15, n_d_eff ~ 14.26
    n_trials = 400
    emp_phases_deg: list[float] = []
    bp_uncs_deg: list[float] = []

    for _ in range(n_trials):
        common = rng.normal(0.0, 1.0, n_samples)
        s0 = common + rng.normal(0.0, 0.35, n_samples)
        s1 = common + rng.normal(0.0, 0.35, n_samples)
        csd = compute_csd_matrix(
            np.vstack([s0, s1]),
            fs_hz=fs,
            sensor_ids=["c0", "c1"],
            nperseg=nperseg,
        )
        idx = int(np.argmin(np.abs(csd.freqs_hz - 40.0)))
        if csd.coherence_matrix[idx, 1, 0] >= 0.70:
            emp_phases_deg.append(float(csd.phase_deg_matrix[idx, 1, 0]))
            bp_uncs_deg.append(float(csd.phase_unc_deg_matrix[idx, 1, 0]))

    assert len(emp_phases_deg) >= int(0.8 * n_trials)
    emp_std_deg = float(np.std(emp_phases_deg, ddof=1))
    mean_bp_deg = float(np.mean(bp_uncs_deg))
    assert abs(mean_bp_deg - emp_std_deg) / emp_std_deg <= 0.20


def test_uncorrelated_noise_coherence_gate_and_rolling_shutter_mask():
    """Uncorrelated noise masks 100% of cross-phases; rolling-shutter gate blocks non-ref ODS phase."""
    rng = np.random.default_rng(55)
    noise = rng.normal(0.0, 1.0, size=(2, 4096))
    csd_n = compute_csd_matrix(noise, fs_hz=200.0, sensor_ids=["n0", "n1"], nperseg=128)
    # K = 63 segments, E[gamma2] ~ 1/63 = 0.016 << 0.70 across all bins
    off_diag = csd_n.phase_deg_matrix[1:, 1, 0]
    assert np.all(np.isnan(off_diag))
    ods_n = extract_ods(csd_n, frequency_hz=35.0)
    non_ref_idx = 1 if ods_n.reference_sensor_id == "n0" else 0
    assert ods_n.valid_mask[non_ref_idx] is False
    assert ods_n.phase_unc_deg[non_ref_idx] is None

    # Rolling-shutter phase gate in extract_ods prevents uncompensated phase leakage
    shape = np.array([1.0, np.exp(1j * math.radians(75.0))], dtype=np.complex128)
    _, clean_sig = _make_multichannel_harmonic(shape, freq_hz=20.0, fs_hz=120.0, n_samples=720)
    csd_c = compute_csd_matrix(clean_sig, fs_hz=120.0, sensor_ids=["top", "bot"], nperseg=128)
    rs_env = FrequencyEnvelope(
        f_min_hz=0.5,
        f_max_hz=50.4,
        nyquist_hz=60.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=1.157,  # rolling-shutter cap below 20 Hz
        exposure_attenuation_quantified=True,
    )
    rs_val = MeasurementValidity(
        calibration_state="CALIBRATED_PLANAR",
        validity_state="DEGRADED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=rs_env,
        permitted_analyses=[PIXEL_SPECTRUM],  # CROSS_PHASE stripped
        reasons=["ROLLING_SHUTTER_PHASE_GATED"],
    )
    ods_gated = extract_ods(csd_c, frequency_hz=20.0, validity=rs_val, reference_sensor_id="top")
    assert ods_gated.valid_mask == [True, False]
    assert ods_gated.phases_deg[1] == 0.0
    assert ods_gated.phase_unc_deg[1] is None


def test_basic_fdd_recovers_broadband_modes_and_labels_forced_harmonics():
    """Basic FDD recovers 2-DOF damped broadband modes (MAC >= 0.95) and flags pure tones as FORCED_HARMONIC_ODS."""
    rng = np.random.default_rng(19)
    fs = 200.0
    n_samples = 4096

    # 1. 2-DOF broadband-excited lightly damped beam modes at ~18 Hz & ~44 Hz (zeta = 0.03)
    # Pre-warp digital resonant frequencies for bilinear discretization
    w1 = 2.0 * fs * math.tan(math.pi * 18.0 / fs)
    w2 = 2.0 * fs * math.tan(math.pi * 44.0 / fs)
    zeta = 0.03
    b1, a1 = signal.bilinear([w1 * w1], [1.0, 2.0 * zeta * w1, w1 * w1], fs=fs)
    b2, a2 = signal.bilinear([w2 * w2], [1.0, 2.0 * zeta * w2, w2 * w2], fs=fs)
    q1 = signal.lfilter(b1, a1, rng.normal(0.0, 1.0, n_samples))
    q2 = signal.lfilter(b2, a2, rng.normal(0.0, 1.0, n_samples))

    phi1 = np.array([1.0, 0.85, 0.55, 0.25], dtype=np.float64)
    phi2 = np.array([1.0, 0.25, -0.45, -0.95], dtype=np.float64)
    sigs_bb = np.outer(phi1, q1) + np.outer(phi2, q2) + rng.normal(0.0, 0.015, (4, n_samples))

    csd_bb = compute_csd_matrix(sigs_bb, fs_hz=fs, sensor_ids=["s0", "s1", "s2", "s3"], nperseg=256)
    fdd_bb = compute_basic_fdd(csd_bb, f_min_hz=5.0, f_max_hz=80.0, max_modes=3)
    assert fdd_bb.experimental_candidate_only is True
    assert fdd_bb.to_dict()["experimental_candidate_only"] is True
    assert fdd_bb.singular_values.shape[1] == 3
    assert len(fdd_bb.candidate_modes) >= 2

    # Match both resonant modes within +-1 frequency bin
    mode1 = min(fdd_bb.candidate_modes, key=lambda m: abs(m.frequency_hz - 18.0))
    mode2 = min(fdd_bb.candidate_modes, key=lambda m: abs(m.frequency_hz - 44.0))
    assert abs(mode1.frequency_hz - 18.0) <= csd_bb.df_hz
    assert abs(mode2.frequency_hz - 44.0) <= csd_bb.df_hz
    assert mode1.peak_type == "NATURAL_MODE_CANDIDATE"
    assert mode2.peak_type == "NATURAL_MODE_CANDIDATE"
    assert mode1.experimental_candidate_only is True
    assert mode1.to_dict()["experimental_candidate_only"] is True
    assert compute_mac(np.asarray(mode1.mode_shape_complex), phi1) >= 0.95
    assert compute_mac(np.asarray(mode2.mode_shape_complex), phi2) >= 0.95

    # 2. Pure steady sinusoids (both on-bin and off-bin) -> FORCED_HARMONIC_ODS
    t = np.arange(n_samples, dtype=np.float64) / fs
    sigs_tonal = (
        np.outer(phi1, np.sin(2.0 * math.pi * 25.0 * t))
        + np.outer(phi2, 0.7 * np.sin(2.0 * math.pi * 55.35 * t + 0.4))
        + rng.normal(0.0, 0.05, (4, n_samples))
    )
    csd_tonal = compute_csd_matrix(sigs_tonal, fs_hz=fs, sensor_ids=["s0", "s1", "s2", "s3"], nperseg=256)
    fdd_tonal = compute_basic_fdd(csd_tonal, f_min_hz=5.0, f_max_hz=80.0, max_modes=3)
    assert len(fdd_tonal.candidate_modes) >= 2
    for mode in fdd_tonal.candidate_modes[:2]:
        assert mode.peak_type == "FORCED_HARMONIC_ODS"
        assert mode.experimental_candidate_only is True
        assert mode.to_dict()["experimental_candidate_only"] is True
        assert "FORCED_HARMONIC_ODS" in mode.experimental_note


def test_ods_phase_sign_convention_known_offsets_and_noise_scaling():
    """Verify exact extract_ods phase sign (+45 deg lead, -90 deg lag, +180 deg) and Bendat-Piersol noise scaling."""
    fs = 200.0
    freq_hz = 25.0  # exact FFT bin for nperseg=256 (25 = 32 * 200 / 256)
    n_samples = 2048
    t = np.arange(n_samples, dtype=np.float64) / fs

    expected_deg = [0.0, 45.0, -90.0, 180.0]
    sigs_clean = np.vstack(
        [np.cos(2.0 * math.pi * freq_hz * t + math.radians(deg)) for deg in expected_deg]
    )
    sensor_ids = ["ref_0", "lead_45", "lag_90", "anti_180"]

    csd_clean = compute_csd_matrix(sigs_clean, fs_hz=fs, sensor_ids=sensor_ids, nperseg=256)
    ods_clean = extract_ods(csd_clean, frequency_hz=freq_hz, reference_sensor_id="ref_0")

    assert ods_clean.valid_mask == [True, True, True, True]
    for idx, (got, exp) in enumerate(zip(ods_clean.phases_deg, expected_deg)):
        if abs(exp) == 180.0:
            # +-180 deg wrap equivalence
            wrapped_err = abs(((got - exp + 180.0) % 360.0) - 180.0)
            assert wrapped_err <= 1.5, f"ch {idx}: got {got}, expected {exp}"
        else:
            # Strict signed equality (+45 deg stays +45 deg; -90 deg stays -90 deg)
            assert abs(got - exp) <= 1.5, f"ch {idx}: signed phase mismatch got {got}, expected {exp}"

    # Verify CSD matrix Hermitian phase antisymmetry: arg(G_{r,i}) == -arg(G_{i,r})
    bin_idx = int(np.argmin(np.abs(csd_clean.freqs_hz - freq_hz)))
    assert csd_clean.phase_deg_matrix[bin_idx, 1, 0] == pytest.approx(45.0, abs=1.0)
    assert csd_clean.phase_deg_matrix[bin_idx, 0, 1] == pytest.approx(-45.0, abs=1.0)
    assert csd_clean.phase_deg_matrix[bin_idx, 2, 0] == pytest.approx(-90.0, abs=1.0)
    assert csd_clean.phase_deg_matrix[bin_idx, 0, 2] == pytest.approx(90.0, abs=1.0)

    # Under independent broadband noise across Monte Carlo draws, empirical phase std scales cleanly with sigma_phi
    rng = np.random.default_rng(42)
    sigmas_obs: list[float] = []
    sigmas_bp: list[float] = []
    for noise_sd in (0.15, 0.45):
        errs: list[float] = []
        bps: list[float] = []
        for _ in range(80):
            noisy = sigs_clean[:2] + rng.normal(0.0, noise_sd, size=(2, n_samples))
            csd_n = compute_csd_matrix(noisy, fs_hz=fs, sensor_ids=["ref_0", "lead_45"], nperseg=256)
            ods_n = extract_ods(csd_n, frequency_hz=freq_hz, reference_sensor_id="ref_0", min_coherence=0.5)
            if ods_n.valid_mask[1] and ods_n.phase_unc_deg[1] is not None:
                errs.append(ods_n.phases_deg[1] - 45.0)
                bps.append(float(ods_n.phase_unc_deg[1]))
        assert len(errs) >= 70
        emp_sd = float(np.std(errs, ddof=1))
        mean_bp = float(np.mean(bps))
        assert abs(emp_sd - mean_bp) / max(mean_bp, 1e-9) <= 0.35
        sigmas_obs.append(emp_sd)
        sigmas_bp.append(mean_bp)
    assert sigmas_obs[1] > 2.0 * sigmas_obs[0]
    assert sigmas_bp[1] > 2.0 * sigmas_bp[0]
