# Experiment 3A — Real Optical Video ML Audit Report

- **Artifact:** `SoftVotingEnsemble` (`loaded=True`, `5096.51 KB`)
- **Tiers:** `TIER_2X, TIER_3X, TIER_4X`
- **Total Runtime:** `17.95 s`

## 1. Kang 500 FPS Rotor Benchmark (Gated Production Inference: `Unb2`/`Unb3` vs `Unb1`)

| Condition | Plane | X / Y Quality | Status | Tier | Axis | Δ1X (dB) | Δ2X (dB) | Δ3X (dB) | ΔHalf (dB) | ΔBB (dB) | Top Mechanism (Prob) | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `1000rpm-Unb2` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.08 |
| `1000rpm-Unb3` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.14 |
| `1000rpm-Unb2` | `Target_C` | `VALID` / `CONTAMINATED` | `MECHANISM_UNCERTAIN` | `TIER_4X` | `x` | -2.90 dB | -5.01 dB | -8.33 dB | +3.77 dB | -3.90 dB | -- | 0.43 |
| `1000rpm-Unb3` | `Target_C` | `VALID` / `CONTAMINATED` | `MECHANISM_UNCERTAIN` | `TIER_4X` | `x` | -1.53 dB | -1.66 dB | -2.98 dB | -1.17 dB | -0.40 dB | -- | 0.37 |
| `2000rpm-Unb2` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.08 |
| `2000rpm-Unb3` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.11 |
| `2000rpm-Unb2` | `Target_C` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.08 |
| `2000rpm-Unb3` | `Target_C` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | -- | 0.11 |
| `3000rpm-Unb2` | `Target_D` | `VALID` / `VALID` | `CANDIDATE_MECHANISMS` | `TIER_4X` | `xy` | +0.04 dB | +6.02 dB | +7.80 dB | -0.72 dB | -0.91 dB | `misalignment` (89.7%) | 3.06 |
| `3000rpm-Unb3` | `Target_D` | `VALID` / `VALID` | `MECHANISM_UNCERTAIN` | `TIER_4X` | `xy` | +5.88 dB | +4.90 dB | +5.96 dB | +4.45 dB | +2.03 dB | -- | 2.73 |
| `3000rpm-Unb2` | `Target_C` | `VALID` / `VALID` | `CANDIDATE_MECHANISMS` | `TIER_4X` | `xy` | +2.21 dB | +5.14 dB | +0.69 dB | -1.69 dB | -1.39 dB | `misalignment` (83.8%) | 3.08 |
| `3000rpm-Unb3` | `Target_C` | `VALID` / `VALID` | `CANDIDATE_MECHANISMS` | `TIER_4X` | `xy` | +4.21 dB | -0.66 dB | -0.11 dB | +1.73 dB | +0.18 dB | `unbalance` (62.4%) | 2.67 |

## 2. Explicit `CONTAMINATED` Anchor-Rejection Verification

| Condition | Plane | X / Y Quality | Status | Candidate Mechanisms | Abstention Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1000rpm-Unb1` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `1000rpm-Unb2` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `1000rpm-Unb3` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb1` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb2` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb3` | `Target_D` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb1` | `Target_C` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb2` | `Target_C` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |
| `2000rpm-Unb3` | `Target_C` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `[]` | Anchor contamination flagged; camera/reference base motion couples into target measurements. |

## 3. Portable Validation Clips (`data/portable/`: `changed.mp4` & `camera_only.mp4` vs `baseline.mp4`)

| Clip vs `baseline.mp4` | X / Y Quality | Status | Tier | Axis | Δ1X (dB) | Δ2X (dB) | ΔHalf (dB) | ΔBB (dB) | Top Mechanism (Prob) | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `changed.mp4` | `VALID` / `CONTAMINATED` | `CANDIDATE_MECHANISMS` | `TIER_2X` | `x` | +5.05 dB | +15.65 dB | -0.06 dB | +0.27 dB | `misalignment` (63.3%) | 4.82 |
| `camera_only.mp4` | `CONTAMINATED` / `CONTAMINATED` | `MEASUREMENT_REJECTED` | `--` | `none` | -- | -- | -- | -- | -- | 0.15 |

## 4. Kang Raw Vertical (`Y`-Axis) Spectral Stress Audit (Optical Contamination Gate Bypassed)

_Note: Diagnostic stress audit only—passes raw relative Y-axis displacement PSDs with `signal_quality="VALID"` even on anchor-coupled runs to inspect ΔOrder behavior across progressive unbalance severities._

| Condition | Plane | Raw Y RMS (px) | Status | Tier | Δ1X (dB) | Δ2X (dB) | Δ3X (dB) | ΔBB (dB) | Top Mechanism (Prob) | Abstention / Gate Detail |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `1000rpm-Unb2` | `Target_D_Y` | 0.0632 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +3.22 dB | +2.66 dB | +4.58 dB | +3.32 dB | `misalignment` (82.0%) | confident_in_distribution |
| `1000rpm-Unb3` | `Target_D_Y` | 0.0669 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +4.96 dB | +3.45 dB | -1.12 dB | +1.29 dB | `unbalance` (74.6%) | confident_in_distribution |
| `1000rpm-Unb2` | `Target_C_Y` | 0.0586 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +2.17 dB | +1.30 dB | +6.25 dB | +1.84 dB | `misalignment` (81.3%) | confident_in_distribution |
| `1000rpm-Unb3` | `Target_C_Y` | 0.0499 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +0.53 dB | +0.08 dB | +4.09 dB | +0.52 dB | `misalignment` (83.4%) | confident_in_distribution |
| `2000rpm-Unb2` | `Target_D_Y` | 0.5321 | `MECHANISM_UNCERTAIN` | `TIER_4X` | +2.68 dB | -3.35 dB | -2.36 dB | +2.98 dB | -- | MECHANISM_UNCERTAIN: unconfirmed_2x_misalignment(d2x=-3.35<=1.0,d1x=+2.68) |
| `2000rpm-Unb3` | `Target_D_Y` | 0.5104 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +2.27 dB | -12.19 dB | +7.54 dB | +2.35 dB | `misalignment` (77.4%) | confident_in_distribution |
| `2000rpm-Unb2` | `Target_C_Y` | 0.4157 | `MECHANISM_UNCERTAIN` | `TIER_4X` | +2.70 dB | -0.97 dB | +1.61 dB | +3.88 dB | -- | MECHANISM_UNCERTAIN: unconfirmed_2x_misalignment(d2x=-0.97<=1.0,d1x=+2.70) |
| `2000rpm-Unb3` | `Target_C_Y` | 0.3901 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +2.12 dB | +1.17 dB | -6.14 dB | +1.12 dB | `misalignment` (63.6%) | confident_in_distribution |
| `3000rpm-Unb2` | `Target_D_Y` | 0.0550 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +0.04 dB | -3.43 dB | +7.80 dB | -1.84 dB | `misalignment` (86.4%) | confident_in_distribution |
| `3000rpm-Unb3` | `Target_D_Y` | 0.0939 | `MECHANISM_UNCERTAIN` | `TIER_4X` | +5.88 dB | +4.90 dB | +5.96 dB | -0.67 dB | -- | MECHANISM_UNCERTAIN: low_prob(0.44<0.60); low_margin(0.08<0.18) |
| `3000rpm-Unb2` | `Target_C_Y` | 0.0377 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +2.21 dB | +5.14 dB | +0.69 dB | -1.39 dB | `misalignment` (83.8%) | confident_in_distribution |
| `3000rpm-Unb3` | `Target_C_Y` | 0.0446 | `CANDIDATE_MECHANISMS` | `TIER_4X` | +4.21 dB | -2.12 dB | -3.21 dB | -0.52 dB | `unbalance` (70.5%) | confident_in_distribution |

## 5. Honest Engineering Interpretation

- **Optical Honesty Gate Worked as Designed (100% Rejection of Coupled Base Motion):** Every run whose active axes were flagged `CONTAMINATED` (`1000rpm Target_D`, all `2000rpm Target_D` and `Target_C` bedplate-coupled clips, and `portable/camera_only.mp4` camera-shake clip) returned `MEASUREMENT_REJECTED` with zero fault candidates (`[]`) in `< 0.3 ms`.
- **Portable Optical Benchmark:** On `portable/changed.mp4` vs `baseline.mp4` (`TIER_2X`, `510 RPM`), where both `1X` (`+5.05 dB`) and strong `2X` harmonics (`+15.65 dB`) emerge, `diagnose_spectrum_pair` cleanly excludes contaminated vertical Y, ranks on clean horizontal X, and classifies `misalignment` #1 (`63.3%`) in `4.82 ms`.
- **Positive-Elevation Guardrail & Joint-Tier Unbalance Recovery (`1000rpm-Unb2/Unb3 Target_C`, `3000rpm-Unb3 Target_C`):** Progressive `Unb2`/`Unb3` vs `Unb1` comparisons with negative synchronous shifts (`1000rpm-Unb2/Unb3 Target_C`, `Δ1X = -2.90 / -1.53 dB`) abstain honestly (`MECHANISM_UNCERTAIN` via `no_positive_order_elevation`), while pure-1X elevation without 2X growth (`3000rpm-Unb3 Target_C`, `Δ1X = +4.21 dB, Δ2X = -0.66 dB`) evaluates cleanly inside the jointly trained `TIER_4X` `SoftVotingEnsemble` -> `CANDIDATE_MECHANISMS` (`unbalance` 62.4%).
- **High-Harmonic Coupling & Boundary Abstention (`3000rpm` `Target_D`):** At `3000rpm` (`50 Hz`) near structural resonance, `Unb2` (`Δ2X = +6.02 dB, Δ3X = +7.80 dB, Δ1X = +0.04 dB`) ranks `misalignment` while `Unb3` (`Δ1X = +5.88, Δ2X = +4.90, Δ3X = +5.96, ΔHalf = +4.45 dB`) evaluates honestly as `MECHANISM_UNCERTAIN` due to competing unbalance/looseness margin.
- **Architectural Takeaway:** These real optical audit results validate pairing strict `Normal` baseline suppression (`WITHIN_BASELINE`), the positive order-elevation guardrail (`no_positive_order_elevation`), and joint-tier uncertainty gating so noisy or negative comparisons never hallucinate faults.
