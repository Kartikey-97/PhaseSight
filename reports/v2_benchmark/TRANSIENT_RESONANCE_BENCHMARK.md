# Transient Resonance & Multi-Point Campbell Benchmark (Kang Ramp-Up)

| Clip | Frames | Validity | Optical Peak Freq (Hz) | Eddy Peak Freq (Hz) | Resonance Δf (Hz) | Ridge Corr vs Eddy | Ridge MAE (Hz) | VibeField LONO RelErr |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4s-Unb1 | 3719 | DEGRADED | 35.66 | 35.16 | 0.51 | 0.9984 | 0.67 | N/A |
| 6s-Unb1 | 3761 | DEGRADED | 35.39 | 35.16 | 0.23 | 0.9935 | 0.77 | N/A |

## Detailed Findings
### 4s-Unb1
- Ego-motion tier: `TIER1_TRANSLATION` (RMS residual `0.0132 px`)
- AutoMesh probe (30 frames): `8` targets, `4` anchors, `5622` rejected grid patches
- Optical ridge sweep: `1.95` -> `50.11 Hz` (peak at `t=3.33 s`, `f=35.66 Hz`, `0.990 px`)
- Reference Eddy Ch#4 peak resonance: `t=12.16 s` (aligned window `dt=8.94 s`), `f=35.16 Hz`
- Mode A crossings detected: `3` | Mode B crossings detected: `1`
- Transient ODS slice at `(t=3.33s, f=35.66Hz)`: valid_sensors=`5`, cross_phase_suppressed=`False`
- VibeField status: `COLLINEAR_1D_SUPPORT`

### 6s-Unb1
- Ego-motion tier: `TIER1_TRANSLATION` (RMS residual `0.0156 px`)
- AutoMesh probe (30 frames): `8` targets, `4` anchors, `5627` rejected grid patches
- Optical ridge sweep: `1.95` -> `50.10 Hz` (peak at `t=4.74 s`, `f=35.39 Hz`, `1.210 px`)
- Reference Eddy Ch#4 peak resonance: `t=15.36 s` (aligned window `dt=10.67 s`), `f=35.16 Hz`
- Mode A crossings detected: `5` | Mode B crossings detected: `1`
- Transient ODS slice at `(t=4.74s, f=35.39Hz)`: valid_sensors=`5`, cross_phase_suppressed=`False`
- VibeField status: `COLLINEAR_1D_SUPPORT`
