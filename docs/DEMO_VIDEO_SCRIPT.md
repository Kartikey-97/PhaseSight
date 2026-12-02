# PhaseSight — 3-Minute Demo Video Script (180 Seconds)

**Target Runtime:** `3:00` exact (`180 s`) · **Theme:** Live Optical Physics + Abstain-First Local AI + Verified Research Proof

---

## 0:00 – 0:30 · Hook & The Hidden Optical Problem (30s)

- **On Screen:** Show a rotating shaft clip (`data/rotor_dataset` or Live/Batch preview in PhaseSight) alongside **`reports/figures/fig1_subpixel_harmonic_fix.png`**.
- **Narration:**
  > "Can you diagnose a rotating machine's fault mechanism using just an ordinary camera—with zero contact accelerometers and zero cloud APIs?
  > Most vision scripts fail before ML even starts: standard OpenCV `phaseCorrelate` amplifies 8-bit camera noise into fake `2X` harmonics—up to 21% distortion at sub-pixel amplitudes—making a healthy rotor look misaligned.
  > Meet **PhaseSight**: a sub-pixel optical vibration workstation combining Guizar-Sicairos ZNCC tracking, stationary anchor camera-shake cancellation, and abstain-first baseline-relative AI."

---

## 0:30 – 1:10 · Live / Batch Inspection + ΔOrder AI DiagnosticPanel (40s)

- **Exact UI Actions (`http://localhost:3000`):**
  1. Open **`Batch Inspect`** tab in the top navigation bar.
  2. Select asset **`Demo Bench Unit`** (`510 RPM` nominal speed) and load preset **`Portable Rig — Changed Condition (60 FPS)`** (`portable_changed`).
  3. Click **`Run Inspection`** — point cursor at the oscilloscope waveform, the Welch spectrum showing **`1X 8.50 Hz`** and emergent **`2X 17.0 Hz`**, and the **`TIER_2X`** badge.
  4. Scroll to **`LOCAL AI DIAGNOSTICS` (`DiagnosticPanel`)**: select **`Asset Active Healthy Baseline`**, verify **`510 RPM`**, click **`Run AI Mechanism Screening`** (reference `reports/e2e_screenshots/08_diagnostic_panel_batch.png`).
  5. Click **`Inspect Run Report`** -> **`Printable Report`** to briefly flash the light-theme PDF engineering sheet with the **`Local AI Mechanism Screening`** block.
- **Narration:**
  > "We load an 8.5 Hz machine clip and run batch inspection. Notice PhaseSight measures target ROI motion relative to a rigid background anchor ROI—cleaning horizontal `X` (`31.9 dB` 1X prominence) while automatically flagging vertical `Y` as `CONTAMINATED`.
  > Below, `DiagnosticPanel` gates on `TIER_2X` bandwidth (`2.3X`–`3.3X`), computes noise-clamped deltas (`Δ1X = +5.0 dB`, `Δ2X = +15.7 dB`), and ranks **`Shaft Misalignment (63.3%)`** #1 in milliseconds—100% locally on CPU, complete with printable engineering reports."

---

## 1:10 – 1:50 · Responsible AI Proof: Rejecting Junk & Disclosing Limits (40s)

- **Exact UI Actions:**
  1. In **`Batch Inspect`**, switch preset to **`Portable Rig — Environmental Camera Motion Only (60 FPS)`** (`portable_camera_only`) and click **`Run Inspection`** + **`Run AI Mechanism Screening`**.
  2. Point cursor at the red **`MEASUREMENT REJECTED`** badge (`[]` fault candidates, **Anchor contamination flagged**).
  3. Click **`Model Card & Benchmarks`** in `DiagnosticPanel` header to open the disclosure modal (reference `reports/e2e_screenshots/09_model_card_modal.png`).
- **Narration:**
  > "Responsible industrial AI means knowing when *not* to predict. When we feed PhaseSight a camera-shake clip (`camera_only.mp4`)—where camera tripod motion couples into both ROIs—the optical honesty gate returns **`MEASUREMENT_REJECTED`** in sub-milliseconds with **zero** fault candidates. Across the 500 FPS Kang rotor benchmark, it rejects `9/9` bedplate-contaminated clips automatically.
  > Clicking **`Model Card & Benchmarks`** shows full transparency: `0.999` cross-rig F1, exact all-tier OOD limits (`30.3%` `TIER_2X` -> `38.6%` `TIER_3X` -> `47.2%` `TIER_4X` bearing / `3.3%` looseness at 2X), and an explicit disclosure that high-frequency bearing faults require ultrasonic contact monitoring or higher-FPS cameras."

---

## 1:50 – 2:30 · The Research & Ablation Proof (`fig1`, `fig3`, `fig2`) (40s)

- **On Screen:** Cycle cleanly across the three dark-theme benchmark figures:
  - `reports/figures/fig1_subpixel_harmonic_fix.png` (10s)
  - `reports/figures/fig3_optical_sensor_agreement.png` (12s)
  - `reports/figures/fig2_cross_rig_transfer_ablation.png` (18s)
- **Narration:**
  > "Everything is backed by empirical audits. First, replacing `phaseCorrelate` with Guizar-Sicairos `upsampled_zncc` cuts 8-bit noisy RMSE by **23x to 41x**, passing `30/30` synthetic gates (`fig1`).
  > Against paired **1,000 Hz eddy-current probes** on the Kang 500 FPS industrial rotor dataset, Velocity PSD agreement hits **`0.993–1.000`** at 1000–2000 RPM and jumps from `0.342` to `0.998` on `3000 RPM Unb3 Target_C` (`fig3`).
  > Finally, our **Baseline-Relative `ΔOrder`** formulation cancels rig transfer functions across real `MAFAULDA` and `Brito V3` datasets—jumping zero-shot transfer from **`0.336` to `0.999` Macro-F1** and beating the physics rule on all 5 splits (`fig2`)."

---

## 2:30 – 3:00 · Headless CLI & One-Command Open-Source Wrap (30s)

- **On Screen:** Terminal window running live CLI command, then showing `docker-compose.yml` + `README.md` hero in VS Code / browser:
  ```bash
  MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
    --baseline-video data/portable/baseline.mp4 \
    --target 360,110,160,160 --anchor 60,100,160,160 --rpm 510
  ```
- **Narration:**
  > "For field engineers and edge gateways, PhaseSight also runs headlessly from the CLI—outputting deltas, `TIER_2X` gates, and candidate fault rankings in one command—or deploys anywhere via `docker compose up --build`, backed by 170 automated tests under the MIT License.
  > **PhaseSight**: optical truth first, transfer-invariant physics features second, and honest abstention always."
