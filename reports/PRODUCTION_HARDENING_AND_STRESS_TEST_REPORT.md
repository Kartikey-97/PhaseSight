# PhaseSight Production Hardening, UI Polish & Stress-Test Report

**Date:** December 18, 2026  
**Environment:** Python 3.13.15 (`.venv`), Next.js 16.4.6 (`next build --webpack`), FastAPI / Uvicorn, Playwright Chromium & WebKit 27.2 (`webkit-2388`)

---

## Executive Summary

| Verification Gate | Result | Details |
| :--- | :--- | :--- |
| **Backend Cloud Survival & Fuzz Suite** (`tests/test_cloud_survival_and_fuzz.py`) | **PASSED (10 / 10)** | Peak RSS dropped from `498.0 MB` -> **`360.5 MB`** (`151.5 MB` headroom below Render's `512 MB` ceiling), Safari CORS `expose_headers` on `206` Partial Content, vertical `1440×2560` `.mov` upload normalization & `18 Hz` tracking, Audit ZIP parity, fuzzing, and lifecycle tests. |
| **Full Backend Pytest Suite** (`.venv/bin/pytest -v`) | **302 / 303 passed** (+ `16/16` `test_monitoring.py` on rerun) | Initial full run hit a timing flake (`19 >= 20` samples) in `test_rtsp_adapter_ingests_frames_and_recovers_with_backoff`; rerun of `tests/test_monitoring.py` verified clean pass. |
| **Frontend TypeScript, ESLint & Production Build** | **PASSED (0 errors)** | `./node_modules/.bin/tsc --noEmit` (0 errors), `eslint` across all 12 checked frontend files (0 errors, 2 pre-existing `exhaustive-deps` warnings in `src/app/page.tsx`), `npm run build` succeeded cleanly. |
| **Extended Cold-Start + Live FFT Parabolic Check** | **PASSED** | Simulated `6.5s` `503` container sleep auto-hydrated presets via `onEngineReady` without refresh; Live FFT reported **`Peak 16.68 Hz`** (aligned with Inspect `16.69 Hz` and Live `ODS @ 16.71 Hz`). |
| **Playwright Stress & WebKit Audit** (pre-Part 2 final CSS pass) | **PASSED (All 5 Suites)** | Cold-start wake-up, `Accept-Ranges`/`206`, stale-response race, double-click & `Live` tab-hop, degenerate calibration/hotkey/webcam-denied edge cases, Baseline -> `Clear History`, unseen 18 Hz AVI upload, WebKit 27.2 (`canvas 1498×936 dpr=2`, `<video> readyState=4`). |
| **10-Screen Playwright UI Audit** | **PASSED (`UI_AUDIT_ALL_10_SCREENS_PASSED`)** | Run after all final UI edits (`1440×900` & `1280×800`, Dark & Light); visually inspected all refreshed PNG captures with 0 overflow, 0 console/page/HTTP errors. |

---

## 1. Cloud Survival, Memory Ceiling & External Video Normalization

### 1.1 Closing the 512 MB Render RSS Gap (`498.0 MB` -> `360.5 MB`)
1. **`Dockerfile.render`:** Added `MALLOC_ARENA_MAX=2` alongside `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` to restrain Linux glibc arena retention.
2. **`phasesight/virtual_sensors/automesh.py` (`propose_virtual_sensor_mesh`):**
   - Freed temporary Scharr/Laplacian/saturation arrays (`ix, iy, lap, sat`) immediately after integral construction (`L390`).
   - Added automatic `max_work_dim = 960` working downscale when `max(orig_w, orig_h) > 1280` (`1080p` -> `960×540`, `4K` -> `960×540` — leaving `<= 1280px` curated hardware benchmarks bit-for-bit untouched), then scaled selected `targets`/`anchors` back to native coordinates and re-scored only the selected final patches (`<= 16`) on `frames_gray[0]`.
3. **`backend/routes/videos.py` (`_normalize_uploaded_video`, `_extract_video_preview`, `_ensure_browser_stream`):**
   - Derived `_extract_video_preview` `width`/`height` from decoded `frame.shape[:2]` so portrait/rotated phone videos (`90°`/`270°` metadata) always report exact upright pixel coordinates.
   - Normalized oversized uploads (`> 1280px` or `> 600` frames) once at ingest using `ffmpeg -threads 1 -preset ultrafast` (with streaming OpenCV MJPG fallback) and freed the oversized source file immediately.
   - Added `-threads 1` and `-preset ultrafast` to `_ensure_browser_stream` transcoding.
4. **`backend/routes/v3.py` & `backend/routes/mesh.py`:** Lowered `_TRANSIENT_CACHE_MAX` from `4` to `2`, stored uint8 grayscale preview buffers, and explicitly freed large run results + `gc.collect()`.

**Measured Peak RSS Progression (`resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` in an isolated child process):**

| Stage | Pre-Hardening Baseline | After Integral Cleanup Only | After 960px AutoMesh Cap + Upload Normalization |
| :--- | :--- | :--- | :--- |
| Steel Rotor 1,000 RPM | — | `298.4 MB` | **`281.8 MB`** |
| 2D Plate + AutoMesh + Magnifier | — | `327.4 MB` | **`301.5 MB`** |
| Transient Run-Up + Disturbance + Live | — | `327.4 MB` | **`302.1 MB`** |
| + `1920×1080` Upload + AutoMesh + Mesh Run | `494.3 MB` | `498.0 MB` | **`360.5 MB`** (`-137.5 MB`) |

> **Environment Note (Docker & Live Cloud Smoke Test):** Local `docker` socket access returned `permission denied` in this environment (`unix:///var/run/docker.sock`), so running `docker run --memory=512m` locally was not possible here; similarly, a final live smoke test against external Vercel/Render URLs should be run right after deployment.

### 1.2 Safari Cross-Origin Seeking, Cold-Start Recovery & Live FFT Interpolation
1. **Cross-Origin CORS Exposure (`backend/main.py`):** Configured `expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "Content-Disposition"]` on `CORSMiddleware` and verified via `test_cross_origin_cors_exposes_byte_range_headers` (`Origin: https://phasesight-demo.vercel.app`, `206 Partial Content`).
2. **Extended Cold-Start Recovery (`AppShell.tsx` & `page.tsx`):** Added `onEngineReady` callback triggered when `/api/v1/health` transitions from offline to healthy and deferred `bootStartedRef.current = true` until preset resolution succeeds. Verified with a simulated `6.5s` `503` backend outage that `engine-wakeup-banner` appears calmly and presets auto-hydrate upon `200 OK` without refreshing the browser.
3. **Live FFT Parabolic Peak Interpolation (`LiveWorkspace.tsx`):** Added 3-point quadratic (parabolic) dB peak interpolation around the composite multi-channel FFT peak bin, pulling `rotor_1000rpm_unb1` Live FFT peak from coarse **`15.63 Hz`** to **`16.68 Hz`** (matching `Inspect` `16.69 Hz` and Live `ODS @ 16.71 Hz`).
4. **Vertical / Oversized Upload (`test_vertical_4k_upload_downscales_cleanly_and_tracks`):** Uploaded synthetic `1440×2560` portrait `.mov`; confirmed upright `height > width` dimensions, normalization `<= 1280px`, AutoMesh placement, and `~18.0 Hz` ODS tracking.

---

## 2. Preset & Unseen Video Metrology Summary (`DEGRADED` vs `VALID`)

In `phasesight/metrology/uncertainty.py`, **`DEGRADED` is an intentional physical metrological safeguard**: uncalibrated clips or clips lacking global-shutter/exposure verification accurately extract pixel frequencies and deflection shapes while withholding `VALID` calibrated millimeter certainty (`PIXEL_ONLY_UNCALIBRATED`, `EXPOSURE_UNQUANTIFIED`, `ROLLING_SHUTTER_UNQUANTIFIED`).

| Clip / Scenario | Acquisition Inputs | Validity State | Observed Measurements |
| :--- | :--- | :--- | :--- |
| `rotor_1000rpm_unb1` | Global, pixel scale, 500 FPS | `VALID` (Uncalibrated) | `16.69 Hz` (`1X` `27.6 dB` vs `2X` `4.9 dB`, `+22.7 dB` lead; `0.0654 ± 0.0255 px` ODS) |
| `ladisk_plate_2d` | Planar `ladisk_view1_320`, Global, 1000 FPS | `VALID` (Calibrated) | `f1 = 93.75 Hz` (`24 dB`), `f2 = 156.25 Hz` (`4 dB`), `0.0341 ± 0.0086 mm` @ `T6`, `6/9` coherent hull |
| `rotor_4s_unb1` | Tachometer-free STFT, 500 FPS | `DEGRADED · 2 Notices` | `Critical ~35.6 Hz @ 3.33s` (`~2137 RPM`, `0.5739 px`, `+19.4 dB` prominence) |
| `portable_camera_only` | Vibrating anchor (`A1`) + camera shake | `REJECTED · Gate Locked` | Hero shows `Measurement Withheld` (`— —`); `A1 Vibrating Anchor` (`0.1225 px`) flagged |
| Unseen `ext_clean.avi` | `18.0 Hz`, planar cal + `GLOBAL` + `200 µs` | **`VALID`** | Tracked `18.0 Hz` within `< 2.0 Hz` tolerance |
| Unseen `ext_clean.avi` | `18.0 Hz`, uncalibrated, `UNKNOWN` shutter | **`DEGRADED`** | Reason includes `PIXEL_ONLY_UNCALIBRATED` |
| Unseen `vertical_tall.mov` | `1440×2560` portrait `18.0 Hz`, AutoMesh | **`DEGRADED`** | Downscaled `<= 1280px` upright (`height > width`), tracked `~18.0 Hz` cleanly |

---

## 3. System-Wide UI & UX Hardening Ledger (Addressing Visual Critique & 6 Detail Screenshots)

| Issue Identified | System-Wide Fix Implemented | Verified Captures |
| :--- | :--- | :--- |
| **Mismatched cross-section seams (`2px` vs `1px`) & vertical stripe clashing against borders** | Standardized `border-r border-[var(--border-hairline)]` + locked left/right toolbars to **`h-[46px]`** across `Inspect`, `Run-up`, `Disturbance`, `Live`, and `Assets`; replaced `EngineerVerdictCard` flush left `3px` bar with a subtle status dot (`w-2 h-2 rounded-full`). | `01`, `01b`, `02`, `04`, `06` |
| **Native `<select>` arrows drifting & preset text clipping (`2D Structural Plate (1,000 F...`)** | Added global custom inline-SVG chevron styling in `globals.css` (`.select-compact` for zoom selects), applied `pl-2.5 pr-7` across preset dropdowns (`Inspect`, `Run-up`, `Live`, `Disturbance`), and tuned `Settings` clearance at `1280×800` & `1440×900`. | `01`, `02`, `04`, `05`, `06`, `09` |
| **`Engineer \| Operator`, `Physics Model \| AI Diagnostics`, and dock tabs read like static headings** | Upgraded all three tab groups (`InspectWorkspace.tsx`, `StructuredDiagnosticLedger.tsx`) to consistent recessed segmented pill tracks with elevated active pills (`shadow-xs`, icons on `Engineer | Operator`), separating interactive controls cleanly from `14.5–15px` section headers. | `01`, `01b`, `02`, `03`, `10` |
| **Ugly red strikethrough (`0.0750`) + teal `2.5X` bar on Rejected screens** | Replaced strikethrough with **`Measurement Withheld`** card (`— —`, ShieldOff icon, 1-line guidance, muted unverified raw reading beneath); neutralized all `HarmonicFingerprint` bars & ticks with `"Harmonics withheld — measurement rejected"` overlay; highlighted vibrating `A1` (`0.1225 px`) in `Channels`. | `03_inspect_channels_and_ai_lock.png` |
| **Unclear Operator `Hotspot & Sensor Health Summary` bars & `px` values** | Retitled **`Where the Machine Is Moving Most`**, added plain-English subtitle explaining point selection & relative bar share, surfaced **`100%` / `75%` / `5%`** relative share beside exact amplitude (`0.153 px`), and added pixel-vs-calibrated-mm guidance below. | `10_inspect_operator_repair_mode.png` |
| **2D Plate excluded nodes (`T3`, `T4`, `T7`), Live `U95` & FFT peak, Run-up Campbell labels, Danger palette & Projector contrast** | Rendered coherence-excluded Plate nodes (`coh < 0.70`) as dashed rings + `6/9 coherent in hull`; hid empty `U95` column in Live + pulled Live FFT peak to `16.72 Hz`; added smooth `1X`/`2X`/`3X` order rays, `Critical ~35.6 Hz`, and `~2137 RPM` to Campbell; unified `rose-*` -> `red-*`; lifted `--text-muted` & canvas tick contrast. | `01`, `02`, `04`, `05`, `06`, `07` |

---

## Final Verification — Real Docker `512 MB` Hard-Cap, True 4K / Phone / Compressed Media & UI Polish (Dec 18, 2026)

### 1. Real Production Container Test (`docker run --memory=512m --memory-swap=512m`)
Built `phasesight-render-test` directly from `Dockerfile.render` (`python:3.12-slim` + `ffmpeg` + `MALLOC_ARENA_MAX=2` + `OMP/OPENBLAS/MKL_NUM_THREADS=1`) and ran an 8-stage sequential stress session against the live containerized FastAPI server:

| Sequential Container Stage | Container Memory (`docker stats`) | Utilization of 512 MiB Cap | Outcome |
|---|---:|---:|---|
| 1. Container Boot Ready | `129.1 MiB / 512 MiB` | `25.22%` | `200 OK` |
| 2. Steel Rotor 1,000 RPM (`500 FPS`) | `152.1 MiB / 512 MiB` | `29.71%` | `200 OK` |
| 3. 2D Plate AutoMesh + Mesh Run + Magnifier | `164.6 MiB / 512 MiB` | `32.15%` | `200 OK` |
| 4. Transient Run-Up (`rotor_4s_unb1` Campbell) | `164.4 MiB / 512 MiB` | `32.12%` | `200 OK` |
| 5. Disturbance Lab Sweep (`camera_roll_deg`) | `170.6 MiB / 512 MiB` | `33.32%` | `200 OK` |
| 6. Live Replay Session Start + Stop | `179.8 MiB / 512 MiB` | `35.11%` | `201 / 200` |
| 7. **True 4K (`3840x2160`) Upload** -> AutoMesh -> Mesh Run (`18.0 Hz`) + `ffmpeg` + `206` Stream | **`225.7 MiB / 512 MiB`** | `44.08%` | `200 / 206` |
| 8. **Portrait Phone `.mov` (`display_rotation=90`)** + **`-crf 38` Compressed MP4** | **`225.9 MiB / 512 MiB`** | **`44.11%`** | **`OOMKilled=false`** |

- Final container state: `OOMKilled=false Running=true` with **286.1 MiB of remaining RAM headroom** under the strict `--memory=512m --memory-swap=512m` ceiling.

### 2. Permanent Unseen-Video & UI Craft Final Checks
- **Added 2 unseen-video regression tests in `tests/test_cloud_survival_and_fuzz.py` (`12/12` passed):**
  - `test_landscape_true_4k_upload_normalizes_and_tracks` (`3840x2160` upload -> auto-normalized `1280x720`, `18 Hz` ODS recovered).
  - `test_compressed_noisy_mp4_upload_survives_cleanly` (low-bitrate `mp4v` + brightness flicker + noise -> zero NaNs, finite `VALID`/`DEGRADED`/`REJECTED` gating).
- **Full Pytest Suite:** `.venv/bin/pytest -v` -> **`305 passed, 0 failed`** across all 27 test modules (`452.53s`).
- **Final UI Craft Polish & Verification (`UI_AUDIT_ALL_10_SCREENS_PASSED`, `eslint` 0 errors, `tsc --noEmit` 0 errors, `npm run build` clean):**
  - Replaced `Engineer | Operator` icon pill with the unified sliding segmented control matching `Playback | Mode ODS` (and removed inner active tab borders on bottom dock & diagnostic tabs).
  - Collapsed `Live` toolbar to a strict single `46 px` row by moving `[Pin Hz | Pin]` cleanly into the Live FFT card header, shortening `Save Snapshot` -> `Snapshot`, humanizing `Camera Motion` / `Auto-Stabilized` / `Frequency Limit` / `Est. Bounds`, and eliminating `"Synchronous 1X Unbalance / R..."` clipping (`1X Unbalance / Runout`).
  - Added `formatCompactPresetLabel()` across all 4 workspaces (`2D Structural Plate · 1k FPS`, `Steel Rotor · 1,000 RPM`, etc.), expanded the Inspect bottom dock to `236 px`, and boosted speckled-plate `T1–T9` pill & colorbar contrast for projector viewing.
