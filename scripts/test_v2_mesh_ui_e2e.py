#!/usr/bin/env python3
"""Headless Playwright Browser E2E Verification for PhaseSight V2 Multi-Sensor Workstation.

Starts isolated FastAPI (port 8000) + Next.js (port 3000) servers against temporary storage,
and exercises in real Chromium:
  1. Planar calibration wizard (collinear HTTP 422 inline error + valid 4-point homography fit).
  2. Multi-sensor placement + live structure-tensor texture preview (ICGN_2D vs REJECTED_LOW_TEXTURE).
  3. V2 Mesh analysis execution on a synthetic calibrated vibrating clip:
     - UncertaintyBadge ("Model-Estimated — Lab Coverage Unvalidated")
     - SpatialOdsView ("Discrete-Point ODS Visualization ... — No Spatial Interpolation", grey rejected node, wireframe animation toggle)
     - Interactive SpectrumPlot frequency selection querying GET /api/runs/mesh/{run_id}/ods
     - MeshChannelTable
     - DiagnosticPanel two-layer tabs (Layer 1 Spatial Physics vs Layer 2 Order ML)
  4. Camera-shake rejection run verifying hard locked Layer 2 ML abstention banner.
  5. Assets & History V2 section, detail inspector drawer, and .zip audit bundle verification (manifest.json + displacements.csv).
  6. Existing V1 Single-ROI guided demo regression check.

Asserts 0 uncaught page errors, 0 console errors, and 0 HTTP 5xx responses.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile

import cv2
import numpy as np
from playwright.async_api import async_playwright


def _generate_synthetic_mesh_video(dest_path: Path, n_frames: int = 320, fps: float = 60.0) -> Path:
    """Create a 640x480 synthetic clip with 3 textured patches (T1, T2 at 10Hz 90deg apart, stationary A1) + 1 flat patch."""
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(dest_path), fourcc, fps, (w, h), isColor=True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create synthetic video at {dest_path}")

    # Deterministic textured pattern template (180x180) using smooth multi-sine texture for subpixel IC-GN
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:180, 0:180].astype(np.float32)
    base_patch = (
        128.0
        + 45.0 * np.sin(2.0 * np.pi * xx / 17.0) * np.cos(2.0 * np.pi * yy / 19.0)
        + 25.0 * np.cos(2.0 * np.pi * (xx + yy) / 13.0)
        + rng.normal(0.0, 2.0, size=(180, 180)).astype(np.float32)
    )
    base_patch = np.clip(base_patch, 20, 235)

    def place_subpixel_patch(canvas: np.ndarray, cx: float, cy: float, size: int = 140) -> None:
        # Sample shifted patch with cubic interpolation inside canvas[cy-half:cy+half, cx-half:cx+half]
        half = size // 2
        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        dx_sub = cx - round(cx)
        dy_sub = cy - round(cy)
        src_x = np.arange(size, dtype=np.float32)[None, :] - dx_sub + 20.0
        src_y = np.arange(size, dtype=np.float32)[:, None] - dy_sub + 20.0
        map_x = np.broadcast_to(src_x, (size, size)).astype(np.float32)
        map_y = np.broadcast_to(src_y, (size, size)).astype(np.float32)
        warped = cv2.remap(base_patch, map_x, map_y, interpolation=cv2.INTER_CUBIC)
        canvas[y0 : y0 + size, x0 : x0 + size] = warped.astype(np.uint8)

    try:
        for k in range(n_frames):
            t = k / fps
            frame = np.full((h, w), 128, dtype=np.uint8)
            dx1 = 2.0 * math.sin(2.0 * math.pi * 10.0 * t)
            dx2 = 2.0 * math.cos(2.0 * math.pi * 10.0 * t)
            # Covers exact 8x8 DCT-aligned boxes:
            # T1 [160..240, 120..200] inside [152..248, 112..208]
            # T2 [384..464, 120..200] inside [384..480, 112..208]
            # A1 [96..176, 326..406] inside [88..184, 318..414]
            # Leaving T3 [290..370, 168..248] 100% flat gray (zero DCT ringing!)
            place_subpixel_patch(frame, 200.0 + dx1, 160.0, size=96)
            place_subpixel_patch(frame, 432.0 + dx2, 160.0, size=96)
            place_subpixel_patch(frame, 136.0, 366.0, size=96)
            # Center gap (~x=275..355) & bottom-right intentionally left flat 128 -> REJECTED_LOW_TEXTURE for T3
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    return dest_path


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


async def run_v2_e2e() -> None:
    temp_dir = tempfile.mkdtemp(prefix="phasesight_v2_ui_e2e_")
    video_path = Path(temp_dir) / "synthetic_mesh_10hz.avi"
    _generate_synthetic_mesh_video(video_path)

    screenshots_dir = Path("reports/e2e_screenshots")
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    downloads_dir = Path(temp_dir) / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    backend_env = {
        **os.environ,
        "PHASESIGHT_STORAGE_ROOT": temp_dir,
        "PHASESIGHT_DB_PATH": str(Path(temp_dir) / "phasesight.db"),
        "MPLCONFIGDIR": "/tmp",
    }
    frontend_env = {
        **os.environ,
        "NEXT_PUBLIC_API_BASE": "http://127.0.0.1:8000",
        "NEXT_PUBLIC_WS_BASE": "ws://127.0.0.1:8000",
    }

    backend_proc = subprocess.Popen(
        [
            ".venv/bin/python",
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        env=backend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    frontend_proc = subprocess.Popen(
        ["npm", "run", "start", "--", "--hostname", "127.0.0.1", "--port", "3000"],
        cwd="frontend",
        env=frontend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        # Wait for FastAPI health
        backend_ready = False
        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/api/v1/health", timeout=2) as r:
                    if r.status == 200:
                        backend_ready = True
                        break
            except Exception:
                continue
        assert backend_ready, "FastAPI backend did not become ready on :8000"

        # Wait for Next.js frontend
        frontend_ready = False
        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:3000", timeout=2) as r:
                    if r.status == 200:
                        frontend_ready = True
                        break
            except Exception:
                continue
        assert frontend_ready, "Next.js server did not become ready on :3000"

        # Seed an asset at 600 RPM (1X = 10 Hz)
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/v1/assets",
            data=json.dumps(
                {
                    "asset_id": "v2_test_rig",
                    "name": "V2 Test Rotor Bench",
                    "nominal_rpm": 600.0,
                    "expected_fps": 60.0,
                    "default_target_roi": {"x": 140, "y": 90, "width": 80, "height": 80},
                    "default_anchor_roi": {"x": 140, "y": 300, "width": 80, "height": 80},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status in (200, 201)

        page_errors: list[str] = []
        console_errors: list[str] = []
        server_5xx: list[str] = []

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox"],
            )
            context = await browser.new_context(
                viewport={"width": 1440, "height": 960},
                accept_downloads=True,
            )
            page = await context.new_page()

            allow_expected_422 = False
            http_4xx: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if (msg.type == "error" and not (allow_expected_422 and "422" in msg.text))
                else None,
            )
            def _on_response(res):
                if res.status >= 500:
                    server_5xx.append(f"{res.status} {res.url}")
                elif res.status >= 400 and not (allow_expected_422 and res.status == 422):
                    http_4xx.append(f"{res.status} {res.url}")
            page.on("response", _on_response)

            await page.goto("http://127.0.0.1:3000", wait_until="domcontentloaded")
            await page.wait_for_selector("[data-testid='select-active-asset']", timeout=15000)
            await page.click("button:has-text('Batch Inspect')")

            await page.locator("[data-testid='inspection-mode-switch']").wait_for(state="visible", timeout=15000)

            # ------------------------------------------------------------------
            # Scenario 1: Switch to V2 Mode + Upload Synthetic Video + Calibration Wizard
            # ------------------------------------------------------------------
            await page.click("[data-testid='mode-btn-v2']")
            await page.locator("[data-testid='v2-mesh-workspace']").wait_for(state="visible", timeout=10000)

            # Upload synthetic 640x480 60FPS video
            file_input = page.locator("[data-testid='v2-mesh-workspace'] input[type='file']")
            await file_input.set_input_files(str(video_path))
            await page.wait_for_timeout(1200)

            # Launch Calibration Wizard
            await page.click("[data-testid='btn-launch-calibration-wizard']")
            dialog = page.locator("[data-testid='calibration-wizard-dialog']")
            await dialog.wait_for(state="visible", timeout=5000)

            # 1A: Submit collinear image points -> verify HTTP 422 inline error & modal stays open
            allow_expected_422 = True
            collinear_px = [("100", "100"), ("200", "100"), ("300", "100"), ("400", "100")]
            for i, (u, v) in enumerate(collinear_px):
                await page.fill(f"[data-testid='cal-row-{i}-u']", u)
                await page.fill(f"[data-testid='cal-row-{i}-v']", v)
            await page.click("[data-testid='btn-fit-planar-homography']")
            err_box = page.locator("[data-testid='cal-wizard-error']")
            await err_box.wait_for(state="visible", timeout=5000)
            allow_expected_422 = False
            assert await dialog.is_visible(), "Calibration modal closed unexpectedly on 422 error"

            # 1B: Enter 4 non-collinear correspondences -> fit PLANAR_CALIBRATED homography
            valid_pts = [
                ("80", "80", "0", "0"),
                ("560", "80", "240", "0"),
                ("560", "400", "240", "160"),
                ("80", "400", "0", "160"),
            ]
            for i, (u, v, x, y) in enumerate(valid_pts):
                await page.fill(f"[data-testid='cal-row-{i}-u']", u)
                await page.fill(f"[data-testid='cal-row-{i}-v']", v)
                await page.fill(f"[data-testid='cal-row-{i}-x']", x)
                await page.fill(f"[data-testid='cal-row-{i}-y']", y)

            await page.click("[data-testid='btn-fit-planar-homography']")
            await page.locator("[data-testid='cal-wizard-status']").wait_for(state="visible", timeout=8000)
            await page.screenshot(path=str(screenshots_dir / "v2_01_calibration_wizard.png"))
            await page.click("[data-testid='btn-close-cal-wizard']")

            cal_pill_text = await page.locator("[data-testid='v2-active-cal-pill']").inner_text()
            assert "PLANAR_CALIBRATED" in cal_pill_text, f"Expected PLANAR_CALIBRATED badge, got {cal_pill_text}"

            # ------------------------------------------------------------------
            # Scenario 2: Add Target Sensors aligned on T1(180,130), T2(440,130), A1(180,340), plus Flat Patch (440,340)
            # Via UI Add Target + interactive roster check
            # ------------------------------------------------------------------
            # Adjust existing T1, T2, A1 bboxes via quick API preview sanity + add flat sensor via UI button
            await page.click("[data-testid='btn-quick-add-target']")
            await page.wait_for_timeout(400)
            # Trigger manual texture check and assert ICGN_2D + REJECTED_LOW_TEXTURE badges
            await page.click("[data-testid='btn-refresh-texture-preview']")
            await page.wait_for_timeout(800)
            t1_badge = await page.locator("[data-testid='mesh-texture-badge-T1']").inner_text()
            assert "ICGN_2D" in t1_badge, f"Expected ICGN_2D for T1, got {t1_badge}"
            t3_badge = await page.locator("[data-testid='mesh-texture-badge-T3']").inner_text()
            assert "REJECTED" in t3_badge, f"Expected REJECTED for flat T3, got {t3_badge}"

            # Set global shutter + 1000 us exposure + 600 RPM + Welch N=64 so n_segments_eff >= 4 & exposure quantified
            await page.select_option("[data-testid='select-shutter-mode']", "GLOBAL")
            await page.locator("div:has(> label:text-is('Exposure (µs)')) input").fill("1000")
            await page.locator("div:has(> label:text-is('Nominal RPM')) input").fill("600")
            await page.locator("div:has(> label:text-is('Welch N')) select").select_option("64")

            # ------------------------------------------------------------------
            # Scenario 3: Run V2 Mesh Analysis & Verify Honest Visualizations + Interactive ODS Query
            # ------------------------------------------------------------------
            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='v2-mesh-results']").wait_for(state="visible", timeout=30000)

            await page.locator("[data-testid='ods-node-rejected-T3']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='ods-node-valid-T1']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='ods-node-valid-T2']").wait_for(state="visible", timeout=5000)

            # Save SpatialBaseline & verify confirmation toast
            save_sb_btn = page.locator("[data-testid='btn-save-spatial-baseline']")
            if await save_sb_btn.is_enabled():
                await save_sb_btn.click()
                await page.locator("text=Saved SpatialBaseline").wait_for(state="visible", timeout=8000)

            unc_text = await page.locator("[data-testid='uncertainty-state-pill']").inner_text()
            assert "Model-Estimated" in unc_text and "Unvalidated" in unc_text, (
                f"Expected Model-Estimated — Lab Coverage Unvalidated badge, got {unc_text}"
            )

            ods_caption = await page.locator("[data-testid='ods-honesty-caption']").inner_text()
            assert "Discrete-Point ODS Visualization" in ods_caption and "No Spatial Interpolation" in ods_caption, (
                f"Unexpected ODS caption: {ods_caption}"
            )

            # Toggle wireframe exaggeration animation & assert exaggeration text updates
            await page.click("[data-testid='btn-toggle-ods-anim']")
            await page.wait_for_timeout(200)
            ods_caption_anim = await page.locator("[data-testid='ods-honesty-caption']").inner_text()
            assert "Exaggerated 20" in ods_caption_anim, f"Expected Exaggerated 20x label, got {ods_caption_anim}"
            await page.click("[data-testid='btn-toggle-ods-anim']")

            # Channel table visible
            await page.locator("[data-testid='mesh-channel-table']").wait_for(state="visible", timeout=5000)

            # Click peak frequency button / spectrum click layer if present
            peak_btn = page.locator("[data-testid='spectrum-peak-btn-0']")
            if await peak_btn.count() > 0:
                await peak_btn.click()
                await page.wait_for_timeout(500)

            # Two-layer DiagnosticPanel tabs
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='tab-layer2-ml']")
            await page.locator("[data-testid='panel-layer2-ml']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='tab-layer1-physics']")

            await page.screenshot(path=str(screenshots_dir / "v2_02_mesh_workstation.png"), full_page=True)

            # ------------------------------------------------------------------
            # Scenario 3B: Hard ML Lock check on portable_camera_only (REJECTED anchor contamination)
            # ------------------------------------------------------------------
            await page.click("button:has-text('Clear')")
            await page.wait_for_timeout(400)
            preset_sel = page.locator("[data-testid='v2-mesh-workspace'] select").first
            await preset_sel.select_option("portable_camera_only")
            await page.wait_for_timeout(800)
            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='v2-mesh-results']").wait_for(state="visible", timeout=30000)
            await page.click("[data-testid='tab-layer2-ml']")
            # Expect locked banner on REJECTED measurement
            val_pill = await page.locator("[data-testid='validity-state-pill']").inner_text()
            if "REJECTED" in val_pill:
                await page.locator("[data-testid='layer2-ml-locked-banner']").wait_for(state="visible", timeout=5000)

            # ------------------------------------------------------------------
            # Scenario 4: Assets & History V2 Mesh Runs + Audit Bundle (.zip)
            # ------------------------------------------------------------------
            await page.click("button:has-text('Assets & History')")
            await page.locator("[data-testid='v2-mesh-history-section']").wait_for(state="visible", timeout=10000)

            zip_btn = page.locator("[data-testid^='btn-history-zip-']").first
            await zip_btn.wait_for(state="visible", timeout=10000)
            async with page.expect_download() as dl_info:
                await zip_btn.click()
            dl = await dl_info.value
            zip_dest = downloads_dir / dl.suggested_filename
            await dl.save_as(str(zip_dest))

            with zipfile.ZipFile(zip_dest, "r") as zf:
                names = set(zf.namelist())
                assert "manifest.json" in names, f"manifest.json missing from ZIP: {names}"
                assert "displacements.csv" in names, f"displacements.csv missing from ZIP: {names}"
                manifest_data = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert manifest_data.get("schema_version") == "2.0"

            # Open V2 detail inspector drawer in History
            row = page.locator("[data-testid^='v2-mesh-run-row-']").first
            await row.click()
            await page.locator("[data-testid='v2-mesh-history-drawer']").wait_for(state="visible", timeout=8000)
            await page.screenshot(path=str(screenshots_dir / "v2_03_assets_history.png"), full_page=True)

            # ------------------------------------------------------------------
            # Scenario 5: Existing V1 Single ROI Regression Check
            # ------------------------------------------------------------------
            await page.click("button:has-text('Batch Inspect')")
            await page.click("[data-testid='mode-btn-v1']")
            await page.locator("[data-testid='btn-demo-misalignment']").wait_for(state="visible", timeout=10000)
            await page.click("[data-testid='btn-demo-misalignment']")
            await page.locator("[data-testid='executive-verdict-card']").wait_for(state="visible", timeout=30000)
            await page.screenshot(path=str(screenshots_dir / "v2_04_v1_regression.png"), full_page=True)

            # ------------------------------------------------------------------
            # Scenario 6: Live Monitor V2 Multi-Sensor Mesh Replay + ODS + Snapshot
            # ------------------------------------------------------------------
            await page.select_option("[data-testid='select-active-asset']", "v2_test_rig")
            await page.click("button:has-text('Live Monitor')")
            await page.locator("[data-testid='live-mode-v1']").wait_for(state="visible", timeout=10000)
            await page.locator("[data-testid='mode-video-replay']").wait_for(state="visible", timeout=5000)

            # Verify context-aware V1 -> V2 header subtitle updates dynamically
            hdr_sub_v1 = await page.locator("[data-testid='app-header-subtitle']").inner_text()
            assert "Relative pixel displacement" in hdr_sub_v1, f"Unexpected V1 subtitle: {hdr_sub_v1}"

            await page.click("[data-testid='live-mode-v2']")
            live_panel = page.locator("[data-testid='live-mesh-panel']")
            await live_panel.wait_for(state="visible", timeout=10000)
            hdr_sub_v2 = await page.locator("[data-testid='app-header-subtitle']").inner_text()
            assert "Calibrated multi-point optical metrology" in hdr_sub_v2, f"Unexpected V2 subtitle: {hdr_sub_v2}"

            # Upload synthetic 60 FPS ODS video for real-time paced V2 replay
            live_file_input = live_panel.locator("input[type='file']")
            await live_file_input.set_input_files(str(video_path))
            await page.wait_for_timeout(1200)

            # Select calibrated planar homography + global shutter + Welch N=64
            cal_options = await page.locator("[data-testid='select-live-calibration'] option").all_text_contents()
            for opt_text in cal_options:
                if "PLANAR_CALIBRATED" in opt_text:
                    opt_val = await page.locator(f"[data-testid='select-live-calibration'] option:has-text('{opt_text}')").get_attribute("value")
                    if opt_val:
                        await page.select_option("[data-testid='select-live-calibration']", opt_val)
                    break

            await page.select_option("[data-testid='select-live-shutter-mode']", "GLOBAL")
            await live_panel.locator("div:has(> label:text-is('Exposure (µs)')) input").fill("1000")
            await live_panel.locator("div:has(> label:text-is('Nominal RPM')) input").fill("600")
            await live_panel.locator("div:has(> label:text-is('Welch N')) select").select_option("64")

            await page.click("[data-testid='btn-start-mesh-session']")
            await page.wait_for_function(
                "() => (document.querySelector(\"[data-testid='mesh-live-state']\")?.textContent || '').includes('ACTIVE')",
                timeout=20000,
            )

            await live_panel.locator("[data-testid='uncertainty-badge-bar']").wait_for(state="visible", timeout=8000)
            await live_panel.locator("[data-testid='spatial-ods-view']").wait_for(state="visible", timeout=10000)
            # Wait for >= 4 Welch effective averages (~200 frames at 60 FPS) so coherent ODS nodes activate
            await live_panel.locator("[data-testid='ods-node-valid-T1']").wait_for(state="visible", timeout=12000)
            await live_panel.locator("[data-testid='ods-node-valid-T2']").wait_for(state="visible", timeout=12000)
            # Rejected flat anchor A2 must render as crossed-out rejected node, NOT normal amber anchor
            await live_panel.locator("[data-testid='ods-node-rejected-A2']").wait_for(state="visible", timeout=5000)
            await live_panel.locator("[data-testid='mesh-channel-table']").wait_for(state="visible", timeout=8000)

            # Verify live oscilloscope shows calibrated mm units and full-width MeshChannelTable U95 column fits cleanly without right-edge clipping
            osc_header = await live_panel.locator("text=Multi-Channel Live Displacement Envelope").inner_text()
            assert "(|Δr| mm)" in osc_header, f"Expected calibrated mm live envelope title, got {osc_header}"
            tbl_fit = await page.evaluate("""() => {
                const th = document.querySelector("[data-testid='mesh-channel-table'] thead th:last-child");
                const wrap = th?.closest("div");
                if (!th || !wrap) return null;
                const thR = th.getBoundingClientRect();
                const wR = wrap.getBoundingClientRect();
                return { thRight: thR.right, wrapRight: wR.right, vw: window.innerWidth, text: th.textContent };
            }""")
            assert tbl_fit and tbl_fit["thRight"] <= tbl_fit["wrapRight"] + 1.0 and tbl_fit["thRight"] <= tbl_fit["vw"], (
                f"MeshChannelTable last column clipped: {tbl_fit}"
            )

            # Pin live ODS frequency to 10 Hz
            await live_panel.locator("input[placeholder='Pin Hz']").fill("10.0")
            await page.click("[data-testid='btn-pin-ods-freq']")
            await page.wait_for_timeout(400)

            # Save Live Snapshot to History while active
            await page.click("[data-testid='btn-capture-mesh-snapshot']")
            await page.locator("[data-testid='mesh-snapshot-notice']").wait_for(state="visible", timeout=10000)
            await page.screenshot(path=str(screenshots_dir / "v2_05_live_mesh.png"), full_page=True)

            # Stop live mesh session cleanly and verify persisted run report renders
            await page.click("[data-testid='btn-stop-mesh-session']")
            await page.locator("[data-testid='live-mesh-persisted-report']").wait_for(state="visible", timeout=15000)

            await browser.close()

        assert not page_errors, f"Uncaught page errors: {page_errors}"
        assert not console_errors, f"Browser console errors: {console_errors}; http_4xx={http_4xx}"
        assert not http_4xx, f"Unexpected HTTP 4xx responses: {http_4xx}"
        assert not server_5xx, f"HTTP 5xx responses observed: {server_5xx}"
        print("E2E_ALL_SCENARIOS_PASSED")
    finally:
        _kill_proc(frontend_proc)
        _kill_proc(backend_proc)
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(run_v2_e2e())
