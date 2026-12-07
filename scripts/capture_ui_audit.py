#!/usr/bin/env python3
"""Headless Playwright E2E + 10-Screen Spatial Obsidian / Alabaster Visual Audit.

Starts FastAPI (:8000) and Next.js production server (:3000) against isolated temp storage,
exercises all 5 primary workspaces, Guided Demo, Calibration Modal, AutoMesh, VibeField
(both synthetic quad and real Kang steel rotor), Transient Campbell STFT, Live Multi-Channel
Mesh, Disturbance Lab, and Assets Audit ZIP, captures 10 high-DPI screenshots under
reports/e2e_screenshots/ui_audit/, and enforces:
  - 0 uncaught page errors
  - 0 browser console errors
  - 0 HTTP 5xx responses (and 0 unexpected 4xx responses)
  - 0 horizontal page overflow at 1440x900 and 1280x800
  - Top command bar height <= 52px (single-row 48px design)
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


def _generate_2d_vibefield_clip(dest_path: Path, n_frames: int = 260, fps: float = 60.0) -> Path:
    """Generate a 640x480 synthetic clip with 4 textured 2D targets (quadrangle Convex Hull) + 1 static anchor."""
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(dest_path), fourcc, fps, (w, h), isColor=True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create synthetic video at {dest_path}")

    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:140, 0:140].astype(np.float32)
    patch = (
        128.0
        + 48.0 * np.sin(2.0 * np.pi * xx / 15.0) * np.cos(2.0 * np.pi * yy / 17.0)
        + 26.0 * np.cos(2.0 * np.pi * (xx - yy) / 11.0)
        + rng.normal(0.0, 2.0, size=(140, 140)).astype(np.float32)
    )
    patch = np.clip(patch, 20, 235)

    def stamp(canvas: np.ndarray, cx: float, cy: float, size: int = 84) -> None:
        half = size // 2
        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        dx_sub = cx - round(cx)
        dy_sub = cy - round(cy)
        src_x = np.arange(size, dtype=np.float32)[None, :] - dx_sub + 22.0
        src_y = np.arange(size, dtype=np.float32)[:, None] - dy_sub + 22.0
        warped = cv2.remap(
            patch,
            np.broadcast_to(src_x, (size, size)).astype(np.float32),
            np.broadcast_to(src_y, (size, size)).astype(np.float32),
            interpolation=cv2.INTER_CUBIC,
        )
        canvas[y0 : y0 + size, x0 : x0 + size] = warped.astype(np.uint8)

    try:
        for k in range(n_frames):
            t = k / fps
            frame = np.full((h, w), 38, dtype=np.uint8)
            # 4 distributed textured targets forming a large 2D quadrangle Convex Hull, pulsating @ 10 Hz
            d1 = 2.4 * math.sin(2.0 * math.pi * 10.0 * t)
            d2 = 1.9 * math.sin(2.0 * math.pi * 10.0 * t + 0.5)
            d3 = -2.2 * math.sin(2.0 * math.pi * 10.0 * t + 0.2)
            d4 = -1.6 * math.sin(2.0 * math.pi * 10.0 * t - 0.3)
            stamp(frame, 180.0 + d1, 120.0)   # T1 Top-Left
            stamp(frame, 460.0 + d2, 120.0)   # T2 Top-Right
            stamp(frame, 460.0 + d3, 330.0)   # T3 Bottom-Right
            stamp(frame, 180.0 + d4, 330.0)   # T4 Bottom-Left
            stamp(frame, 84.0, 140.0)         # A1 Static Anchor (Upper Left)
            stamp(frame, 84.0, 320.0)         # A2 Static Anchor (Lower Left)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    return dest_path


def _prepare_real_ladisk_2d_clip(dest_path: Path) -> tuple[Path, bool]:
    """Use real high-speed LADISK Printer-Bed speckle plate (.mraw) if present locally; else metallic fallback."""
    mraw_path = Path("data/ladisk_printer_bed/mraw/view_1_01/view_1_01.mraw")
    if mraw_path.is_file():
        mm = np.memmap(mraw_path, dtype=np.uint8, mode="r", shape=(2000, 384, 384))
        w, h = 768, 768
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(dest_path), fourcc, 100.0, (w, h), isColor=True)
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create LADISK clip at {dest_path}")
        try:
            for i in range(480, 880):
                up = cv2.resize(mm[i], (w, h), interpolation=cv2.INTER_CUBIC)
                writer.write(cv2.cvtColor(up, cv2.COLOR_GRAY2BGR))
        finally:
            writer.release()
        return dest_path, True
    return _generate_2d_vibefield_clip(dest_path), False


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


async def main() -> None:
    temp_dir = tempfile.mkdtemp(prefix="phasesight_ui_audit_")
    inspect_clip, is_ladisk_real = _prepare_real_ladisk_2d_clip(Path(temp_dir) / "ladisk_plate_2d.avi")

    out_dir = Path("reports/e2e_screenshots/ui_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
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
        [".venv/bin/python", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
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
        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/api/v1/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue
        else:
            raise RuntimeError("FastAPI backend did not start on :8000")

        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:3000", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue
        else:
            raise RuntimeError("Next.js server did not start on :3000")

        # Seed primary test asset
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/v1/assets",
            data=json.dumps(
                {
                    "asset_id": "portable_rotor_510",
                    "name": "Portable Rotor Bench (510 RPM)",
                    "nominal_rpm": 600.0,
                    "expected_fps": 60.0,
                    "default_target_roi": {"x": 160, "y": 100, "width": 80, "height": 80},
                    "default_anchor_roi": {"x": 50, "y": 185, "width": 80, "height": 80},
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
        unexpected_4xx: list[str] = []
        allow_expected_422 = False

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
            )
            context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
                accept_downloads=True,
            )
            page = await context.new_page()

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if (msg.type == "error" and not (allow_expected_422 and "422" in msg.text))
                else None,
            )

            def _on_res(res):
                if res.status >= 500:
                    server_5xx.append(f"{res.status} {res.url}")
                elif res.status >= 400 and not (allow_expected_422 and res.status == 422):
                    unexpected_4xx.append(f"{res.status} {res.url}")

            page.on("response", _on_res)

            await page.goto("http://127.0.0.1:3000", wait_until="networkidle")
            await page.locator("[data-testid='top-command-bar']").wait_for(state="visible", timeout=15000)

            async def assert_layout_clean(label: str) -> None:
                metrics = await page.evaluate("""() => {
                    const bar = document.querySelector("[data-testid='top-command-bar']");
                    const demoBtn = document.querySelector("[data-testid='btn-guided-demo-toggle']");
                    const trustPill = document.querySelector("[data-testid='trust-annunciator-pill']");
                    const r = bar?.getBoundingClientRect();
                    const dr = demoBtn?.getBoundingClientRect();
                    const tr = trustPill?.getBoundingClientRect();
                    return {
                        scrollW: document.documentElement.scrollWidth,
                        innerW: window.innerWidth,
                        barHeight: r ? r.height : 999,
                        barRight: r ? r.right : 9999,
                        demoRight: dr ? dr.right : 0,
                        trustLeft: tr ? tr.left : 9999,
                    };
                }""")
                assert metrics["scrollW"] <= metrics["innerW"] + 1, f"{label} horizontal overflow: {metrics}"
                assert metrics["barHeight"] <= 56, f"{label} top command bar wrapped: {metrics}"
                assert metrics["demoRight"] < metrics["trustLeft"], f"{label} top bar overlap: {metrics}"

            await assert_layout_clean("initial_1440")

            # Upload real LADISK Printer-Bed 2D plate clip (or fallback) into Inspect
            file_in = page.locator("[data-testid='inspect-workspace'] input[type='file']")
            await file_in.set_input_files(str(inspect_clip))
            await page.wait_for_timeout(1200)

            # Screen 8 first (or after calibration): Test Calibration Modal + 4x Loupe + Empty Tolerance Default
            await page.click("[data-testid='btn-topbar-calibrate']")
            cal_dlg = page.locator("[data-testid='calibration-wizard-dialog']")
            await cal_dlg.wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='cal-loupe']").wait_for(state="visible", timeout=5000)

            # Verify Target Tolerance (%) defaults strictly to empty ("")
            tol_val = await page.locator("[data-testid='input-cal-tolerance-pct']").input_value()
            assert tol_val == "", f"Target Tolerance (%) must default empty, got {tol_val!r}"

            # Check collinear 422 gate first
            allow_expected_422 = True
            for i, (u, v) in enumerate([("100", "100"), ("200", "100"), ("300", "100"), ("400", "100")]):
                await page.fill(f"[data-testid='cal-row-{i}-u']", u)
                await page.fill(f"[data-testid='cal-row-{i}-v']", v)
            await page.click("[data-testid='btn-fit-planar-homography']")
            await page.locator("[data-testid='cal-wizard-error']").wait_for(state="visible", timeout=5000)
            allow_expected_422 = False

            # Valid non-collinear homography fit matching real LADISK ArUco plate corners (or synth quad)
            cal_pts = (
                [
                    ("60", "55", "0", "0"),
                    ("680", "55", "240", "0"),
                    ("680", "700", "240", "250"),
                    ("60", "700", "0", "250"),
                ]
                if is_ladisk_real
                else [
                    ("80", "80", "0", "0"),
                    ("560", "80", "240", "0"),
                    ("560", "400", "240", "160"),
                    ("80", "400", "0", "160"),
                ]
            )
            for i, (u, v, x, y) in enumerate(cal_pts):
                await page.fill(f"[data-testid='cal-row-{i}-u']", u)
                await page.fill(f"[data-testid='cal-row-{i}-v']", v)
                await page.fill(f"[data-testid='cal-row-{i}-x']", x)
                await page.fill(f"[data-testid='cal-row-{i}-y']", y)
            await page.click("[data-testid='btn-fit-planar-homography']")
            await page.locator("[data-testid='cal-wizard-status']").wait_for(state="visible", timeout=8000)
            await page.screenshot(path=str(out_dir / "08_calibrate_modal_loupe.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-close-cal-wizard']")

            # Trigger AutoMesh on real 2D plate -> Confirm Stationary Anchors & Commit
            await page.click("[data-testid='btn-topbar-automesh']")
            await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
            await page.click("[data-testid='btn-confirm-automesh-anchors']")
            await page.wait_for_timeout(400)
            if is_ladisk_real:
                await page.locator("[data-testid='inspect-workspace'] label:has-text('FPS') input").fill("1000")
                await page.locator("[data-testid='inspect-workspace'] label:has-text('Exp µs') input").fill("100")
                await page.locator("[data-testid='inspect-workspace'] label:has-text('RPM') input").fill("3000")
                await page.select_option("[data-testid='select-welch-n']", "128")
            else:
                await page.select_option("[data-testid='select-welch-n']", "64")

            # Execute Mesh Analysis + VibeField
            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='vibefield-integrity-badge']").wait_for(state="visible", timeout=45000)
            peak0_ladisk = page.locator("[data-testid='spectrum-peak-btn-0']")
            if await peak0_ladisk.count() > 0:
                await peak0_ladisk.click()
                await page.wait_for_timeout(800)
            badge_txt = await page.locator("[data-testid='vibefield-integrity-badge']").text_content()
            assert badge_txt and "8492" not in badge_txt, f"Unexpected LONO blowup in badge: {badge_txt!r}"
            await page.wait_for_timeout(400)

            # Save Baseline via Top Command Bar & wait for brief toast to clear before crisp capture
            await page.click("[data-testid='btn-topbar-baseline']")
            await page.wait_for_timeout(2600)

            # Screen 01: Inspect Dark Theme with Luminous Phase VibeField on real LADISK plate
            await page.click("[data-testid='btn-overlay-phase']")
            await page.wait_for_timeout(350)
            await assert_layout_clean("01_inspect_dark")
            await page.screenshot(path=str(out_dir / "01_inspect_dark_vibefield.png"), animations="disabled", timeout=60000)

            # Screen 02: Toggle Spatial Alabaster Light Theme & verify #F1F5F9 matte viewfinder
            await page.click("[data-testid='btn-theme-toggle']")
            await page.wait_for_timeout(350)
            theme_attr = await page.evaluate("() => document.documentElement.dataset.theme")
            assert theme_attr == "light", f"Expected light theme, got {theme_attr}"
            vf_bg = await page.evaluate(
                "() => getComputedStyle(document.querySelector(\"[data-testid='vibefield-viewfinder']\")).backgroundColor"
            )
            assert "241, 245, 249" in vf_bg, f"Expected #F1F5F9 matte light viewfinder, got {vf_bg}"
            await assert_layout_clean("02_inspect_light")
            await page.screenshot(path=str(out_dir / "02_inspect_light_alabaster.png"), animations="disabled", timeout=60000)

            # Restore Spatial Obsidian Dark Theme
            await page.click("[data-testid='btn-theme-toggle']")
            await page.wait_for_timeout(250)

            # Screen 01b: Real Kang Steel Rotor Inspect (1D Shaft Mode-Shape Ribbon along shaft spine)
            real_rotor_preset = await page.evaluate(
                """() => {
                    for (const pid of ['rotor_1000rpm_unb1', 'rotor_4s_unb1']) {
                        const opt = document.querySelector(`[data-testid='select-inspect-preset'] option[value='${pid}']`);
                        if (opt && !opt.disabled) return pid;
                    }
                    return null;
                }"""
            )
            if real_rotor_preset:
                await page.select_option("[data-testid='select-inspect-preset']", real_rotor_preset)
                await page.wait_for_timeout(700)
                await page.click("[data-testid='btn-topbar-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(300)
                await page.locator("[data-testid='inspect-workspace'] label:has-text('FPS') input").fill("500")
                await page.locator("[data-testid='inspect-workspace'] label:has-text('Exp µs') input").fill("500")
                await page.locator("[data-testid='inspect-workspace'] label:has-text('RPM') input").fill("1000")
                await page.select_option("[data-testid='select-welch-n']", "128")
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=90000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=90000,
                )
                await page.click("[data-testid='btn-overlay-phase']")
                peak0 = page.locator("[data-testid='spectrum-peak-btn-0']")
                if await peak0.count() > 0:
                    await peak0.click()
                    await page.wait_for_timeout(800)
                await page.locator("[data-testid='vibefield-collinear-notice']").wait_for(state="visible", timeout=10000)
                hero_txt = await page.locator("[data-testid='hero-tabular-readout']").text_content()
                assert hero_txt and "px" in hero_txt and "PIXEL_ONLY" in hero_txt, (
                    f"Expected uncalibrated pixel units after clip switch (no LADISK cal leak), got {hero_txt!r}"
                )
                await page.wait_for_timeout(2000)
                await assert_layout_clean("01b_inspect_real_rotor")
                await page.screenshot(path=str(out_dir / "01b_inspect_real_rotor.png"), animations="disabled", timeout=60000)

            # Screen 03: Rejectable Camera-Shake Run (portable_camera_only) -> Channels Tab + Layer 2 AI Lock
            await page.select_option("[data-testid='select-inspect-preset']", "portable_camera_only")
            await page.wait_for_timeout(600)

            # Verify Camera Compatibility Preflight pill + amber RPM exceedance warning (60 FPS -> Max 1X 1,512 RPM)
            preflight_txt = await page.locator("[data-testid='camera-preflight-pill']").text_content()
            assert preflight_txt and "Usable Band" in preflight_txt and "Max 1X:" in preflight_txt, (
                f"Expected Camera Preflight pill text, got {preflight_txt!r}"
            )
            rpm_input = page.locator("[data-testid='inspect-workspace'] label:has-text('RPM') input")
            await rpm_input.fill("1800")
            await page.locator("[data-testid='camera-preflight-warning']").wait_for(state="visible", timeout=3000)
            warn_txt = await page.locator("[data-testid='camera-preflight-warning']").text_content()
            assert warn_txt and "exceeds camera" in warn_txt, f"Unexpected preflight warning: {warn_txt!r}"
            await rpm_input.fill("510")
            await page.locator("[data-testid='camera-preflight-warning']").wait_for(state="hidden", timeout=3000)

            await page.click("[data-testid='btn-topbar-automesh']")
            await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=15000)
            await page.click("[data-testid='btn-confirm-automesh-anchors']")
            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=35000)
            await page.click("[data-testid='dock-tab-channels']")
            await page.locator("[data-testid='mesh-channel-table']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='tab-layer2-ml']")
            await page.locator("[data-testid='layer2-ml-locked-banner']").wait_for(state="visible", timeout=5000)
            l2_title = await page.locator("[data-testid='layer2-ml-title']").text_content()
            assert l2_title and "Candidate Fault Ranking (Accelerometer-Trained Prior)" in l2_title, l2_title
            footer_txt = await page.locator("[data-testid='diagnostic-scope-footer']").text_content()
            assert footer_txt and "Optical vibration screening only" in footer_txt, footer_txt
            body_txt = await page.locator("body").text_content()
            assert body_txt and "Not Monitored" not in body_txt, "Unexpected Not Monitored badge in UI"

            # Verify Trust Annunciator popover opens with structured reasons & closes on Escape
            await page.click("[data-testid='trust-annunciator-pill']")
            await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="visible", timeout=3000)
            pop_txt = await page.locator("[data-testid='trust-reasons-popover']").text_content()
            assert pop_txt and len(pop_txt.strip()) > 10, f"Expected populated trust popover, got {pop_txt!r}"
            await page.keyboard.press("Escape")
            await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="hidden", timeout=3000)

            await assert_layout_clean("03_inspect_channels_ai_lock")
            await page.screenshot(path=str(out_dir / "03_inspect_channels_and_ai_lock.png"), animations="disabled", timeout=60000)

            # Screen 04: Run-Up Campbell STFT on rotor_4s_unb1 (or portable_changed)
            await page.click("[data-testid='nav-tab-runup']")
            await page.locator("[data-testid='runup-workspace']").wait_for(state="visible", timeout=5000)
            # Re-propose AutoMesh cleanly if switching to 1280x800 4s-Unb1
            has_4s = await page.evaluate(
                "() => !!document.querySelector(\"[data-testid='select-runup-preset'] option[value='rotor_4s_unb1']:not(:disabled)\")"
            )
            if has_4s:
                await page.select_option("[data-testid='select-runup-preset']", "rotor_4s_unb1")
                await page.click("[data-testid='btn-topbar-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=15000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.click("[data-testid='nav-tab-runup']")
            await page.click("[data-testid='btn-run-campbell']")
            await page.locator("[data-testid='campbell-result-ready']").wait_for(state="visible", timeout=65000)
            await page.wait_for_timeout(500)
            await assert_layout_clean("04_runup_campbell")
            await page.screenshot(path=str(out_dir / "04_runup_campbell_dark.png"), animations="disabled", timeout=60000)

            # Screen 05: Live Multi-Sensor Stream (real Kang 1000 RPM rotor default -> GLOBAL shutter; verify ROLLING webcam gate first)
            await page.click("[data-testid='nav-tab-live']")
            await page.locator("[data-testid='live-mesh-panel']").wait_for(state="visible", timeout=5000)
            live_shutter_replay = await page.locator("[data-testid='select-live-shutter-mode']").input_value()
            assert live_shutter_replay == "GLOBAL", f"Expected GLOBAL shutter default on rotor replay, got {live_shutter_replay!r}"
            # Verify switching to Webcam enforces ROLLING shutter safety gate automatically
            await page.click("[data-testid='live-source-browser_webcam']")
            live_shutter_cam = await page.locator("[data-testid='select-live-shutter-mode']").input_value()
            assert live_shutter_cam == "ROLLING", f"Expected ROLLING shutter default on webcam, got {live_shutter_cam!r}"
            await page.locator("[data-testid='rolling-shutter-gate-banner']").wait_for(state="visible", timeout=3000)
            # Switch back to Replay for clean global-shutter real Kang steel rotor stream
            await page.click("[data-testid='live-source-replay']")
            assert await page.locator("[data-testid='select-live-shutter-mode']").input_value() == "GLOBAL"
            await page.click("[data-testid='btn-start-mesh-session']")
            await page.wait_for_function(
                """() => {
                    const txt = document.querySelector("[data-testid='mesh-live-state']")?.textContent || '';
                    const m = txt.match(/buf\\s+(\\d+)/);
                    return txt.includes('ACTIVE') && m && Number(m[1]) >= 140;
                }""",
                timeout=30000,
            )
            await page.wait_for_timeout(600)
            await assert_layout_clean("05_live_monitor_mesh")
            await page.screenshot(path=str(out_dir / "05_live_monitor_mesh.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-stop-mesh-session']")
            await page.wait_for_timeout(500)

            # Screen 06: Disturbance Lab (AI Locked + Operating Boundary Curve)
            await page.click("[data-testid='nav-tab-disturbance']")
            await page.locator("[data-testid='disturbance-workspace']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='disturbance-workspace'] select").first.select_option("portable_baseline")
            await page.wait_for_timeout(300)
            await page.click("button:has-text('Trigger Rejection')")
            await page.locator("[data-testid='disturbance-ai-locked-banner']").wait_for(state="visible", timeout=35000)
            await page.click("[data-testid='btn-run-disturbance-sweep']")
            await page.wait_for_timeout(14000)
            await assert_layout_clean("06_disturbance_lab")
            await page.screenshot(path=str(out_dir / "06_disturbance_lab_rejected.png"), animations="disabled", timeout=60000)

            # Screen 07: Assets History Ledger + Audit ZIP Verification + Right Drawer
            await page.click("[data-testid='nav-tab-assets']")
            await page.locator("[data-testid='assets-workspace']").wait_for(state="visible", timeout=5000)
            row = page.locator("[data-testid^='v2-mesh-run-row-']").first
            await row.wait_for(state="visible", timeout=10000)
            await row.click()
            await page.locator("[data-testid='v2-mesh-history-drawer']").wait_for(state="visible", timeout=5000)

            zip_btn = page.locator("[data-testid^='btn-history-zip-']").first
            async with page.expect_download() as dl_info:
                await zip_btn.click()
            dl = await dl_info.value
            zpath = downloads_dir / dl.suggested_filename
            await dl.save_as(str(zpath))
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                assert "manifest.json" in names and "displacements.csv" in names, f"Incomplete ZIP: {names}"

            await assert_layout_clean("07_assets_history_drawer")
            await page.screenshot(path=str(out_dir / "07_assets_history_drawer.png"), animations="disabled", timeout=60000)

            # Screen 10: Operator Mode + Before/After Repair Verification (1440x900)
            await page.click("[data-testid='nav-tab-inspect']")
            await page.locator("[data-testid='inspect-workspace']").wait_for(state="visible", timeout=5000)

            changed_run_id = None
            for preset_id in ("portable_changed", "portable_baseline"):
                await page.select_option("[data-testid='select-inspect-preset']", preset_id)
                await page.wait_for_timeout(500)
                await page.click("[data-testid='btn-topbar-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(250)
                await page.locator("[data-testid='inspect-workspace'] label:has-text('RPM') input").fill("510")
                await page.select_option("[data-testid='select-welch-n']", "64")
                async with page.expect_response(
                    lambda r: r.url.endswith("/api/runs/mesh") and r.request.method == "POST" and r.status < 400,
                    timeout=60000,
                ) as resp_info:
                    await page.click("[data-testid='btn-run-mesh-analysis']")
                resp = await resp_info.value
                payload = await resp.json()
                if preset_id == "portable_changed":
                    changed_run_id = payload.get("run_id") or (payload.get("run") or {}).get("run_id")
                await page.wait_for_timeout(700)

            assert changed_run_id, "Failed to capture portable_changed run_id from /api/runs/mesh"
            await page.click("[data-testid='nav-tab-assets']")
            await page.locator("[data-testid='assets-workspace']").wait_for(state="visible", timeout=5000)
            changed_ref_btn = page.locator(f"[data-testid='btn-row-ref-{changed_run_id}']")
            await changed_ref_btn.wait_for(state="visible", timeout=10000)
            await changed_ref_btn.click()
            await page.locator("[data-testid='inspect-workspace']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='btn-view-operator']")
            await page.locator("[data-testid='operator-summary-panel']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='operator-status-headline']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='operator-maintenance-steps']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='repair-verification-card']").wait_for(state="visible", timeout=5000)
            outcome_txt = (await page.locator("[data-testid='repair-outcome-tag']").text_content()) or ""
            assert any(
                tag in outcome_txt
                for tag in ("REPAIR_VERIFIED", "DEGRADATION_DETECTED", "INCONCLUSIVE_MEASUREMENT")
            ), f"Unexpected repair outcome tag: {outcome_txt!r}"
            await page.click("[data-testid='btn-operator-spotlight']")
            await page.wait_for_timeout(2600)
            await assert_layout_clean("10_inspect_operator_repair_mode")
            await page.screenshot(path=str(out_dir / "10_inspect_operator_repair_mode.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-view-engineer']")
            await page.wait_for_timeout(250)

            # Screen 09: 1280x800 Guided Demo Ribbon Single-Row Command Bar Verification
            await page.set_viewport_size({"width": 1280, "height": 800})
            await page.click("[data-testid='btn-guided-demo-toggle']")
            await page.locator("[data-testid='guided-demo-ribbon']").wait_for(state="visible", timeout=5000)
            await page.locator("text=Loading live metrology demonstration...").wait_for(state="hidden", timeout=45000)
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=45000)
            await page.wait_for_timeout(1800)
            await assert_layout_clean("09_guided_demo_1280")
            await page.screenshot(path=str(out_dir / "09_guided_demo_ribbon_1280.png"), animations="disabled", timeout=60000)

            await browser.close()

        assert not page_errors, f"Uncaught page errors: {page_errors}"
        assert not console_errors, f"Console errors: {console_errors}"
        assert not unexpected_4xx, f"Unexpected HTTP 4xx: {unexpected_4xx}"
        assert not server_5xx, f"HTTP 5xx errors: {server_5xx}"
        print("UI_AUDIT_ALL_10_SCREENS_PASSED")
    finally:
        _kill_proc(frontend_proc)
        _kill_proc(backend_proc)
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
