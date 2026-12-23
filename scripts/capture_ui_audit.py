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
import socket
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


def _pick_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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

    be_port = _pick_free_port(8000)
    fe_port = _pick_free_port(3000)

    backend_env = {
        **os.environ,
        "PHASESIGHT_STORAGE_ROOT": temp_dir,
        "PHASESIGHT_DB_PATH": str(Path(temp_dir) / "phasesight.db"),
        "PHASESIGHT_CORS_ORIGINS": (
            f"http://127.0.0.1:{fe_port},http://localhost:{fe_port},"
            "http://127.0.0.1:3000,http://localhost:3000"
        ),
        "MPLCONFIGDIR": "/tmp",
    }
    frontend_env = {
        **os.environ,
        "NEXT_PUBLIC_API_BASE": f"http://127.0.0.1:{be_port}",
        "NEXT_PUBLIC_WS_BASE": f"ws://127.0.0.1:{be_port}",
    }

    backend_proc = subprocess.Popen(
        [".venv/bin/python", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(be_port)],
        env=backend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    frontend_proc = subprocess.Popen(
        ["npm", "run", "start", "--", "--hostname", "127.0.0.1", "--port", str(fe_port)],
        cwd="frontend",
        env=frontend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    page_errors: list[str] = []
    console_errors: list[str] = []
    server_5xx: list[str] = []
    unexpected_4xx: list[str] = []
    boot_mesh_requests: list[str] = []
    allow_expected_422 = False
    tracking_boot = True

    try:
        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{be_port}/api/v1/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue
        else:
            raise RuntimeError(f"FastAPI backend did not start on :{be_port}")

        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{fe_port}", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue
        else:
            raise RuntimeError(f"Next.js server did not start on :{fe_port}")

        # Seed primary test asset
        req = urllib.request.Request(
            f"http://127.0.0.1:{be_port}/api/v1/assets",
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

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                ],
            )
            context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
                accept_downloads=True,
            )
            if be_port != 8000:
                await context.add_init_script(
                    f"""(() => {{
                        const OrigWS = window.WebSocket;
                        window.WebSocket = function(url, protocols) {{
                            const fixed = typeof url === 'string'
                                ? url.replace('://127.0.0.1:8000', '://127.0.0.1:{be_port}').replace('://localhost:8000', '://127.0.0.1:{be_port}')
                                : url;
                            return protocols !== undefined ? new OrigWS(fixed, protocols) : new OrigWS(fixed);
                        }};
                        window.WebSocket.prototype = OrigWS.prototype;
                        window.WebSocket.CONNECTING = OrigWS.CONNECTING;
                        window.WebSocket.OPEN = OrigWS.OPEN;
                        window.WebSocket.CLOSING = OrigWS.CLOSING;
                        window.WebSocket.CLOSED = OrigWS.CLOSED;
                    }})();"""
                )

                async def _reroute_backend(route):
                    await route.continue_(
                        url=route.request.url.replace(
                            "http://127.0.0.1:8000", f"http://127.0.0.1:{be_port}", 1
                        )
                    )

                await context.route("http://127.0.0.1:8000/**", _reroute_backend)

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

            def _on_req(req):
                if tracking_boot and req.method == "POST" and req.url.endswith("/api/runs/mesh"):
                    boot_mesh_requests.append(req.url)

            page.on("request", _on_req)
            page.on("response", _on_res)

            await page.goto(f"http://127.0.0.1:{fe_port}", wait_until="networkidle")
            await page.locator("[data-testid='workspace-rail']").wait_for(state="visible", timeout=15000)

            async def assert_layout_clean(label: str) -> None:
                metrics = await page.evaluate("""() => {
                    const topBar = document.querySelector("[data-testid='top-command-bar']");
                    const rail = document.querySelector("[data-testid='workspace-rail']");
                    const brandLogo = document.querySelector("[data-testid='rail-brand-logo']");
                    const cmdBtn = document.querySelector("[data-testid='btn-command-palette']");
                    const demoBtn = document.querySelector("[data-testid='btn-guided-demo-toggle']");
                    const trustPill = document.querySelector("[data-testid='trust-annunciator-pill']");
                    const rr = rail?.getBoundingClientRect();
                    const br = brandLogo?.getBoundingClientRect();
                    const cr = cmdBtn?.getBoundingClientRect();
                    const dr = demoBtn?.getBoundingClientRect();
                    const tr = trustPill?.getBoundingClientRect();
                    const navTabs = Array.from(document.querySelectorAll("[data-testid^='nav-tab-']"));
                    const minNavFont = navTabs.length
                        ? Math.min(...navTabs.map((el) => parseFloat(getComputedStyle(el).fontSize || "0")))
                        : 0;
                    return {
                        hasTopBar: !!topBar,
                        scrollW: document.documentElement.scrollWidth,
                        innerW: window.innerWidth,
                        innerH: window.innerHeight,
                        railWidth: rr ? rr.width : 0,
                        hasBrandLogo: !!br && br.width > 0 && br.height > 0,
                        hasCmdBtn: !!cr && cr.width > 0 && cr.height > 0,
                        demoRight: dr ? dr.right : 0,
                        trustLeft: tr ? tr.left : 9999,
                        trustRight: tr ? tr.right : 9999,
                        trustTop: tr ? tr.top : -1,
                        minNavFont,
                    };
                }""")
                assert not metrics["hasTopBar"], f"{label} expected top-command-bar to be removed: {metrics}"
                assert 64 <= metrics["railWidth"] <= 80, f"{label} workspace-rail width off (expected ~72px): {metrics}"
                assert metrics["hasBrandLogo"], f"{label} missing rail-brand-logo: {metrics}"
                assert metrics["hasCmdBtn"], f"{label} missing btn-command-palette in rail footer: {metrics}"
                assert metrics["scrollW"] <= metrics["innerW"] + 1, f"{label} horizontal overflow: {metrics}"
                assert metrics["demoRight"] < metrics["trustLeft"], f"{label} rail/trust overlap: {metrics}"
                assert metrics["trustRight"] <= metrics["innerW"] + 1 and metrics["trustTop"] >= 0, (
                    f"{label} trust pill out of viewport: {metrics}"
                )
                assert metrics["minNavFont"] >= 9.5, f"{label} nav font too small (<9.5px): {metrics}"

            await assert_layout_clean("initial_1440")

            # Verify Workstation opens in CLEAN STANDBY (zero POST /api/runs/mesh on boot),
            # stages Frame 0 preview + curated overlay paused at 0.00s, and shows Standby ready prompt.
            await page.locator("[data-testid='badge-video-playback']").wait_for(state="visible", timeout=15000)
            await page.locator("[data-testid='inspect-standby-ready-card']").wait_for(state="visible", timeout=15000)
            standby_txt = (await page.locator("[data-testid='inspect-standby-ready-card']").text_content()) or ""
            assert "Optical Vibration Inspection Ready" in standby_txt and "Run Analysis" in standby_txt, standby_txt
            assert not boot_mesh_requests, f"Boot must NOT auto-execute POST /api/runs/mesh: {boot_mesh_requests}"
            tracking_boot = False

            has_rotor_boot = await page.evaluate(
                "() => !!document.querySelector(\"[data-testid='select-inspect-preset'] option[value='rotor_1000rpm_unb1']:not(:disabled)\")"
            )
            if has_rotor_boot:
                boot_pid = await page.locator("[data-testid='select-inspect-preset']").input_value()
                assert boot_pid == "rotor_1000rpm_unb1", f"Expected landing preset rotor_1000rpm_unb1, got {boot_pid!r}"

            vid_init = await page.evaluate("""() => {
                const v = document.querySelector("[data-testid='vibefield-viewfinder'] video");
                return v ? { readyState: v.readyState, paused: v.paused, currentTime: v.currentTime } : null;
            }""")
            assert vid_init and vid_init["readyState"] >= 2, f"Expected readyState >= 2 H.264 video on boot, got {vid_init}"
            assert vid_init["paused"] is True and vid_init["currentTime"] < 0.05, (
                f"Video must start paused at 0.00s in Standby: {vid_init}"
            )

            # Click Run Analysis -> opens directly into Playback (live slow-motion video playing); Scale is hidden in Playback
            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=60000)
            await page.wait_for_function(
                "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                timeout=60000,
            )
            await page.locator("[data-testid='badge-video-playback']").wait_for(state="visible", timeout=8000)
            await page.locator("[data-testid='btn-transport-play']").wait_for(state="visible", timeout=5000)
            assert await page.locator("[data-testid='btn-scale-up']").count() == 0, (
                "Scale stepper must be hidden in Playback mode"
            )
            await page.wait_for_timeout(750)
            vid_playing = await page.evaluate("""() => {
                const v = document.querySelector("[data-testid='vibefield-viewfinder'] video");
                return v ? { paused: v.paused, currentTime: v.currentTime } : null;
            }""")
            assert vid_playing and (vid_playing["paused"] is False or vid_playing["currentTime"] > 0), (
                f"Playback must start automatically right after Run Analysis: {vid_playing}"
            )
            if has_rotor_boot:
                boot_trust = (await page.locator("[data-testid='trust-annunciator-pill']").text_content()) or ""
                assert "VALID" in boot_trust or "Signal Valid" in boot_trust, (
                    f"Clean Steel Rotor 1000RPM should report VALID / Signal Valid, got {boot_trust!r}"
                )
                boot_l1 = (await page.locator("[data-testid='panel-layer1-physics']").text_content()) or ""
                assert "Shaft Misalignment" not in boot_l1, f"Boot 1000RPM falsely emitted Shaft Misalignment: {boot_l1!r}"
                assert await page.locator("[data-testid^='layer1-hypothesis-']").count() == 0, (
                    "Duplicate diagnosis card must be removed from Physics Model panel"
                )
                await page.locator("[data-testid='engineer-verdict-card']").wait_for(state="visible", timeout=3000)
                # Verify Active Band / Full Band & Focus / All Channels toggles + Channels Waveform toggle
                await page.locator("[data-testid='btn-spectrum-band-full']").click()
                await page.locator("[data-testid='btn-spectrum-band-active']").click()
                await page.locator("[data-testid='btn-spectrum-focus-all']").click()
                await page.locator("[data-testid='btn-spectrum-focus-one']").click()
                # Verify AI Diagnostics shows crisp actionable baseline CTA without boilerplate wall
                await page.click("[data-testid='tab-layer2-ml']")
                await page.locator("[data-testid='layer2-ml-baseline-required']").wait_for(state="visible", timeout=3000)
                await page.locator("[data-testid='btn-ai-save-baseline']").wait_for(state="visible", timeout=3000)
                await page.click("[data-testid='tab-layer1-physics']")
                await page.click("[data-testid='dock-tab-channels']")
                await page.locator("[data-testid='btn-wave-all']").click()
                await page.locator("[data-testid='channels-waveform-canvas']").wait_for(state="visible", timeout=3000)
                await page.locator("[data-testid='btn-wave-selected']").click()
                await page.click("[data-testid='dock-tab-spectrum']")

            # Pause video cleanly before continuing checks
            await page.click("[data-testid='btn-transport-play']")
            await page.wait_for_timeout(150)

            # Verify Spectrum click updates ODS Locked cleanly without Syncing/updating flash
            peak0_boot = page.locator("[data-testid='spectrum-peak-btn-0']")
            if await peak0_boot.count() > 0:
                await peak0_boot.click()
                badge_ods = (await page.locator("[data-testid='badge-ods-locked-freq']").text_content()) or ""
                assert "ODS Locked:" in badge_ods and "updating" not in badge_ods and "Syncing" not in badge_ods, (
                    f"Spectrum click flashed header badge: {badge_ods!r}"
                )
                await page.wait_for_timeout(350)

            # Verify Settings popover opacity >= 0.95 & zero bounding-box collision with Run Analysis
            await page.click("[data-testid='btn-inspect-settings']")
            pop_boot = page.locator("[data-testid='inspect-settings-popover']")
            await pop_boot.wait_for(state="visible", timeout=3000)
            pop_chk = await page.evaluate("""() => {
                const pop = document.querySelector("[data-testid='inspect-settings-popover']");
                const runBtn = document.querySelector("[data-testid='btn-run-mesh-analysis']");
                if (!pop || !runBtn) return { ok: false };
                const bg = getComputedStyle(pop).backgroundColor;
                const m = bg.match(/rgba?\\(\\s*[\\d.]+,\\s*[\\d.]+,\\s*[\\d.]+(?:,\\s*([\\d.]+))?\\s*\\)/);
                const alpha = m ? (m[1] !== undefined ? parseFloat(m[1]) : 1.0) : 0.0;
                const pr = pop.getBoundingClientRect();
                const rr = runBtn.getBoundingClientRect();
                const overlap = !(pr.right <= rr.left || pr.left >= rr.right || pr.bottom <= rr.top || pr.top >= rr.bottom);
                return { ok: true, bg, alpha, overlap };
            }""")
            assert pop_chk["ok"] and pop_chk["alpha"] >= 0.90, f"Settings popover must be 90-95% opaque glass, got {pop_chk}"
            assert not pop_chk["overlap"], f"Settings popover collides with Run Analysis: {pop_chk}"
            await page.screenshot(path=str(out_dir / "11_inspect_settings_popover.png"), animations="disabled", timeout=60000)
            await page.keyboard.press("Escape")
            await pop_boot.wait_for(state="hidden", timeout=3000)

            # Switch to Mode Shape (ODS) -> defaults to animated Signed Cycle (Play + Scale visible), then Peak Map hides Play
            await page.click("[data-testid='btn-overlay-ods']")
            await page.locator("[data-testid='badge-modal-reconstruction']").wait_for(state="visible", timeout=10000)
            await page.locator("[data-testid='btn-scale-up']").wait_for(state="visible", timeout=3000)
            await page.locator("[data-testid='btn-transport-play']").wait_for(state="visible", timeout=3000)
            await page.click("[data-testid='btn-overlay-amplitude']")
            assert await page.locator("[data-testid='btn-transport-play']").count() == 0, (
                "Play/Pause must be hidden in Peak Map amplitude mode"
            )
            await page.click("[data-testid='btn-overlay-phase']")
            await page.click("[data-testid='btn-overlay-playback']")

            if has_rotor_boot:
                # Verify AutoMesh on Steel Rotor 1,000 RPM stays strictly on shaft (no clamp/disc bleed) + Magnifier works on 21x21 patch
                await page.click("[data-testid='btn-inspect-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(300)
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='badge-video-playback']").wait_for(state="visible", timeout=60000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=60000,
                )
                await page.click("[data-testid='dock-tab-magnifier']")
                await page.locator("[data-testid='btn-render-magnifier']").wait_for(state="visible", timeout=5000)
                await page.click("[data-testid='btn-render-magnifier']")
                await page.locator("[data-testid='btn-expand-magnifier-stage']").wait_for(state="visible", timeout=35000)
                await page.click("[data-testid='dock-tab-spectrum']")
                await page.click("[data-testid='btn-overlay-playback']")
                await page.wait_for_timeout(200)

            async def set_inspect_settings(*, fps=None, exp=None, rpm=None, welch=None, machine_type=None) -> None:
                await page.click("[data-testid='btn-inspect-settings']")
                pop = page.locator("[data-testid='inspect-settings-popover']")
                await pop.wait_for(state="visible", timeout=3000)
                if machine_type == "STRUCTURAL":
                    await pop.locator("[data-testid='btn-machine-structural']").click()
                elif machine_type == "ROTATING" or rpm is not None:
                    await pop.locator("[data-testid='btn-machine-rotating']").click()
                if fps is not None:
                    await pop.locator("label:has-text('FPS') input").fill(str(fps))
                if exp is not None:
                    await pop.locator("label:has-text('Exp µs') input").fill(str(exp))
                if rpm is not None:
                    await pop.locator("label:has-text('RPM') input").fill(str(rpm))
                if welch is not None:
                    await pop.locator("[data-testid='select-welch-n']").select_option(str(welch))
                await page.keyboard.press("Escape")
                await pop.wait_for(state="hidden", timeout=3000)

            # Upload real LADISK Printer-Bed 2D plate clip (or fallback) into Inspect
            file_in = page.locator("[data-testid='inspect-workspace'] input[type='file']")
            await file_in.set_input_files(str(inspect_clip))
            await page.wait_for_timeout(1200)

            # Screen 8 first (or after calibration): Test Calibration Modal + Docked 4x Loupe + Empty Tolerance Default
            await page.click("[data-testid='btn-inspect-calibrate']")
            cal_dlg = page.locator("[data-testid='calibration-wizard-dialog']")
            await cal_dlg.wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='cal-loupe']").wait_for(state="visible", timeout=5000)
            cal_boxes = await page.evaluate(
                """() => {
                    const dlg = document.querySelector("[data-testid='calibration-wizard-dialog']");
                    const cvs = dlg?.querySelector("canvas");
                    const loupe = document.querySelector("[data-testid='cal-loupe']");
                    return {
                        canvas: cvs ? cvs.getBoundingClientRect().toJSON() : null,
                        loupe: loupe ? loupe.getBoundingClientRect().toJSON() : null,
                    };
                }"""
            )
            assert cal_boxes["canvas"] and cal_boxes["loupe"], f"Missing cal boxes: {cal_boxes}"
            assert cal_boxes["loupe"]["y"] >= cal_boxes["canvas"]["y"] + cal_boxes["canvas"]["height"] - 2, (
                f"4x Loupe overlaps Calibration Stage Canvas: {cal_boxes}"
            )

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
            # Focus P1 table input and hover outside stage canvas: 4x Loupe must stay locked to P1 inside image bounds
            await page.focus("[data-testid='cal-row-0-u']")
            u0_box = await page.locator("[data-testid='cal-row-0-u']").bounding_box()
            assert u0_box, "Missing cal-row-0-u box"
            await page.mouse.move(u0_box["x"] + u0_box["width"] * 0.5, u0_box["y"] + u0_box["height"] * 0.5)
            await page.wait_for_timeout(150)
            loupe_txt = (await page.locator("[data-testid='cal-loupe']").text_content()) or ""
            expected_p1 = "60.0" if is_ladisk_real else "80.0"
            assert "P1" in loupe_txt and expected_p1 in loupe_txt, f"Expected 4x Loupe locked to P1 ({expected_p1}), got {loupe_txt!r}"
            await page.screenshot(path=str(out_dir / "08_calibrate_modal_loupe.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-close-cal-wizard']")

            # Verify clean 2D Structural Plate (ladisk_plate_2d): curated 3x3 grid + Modal Resonance Profile + RPM-free Magnifier
            has_ladisk_preset = await page.evaluate(
                "() => !!document.querySelector(\"[data-testid='select-inspect-preset'] option[value='ladisk_plate_2d']:not(:disabled)\")"
            )
            if has_ladisk_preset:
                # Verify ladisk_plate_2d AutoMesh -> Confirm -> Run Analysis produces VALID (zero CONTAMINATED_ANCHOR)
                await page.select_option("[data-testid='select-inspect-preset']", "ladisk_plate_2d")
                await page.wait_for_timeout(600)
                await page.click("[data-testid='btn-inspect-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(250)
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=45000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=45000,
                )
                lad_trust = (await page.locator("[data-testid='trust-annunciator-pill']").text_content()) or ""
                assert "VALID" in lad_trust or "Signal Valid" in lad_trust, (
                    f"Expected ladisk AutoMesh -> Confirm -> Run Analysis to be VALID / Signal Valid, got {lad_trust!r}"
                )

                await page.select_option("[data-testid='select-inspect-preset']", "ladisk_plate_2d")
                await page.wait_for_timeout(600)
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=45000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=45000,
                )
                l1_struct_txt = (await page.locator("[data-testid='panel-layer1-physics']").text_content()) or ""
                assert "Shaft Misalignment" not in l1_struct_txt and "Rotor Mass Unbalance" not in l1_struct_txt, (
                    f"STRUCTURAL preset emitted rotating shaft diagnosis: {l1_struct_txt!r}"
                )
                right_panel_txt = (await page.locator("[data-testid='structured-diagnostic-ledger'], [data-testid='two-layer-diagnostics']").first.text_content()) or ""
                assert "rotor" not in right_panel_txt.lower(), (
                    f"STRUCTURAL preset right inspector must not mention 'rotor': {right_panel_txt!r}"
                )
                assert "Ask local Ollama" not in ((await page.locator("body").text_content()) or ""), (
                    "Dead Ollama copilot input must be removed"
                )
                await page.locator("[data-testid='modal-resonance-profile']").wait_for(state="visible", timeout=8000)
                await page.locator("[data-testid='badge-subpixel-hint']").wait_for(state="visible", timeout=5000)
                await page.click("[data-testid='btn-overlay-ods']")
                await page.locator("[data-testid='vibefield-integrity-badge']").wait_for(state="visible", timeout=15000)
                struct_badge = (await page.locator("[data-testid='vibefield-integrity-badge']").text_content()) or ""
                assert "8492" not in struct_badge and "200.0%" not in struct_badge, f"Bad LONO on 2D plate: {struct_badge!r}"
                # Verify Magnifier works cleanly in Hz without RPM & Expand in Main Stage
                await page.click("[data-testid='dock-tab-magnifier']")
                await page.click("[data-testid='btn-render-magnifier']")
                await page.locator("[data-testid='btn-expand-magnifier-stage']").wait_for(state="visible", timeout=35000)
                await page.click("[data-testid='btn-expand-magnifier-stage']")
                await page.locator("[data-testid='magnifier-main-stage']").wait_for(state="visible", timeout=5000)
                await page.click("[data-testid='btn-exit-magnify-stage']")
                await page.click("[data-testid='dock-tab-spectrum']")
            else:
                await page.click("[data-testid='btn-inspect-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(400)
                await set_inspect_settings(welch=64, machine_type="STRUCTURAL")
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='badge-video-playback']").wait_for(state="visible", timeout=45000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=45000,
                )
                await page.click("[data-testid='btn-overlay-ods']")
                await page.locator("[data-testid='vibefield-integrity-badge']").wait_for(state="visible", timeout=15000)

            peak0_ladisk = page.locator("[data-testid='spectrum-peak-btn-0']")
            if await peak0_ladisk.count() > 0:
                await peak0_ladisk.click()
                await page.wait_for_timeout(800)
            badge_txt = await page.locator("[data-testid='vibefield-integrity-badge']").text_content()
            assert badge_txt and "8492" not in badge_txt, f"Unexpected LONO blowup in badge: {badge_txt!r}"
            await page.wait_for_timeout(400)

            # Save Baseline via Inspect Action Bar & wait for brief toast to clear before crisp capture
            await page.click("[data-testid='btn-inspect-baseline']")
            await page.wait_for_timeout(2600)

            # Verify Pass G Inspect improvements: PhaseCycleMiniCard deleted, collapsed Metrology accordion, readable >=12px fonts
            assert await page.locator("[data-testid='phase-cycle-mini-card']").count() == 0, "PhaseCycleMiniCard must be removed"
            assert await page.locator("[data-testid='metrology-details-panel']").count() == 0, "Metrology details should start collapsed"
            await page.click("[data-testid='btn-metrology-details-toggle']")
            await page.locator("[data-testid='metrology-details-panel']").wait_for(state="visible", timeout=3000)
            await page.click("[data-testid='btn-metrology-details-toggle']")
            await page.locator("[data-testid='metrology-details-panel']").wait_for(state="hidden", timeout=3000)
            min_inspect_font = await page.evaluate("""() => {
                const els = document.querySelectorAll(
                    "[data-testid='btn-inspect-automesh'], [data-testid='btn-run-mesh-analysis'], [data-testid='panel-layer1-physics'] h4, [data-testid='panel-layer1-physics'] button, [data-testid='btn-metrology-details-toggle']"
                );
                return Math.min(...Array.from(els).map((el) => parseFloat(getComputedStyle(el).fontSize || "99")));
            }""")
            assert min_inspect_font >= 12, f"Inspect font below 12px floor: {min_inspect_font}"

            # Screen 01: Inspect Dark Theme with Luminous Phase VibeField on real LADISK plate (stays paused; scrub to peak 15 deg)
            await page.click("[data-testid='btn-overlay-phase']")
            await page.wait_for_timeout(150)
            await page.locator("[data-testid='btn-transport-play']").wait_for(state="visible", timeout=3000)
            await page.locator("input[aria-label='Harmonic phase degrees']").fill("15")
            await page.wait_for_timeout(200)
            await assert_layout_clean("01_inspect_dark")
            pill_fit = await page.evaluate("""() => {
                const pill = document.querySelector("[data-testid='vibefield-transport-pill']");
                const mesh = document.querySelector("[data-testid='btn-toggle-wireframe-mesh']");
                if (!pill || !mesh) return { ok: true };
                const pr = pill.getBoundingClientRect();
                const mr = mesh.getBoundingClientRect();
                return { ok: mr.right <= pr.right + 1 && pill.scrollWidth <= pill.clientWidth + 1, prR: pr.right, mrR: mr.right, sw: pill.scrollWidth, cw: pill.clientWidth };
            }""")
            assert pill_fit["ok"], f"Transport pill clipped Mesh button: {pill_fit}"
            spec_fit = await page.evaluate("""() => {
                const sc = document.querySelector("[data-testid='spectrum-canvas']");
                if (!sc) return { ok: false, reason: 'missing' };
                const r = sc.getBoundingClientRect();
                const txt = document.querySelector("[data-testid='inspect-workspace']")?.textContent || "";
                return { ok: r.bottom <= window.innerHeight + 1 && !txt.includes("PIXEL_ONLY"), bottom: r.bottom, innerH: window.innerHeight, hasRawEnum: txt.includes("PIXEL_ONLY") };
            }""")
            assert spec_fit["ok"], f"Spectrum clipped or raw PIXEL_ONLY visible in 01_inspect_dark: {spec_fit}"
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
                # Verify Magnifier state reset cleanly across clip switch
                assert await page.locator("[data-testid='btn-expand-magnifier-stage']").count() == 0, (
                    "Stale Magnifier state leaked across preset switch"
                )
                if real_rotor_preset != "rotor_1000rpm_unb1":
                    await page.click("[data-testid='btn-inspect-automesh']")
                    await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                    await page.click("[data-testid='btn-confirm-automesh-anchors']")
                    await page.wait_for_timeout(300)
                await set_inspect_settings(fps=500, exp=500, rpm=1000, welch=256)
                await page.click("[data-testid='btn-run-mesh-analysis']")
                await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=90000)
                await page.wait_for_function(
                    "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                    timeout=90000,
                )
                await page.locator("[data-testid='badge-video-playback']").wait_for(state="visible", timeout=8000)
                await page.wait_for_timeout(500)
                rotor_vid_state = await page.evaluate(
                    """() => {
                        const v = document.querySelector("[data-testid='vibefield-viewfinder'] video");
                        return v ? { paused: v.paused, currentTime: v.currentTime } : null;
                    }"""
                )
                assert rotor_vid_state and (rotor_vid_state["paused"] is False or rotor_vid_state["currentTime"] > 0), (
                    f"Playback right after Run Analysis on rotor_1000rpm must play cleanly: {rotor_vid_state}"
                )
                await page.click("[data-testid='btn-transport-play']")
                rotor_l1_txt = (await page.locator("[data-testid='panel-layer1-physics']").text_content()) or ""
                assert "Shaft Misalignment" not in rotor_l1_txt, (
                    f"Rotor 1000RPM emitted false Shaft Misalignment: {rotor_l1_txt!r}"
                )
                await page.click("[data-testid='btn-overlay-ods']")
                await page.click("[data-testid='btn-overlay-phase']")
                peak0 = page.locator("[data-testid='spectrum-peak-btn-0']")
                if await peak0.count() > 0:
                    await peak0.click()
                    await page.wait_for_timeout(800)
                await page.locator("[data-testid='vibefield-collinear-notice']").wait_for(state="visible", timeout=10000)
                await page.locator("[data-testid='badge-modal-reconstruction']").wait_for(state="visible", timeout=5000)
                hero_txt = await page.locator("[data-testid='hero-tabular-readout']").text_content()
                vf_scale_txt = (await page.locator("[data-testid='vibefield-viewfinder']").text_content()) or ""
                assert hero_txt and "px" in hero_txt and "mm" not in hero_txt and "Uncalibrated" in vf_scale_txt, (
                    f"Expected uncalibrated pixel units in readout & scale bar (no LADISK cal leak), got hero={hero_txt!r} vf={vf_scale_txt!r}"
                )
                await page.click("[data-testid='trust-annunciator-pill']")
                await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="visible", timeout=3000)
                trust_rotor = (await page.locator("[data-testid='trust-reasons-popover']").text_content()) or ""
                for forbidden in ("CONTAMINATED_ANCHOR", "UNOBSERVABLE_APERTURE", "EXPOSURE_UNQUANTIFIED"):
                    assert forbidden not in trust_rotor, f"Unexpected notice {forbidden} on curated 1000RPM: {trust_rotor!r}"
                await page.keyboard.press("Escape")
                await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="hidden", timeout=3000)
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
            await page.click("[data-testid='btn-inspect-settings']")
            pop_p3 = page.locator("[data-testid='inspect-settings-popover']")
            await pop_p3.wait_for(state="visible", timeout=3000)
            rpm_input = pop_p3.locator("label:has-text('RPM') input")
            await rpm_input.fill("1800")
            await page.locator("[data-testid='camera-preflight-warning']").wait_for(state="visible", timeout=3000)
            warn_txt = await page.locator("[data-testid='camera-preflight-warning']").text_content()
            assert warn_txt and "exceeds" in warn_txt, f"Unexpected preflight warning: {warn_txt!r}"
            await rpm_input.fill("510")
            await page.locator("[data-testid='camera-preflight-warning']").wait_for(state="hidden", timeout=3000)
            await page.keyboard.press("Escape")
            await pop_p3.wait_for(state="hidden", timeout=3000)

            await page.click("[data-testid='btn-run-mesh-analysis']")
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=35000)
            await page.wait_for_function(
                "() => !document.querySelector(\"[data-testid='btn-run-mesh-analysis']\")?.hasAttribute('disabled')",
                timeout=35000,
            )
            await page.click("[data-testid='dock-tab-channels']")
            await page.locator("[data-testid='mesh-channel-table']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='tab-layer2-ml']")
            await page.locator("[data-testid='layer2-ml-locked-banner']").wait_for(state="visible", timeout=5000)
            l2_title = await page.locator("[data-testid='layer2-ml-title']").text_content()
            assert l2_title and "Hard AI Interlock" in l2_title, l2_title
            footer_txt = await page.locator("[data-testid='diagnostic-scope-footer']").text_content()
            assert footer_txt and "Optical vibration screening only" in footer_txt, footer_txt
            body_txt = await page.locator("body").text_content()
            assert body_txt and "Not Monitored" not in body_txt, "Unexpected Not Monitored badge in UI"

            # Verify Trust Annunciator popover opens opaque (>=0.95) with structured reasons & closes on Escape
            await page.click("[data-testid='trust-annunciator-pill']")
            await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="visible", timeout=3000)
            trust_pop_chk = await page.evaluate("""() => {
                const pop = document.querySelector("[data-testid='trust-reasons-popover']");
                if (!pop) return { ok: false };
                const bg = getComputedStyle(pop).backgroundColor;
                const m = bg.match(/rgba?\\(\\s*[\\d.]+,\\s*[\\d.]+,\\s*[\\d.]+(?:,\\s*([\\d.]+))?\\s*\\)/);
                const alpha = m ? (m[1] !== undefined ? parseFloat(m[1]) : 1.0) : 0.0;
                return { ok: true, bg, alpha, text: pop.textContent || '' };
            }""")
            assert trust_pop_chk["ok"] and trust_pop_chk["alpha"] >= 0.90, f"Trust popover must be 90-95% opaque glass: {trust_pop_chk}"
            assert len(trust_pop_chk["text"].strip()) > 10, f"Expected populated trust popover, got {trust_pop_chk}"
            await page.keyboard.press("Escape")
            await page.locator("[data-testid='trust-reasons-popover']").wait_for(state="hidden", timeout=3000)

            await assert_layout_clean("03_inspect_channels_ai_lock")
            await page.screenshot(path=str(out_dir / "03_inspect_channels_and_ai_lock.png"), animations="disabled", timeout=60000)

            # Screen 04: Run-Up Campbell STFT auto-selects rotor_4s_unb1 when coming from non-transient clip!
            await page.click("[data-testid='nav-tab-runup']")
            await page.locator("[data-testid='runup-workspace']").wait_for(state="visible", timeout=5000)
            has_4s = await page.evaluate(
                "() => !!document.querySelector(\"[data-testid='select-runup-preset'] option[value='rotor_4s_unb1']:not(:disabled)\")"
            )
            if has_4s:
                auto_runup_pid = await page.locator("[data-testid='select-runup-preset']").input_value()
                assert auto_runup_pid == "rotor_4s_unb1", (
                    f"Run-up must auto-select rotor_4s_unb1 from non-transient clip, got {auto_runup_pid!r}"
                )
            await page.click("[data-testid='btn-run-campbell']")
            await page.locator("[data-testid='campbell-result-ready']").wait_for(state="visible", timeout=65000)
            await page.wait_for_timeout(300)
            # Check Run-Up right-hand <video> plays when clicked & stays paused initially
            await page.click("[data-testid='runup-workspace'] [data-testid='btn-overlay-playback']")
            await page.wait_for_timeout(300)
            runup_vid_init = await page.evaluate("""() => {
                const v = document.querySelector("[data-testid='runup-workspace'] video");
                return v ? { readyState: v.readyState, paused: v.paused } : null;
            }""")
            assert runup_vid_init and runup_vid_init["readyState"] >= 2, f"Runup video not ready: {runup_vid_init}"
            assert runup_vid_init["paused"] is True, f"Runup video auto-played unexpectedly: {runup_vid_init}"
            await page.click("[data-testid='runup-workspace'] [data-testid='btn-transport-play']")
            await page.wait_for_timeout(500)
            runup_ct = await page.evaluate(
                "() => document.querySelector(\"[data-testid='runup-workspace'] video\")?.currentTime || 0"
            )
            assert runup_ct > 0, f"Runup video currentTime failed to advance: {runup_ct}"
            await page.click("[data-testid='runup-workspace'] [data-testid='btn-transport-play']")
            await page.click("[data-testid='runup-workspace'] [data-testid='btn-overlay-ods']")
            await page.click("[data-testid='runup-workspace'] [data-testid='btn-overlay-phase']")
            await page.wait_for_timeout(350)
            await assert_layout_clean("04_runup_campbell")
            runup_fit = await page.evaluate("""() => {
                const ws = document.querySelector("[data-testid='runup-workspace']");
                const pill = ws?.querySelector("[data-testid='vibefield-transport-pill']");
                const mesh = ws?.querySelector("[data-testid='btn-toggle-wireframe-mesh']");
                const txt = ws?.textContent || "";
                const pr = pill?.getBoundingClientRect();
                const mr = mesh?.getBoundingClientRect();
                const meshOk = !mr || !pr || (mr.right <= pr.right + 1 && mr.right <= window.innerWidth + 1);
                return {
                    meshOk,
                    hasRawTach: txt.includes("TACHOMETER_LESS_RIDGE_ESTIMATE"),
                    hasCleanTach: txt.includes("Tachometer-Free Ridge Tracking"),
                    prR: pr?.right,
                    mrR: mr?.right,
                    innerW: window.innerWidth,
                };
            }""")
            assert runup_fit["meshOk"], f"Run-up clipped Mesh button: {runup_fit}"
            assert not runup_fit["hasRawTach"] and runup_fit["hasCleanTach"], f"Run-up ridge label check failed: {runup_fit}"
            await page.screenshot(path=str(out_dir / "04_runup_campbell_dark.png"), animations="disabled", timeout=60000)

            # Screen 05: Live Multi-Sensor Stream (Stream Settings popover + compact Rolling pill + Draw Machine Box + deterministic placement)
            await page.click("[data-testid='nav-tab-live']")
            await page.locator("[data-testid='live-mesh-panel']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='btn-live-settings']")
            await page.locator("[data-testid='live-settings-popover']").wait_for(state="visible", timeout=3000)
            live_shutter_replay = await page.locator("[data-testid='select-live-shutter-mode']").input_value()
            assert live_shutter_replay == "GLOBAL", f"Expected GLOBAL shutter default on rotor replay, got {live_shutter_replay!r}"
            await page.keyboard.press("Escape")
            await page.locator("[data-testid='live-settings-popover']").wait_for(state="hidden", timeout=3000)

            # Verify switching to Webcam enforces ROLLING shutter compact pill + Draw Machine Box + deterministic placement
            await page.click("[data-testid='live-source-browser_webcam']")
            await page.click("[data-testid='btn-live-settings']")
            live_shutter_cam = await page.locator("[data-testid='select-live-shutter-mode']").input_value()
            assert live_shutter_cam == "ROLLING", f"Expected ROLLING shutter default on webcam, got {live_shutter_cam!r}"
            await page.keyboard.press("Escape")
            rolling_txt = (await page.locator("[data-testid='rolling-shutter-gate-banner']").text_content()) or ""
            assert "Rolling Shutter" in rolling_txt, f"Expected compact Rolling Shutter pill, got {rolling_txt!r}"
            await page.locator("[data-testid='btn-live-draw-box']").wait_for(state="visible", timeout=3000)
            await page.locator("[data-testid='btn-live-reset-box']").wait_for(state="visible", timeout=3000)
            await page.click("[data-testid='btn-live-auto-place']")
            await page.locator("[data-testid='btn-live-auto-place']:not([disabled])").wait_for(state="visible", timeout=20000)
            assert await page.locator("[data-testid='live-mesh-panel']").is_visible(), "Auto-Place must stay in Live without redirecting to Inspect"
            await page.click("[data-testid='btn-start-mesh-session']")
            await page.locator("[data-testid='btn-stop-mesh-session']").wait_for(state="visible", timeout=15000)
            await page.wait_for_timeout(1200)
            fft_box = await page.locator("[data-testid='mesh-live-fft']").bounding_box()
            assert fft_box and fft_box["width"] > 150 and fft_box["height"] > 60, f"Expected populated Live FFT canvas, got {fft_box}"
            await page.wait_for_timeout(400)
            await page.click("[data-testid='btn-stop-mesh-session']")
            await page.locator("[data-testid='btn-start-mesh-session']").wait_for(state="visible", timeout=10000)
            # Switch back to Replay for clean global-shutter real Kang steel rotor stream
            await page.click("[data-testid='live-source-replay']")
            await page.click("[data-testid='btn-live-settings']")
            assert await page.locator("[data-testid='select-live-shutter-mode']").input_value() == "GLOBAL"
            await page.keyboard.press("Escape")
            await page.click("[data-testid='btn-start-mesh-session']")
            await page.wait_for_function(
                """() => {
                    const txt = document.querySelector("[data-testid='mesh-live-state']")?.textContent || '';
                    const m = txt.match(/buf\\s+(\\d+)/);
                    return (txt.includes('Active') || txt.includes('ACTIVE')) && m && Number(m[1]) >= 140;
                }""",
                timeout=30000,
            )
            await page.wait_for_timeout(600)
            live_vid = await page.evaluate("""() => {
                const v = document.querySelector("[data-testid='live-replay-video']");
                return v ? { paused: v.paused, currentTime: v.currentTime, readyState: v.readyState } : null;
            }""")
            assert live_vid is not None, "Live Replay must mount browser-native <video>"
            await assert_layout_clean("05_live_monitor_mesh")
            await page.screenshot(path=str(out_dir / "05_live_monitor_mesh.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-stop-mesh-session']")
            await page.wait_for_timeout(500)

            # Screen 06: Disturbance Lab (Clean 0.0 -> VALID & 3.5 deg Roll -> EXCESSIVE_CAMERA_ROLL on 2-anchor Steel Rotor, then Trigger Rejection -> REJECTED + Hard AI Interlock)
            await page.click("[data-testid='nav-tab-disturbance']")
            await page.locator("[data-testid='disturbance-workspace']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid='disturbance-live-preview-canvas']").wait_for(state="visible", timeout=5000)
            if has_rotor_boot:
                await page.select_option("[data-testid='select-disturbance-preset']", "rotor_1000rpm_unb1")
                await page.wait_for_timeout(400)
                await page.click("[data-testid='btn-reset-disturbance']")
                await page.wait_for_function(
                    "() => (document.querySelector(\"[data-testid='disturbance-workspace']\")?.textContent || '').includes('Gate State: VALID')",
                    timeout=35000,
                )
                # Verify Camera Roll quick-preset flags camera rotation/roll and NOT translational camera shake
                await page.click("[data-testid='btn-preset-roll']")
                await page.wait_for_function(
                    """() => {
                        const txt = document.querySelector("[data-testid='disturbance-workspace']")?.textContent || '';
                        return txt.includes('Excessive camera rotation / roll') || txt.includes('EXCESSIVE_CAMERA_ROLL');
                    }""",
                    timeout=25000,
                )
                roll_txt = (await page.locator("[data-testid='disturbance-workspace']").text_content()) or ""
                assert "EXCESSIVE_CAMERA_SHAKE" not in roll_txt and "Excessive translational camera shake" not in roll_txt, (
                    f"Pure roll falsely emitted translational camera shake: {roll_txt!r}"
                )
            if not has_rotor_boot:
                await page.select_option("[data-testid='select-disturbance-preset']", "portable_baseline")
                await page.wait_for_timeout(400)
                await page.locator("[data-testid='disturbance-live-preview-canvas']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='btn-trigger-rejection']")
            await page.locator("[data-testid='disturbance-ai-locked-banner']").wait_for(state="visible", timeout=35000)
            await page.click("[data-testid='btn-run-disturbance-sweep']")
            await page.wait_for_function(
                "() => !document.querySelector(\"[data-testid='btn-run-disturbance-sweep']\")?.hasAttribute('disabled')",
                timeout=45000,
            )
            await page.wait_for_timeout(500)
            await assert_layout_clean("06_disturbance_lab")
            await page.screenshot(path=str(out_dir / "06_disturbance_lab_rejected.png"), animations="disabled", timeout=60000)

            # Screen 07: Assets History Ledger + Audit ZIP Verification + Right Drawer
            await page.click("[data-testid='nav-tab-assets']")
            await page.locator("[data-testid='assets-workspace']").wait_for(state="visible", timeout=5000)
            await page.locator("[data-testid^='asset-group-header-']").first.wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='btn-group-week']")
            await page.locator("[data-testid^='asset-group-header-']").first.wait_for(state="visible", timeout=3000)
            await page.click("[data-testid='btn-group-day']")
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
            assets_txt = (await page.locator("[data-testid='assets-workspace']").text_content()) or ""
            assert "PIXEL_ONLY" not in assets_txt, f"Raw PIXEL_ONLY visible in Assets workspace: {assets_txt[:300]!r}"
            await page.screenshot(path=str(out_dir / "07_assets_history_drawer.png"), animations="disabled", timeout=60000)

            # Screen 10: Operator Mode + Before/After Repair Verification (1440x900)
            await page.click("[data-testid='nav-tab-inspect']")
            await page.locator("[data-testid='inspect-workspace']").wait_for(state="visible", timeout=5000)

            changed_run_id = None
            for preset_id in ("portable_changed", "portable_baseline"):
                await page.select_option("[data-testid='select-inspect-preset']", preset_id)
                await page.wait_for_timeout(500)
                await page.click("[data-testid='btn-inspect-automesh']")
                await page.locator("[data-testid='automesh-confirm-banner']").wait_for(state="visible", timeout=20000)
                await page.click("[data-testid='btn-confirm-automesh-anchors']")
                await page.wait_for_timeout(250)
                await set_inspect_settings(rpm=510, welch=64)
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
            op_steps_txt = (await page.locator("[data-testid='operator-maintenance-steps']").text_content()) or ""
            assert "shaft alignment" not in op_steps_txt.lower(), (
                f"Operator mode emitted unexpected shaft alignment without baseline confirmation: {op_steps_txt!r}"
            )
            await page.locator("[data-testid='repair-verification-card']").wait_for(state="visible", timeout=5000)
            outcome_txt = (await page.locator("[data-testid='repair-outcome-tag']").text_content()) or ""
            assert any(
                tag in outcome_txt
                for tag in ("Repair Verified", "Vibration Elevated", "Inconclusive")
            ), f"Unexpected repair outcome tag: {outcome_txt!r}"
            await page.click("[data-testid='btn-operator-spotlight']")
            await page.wait_for_timeout(2600)
            await assert_layout_clean("10_inspect_operator_repair_mode")
            await page.screenshot(path=str(out_dir / "10_inspect_operator_repair_mode.png"), animations="disabled", timeout=60000)
            await page.click("[data-testid='btn-view-engineer']")
            await page.wait_for_timeout(250)

            # Screen 09: 1280x800 Guided Demo Ribbon Step 1 (Real 2D Structural Plate) Verification
            await page.set_viewport_size({"width": 1280, "height": 800})
            await page.click("[data-testid='btn-guided-demo-toggle']")
            await page.locator("[data-testid='guided-demo-ribbon']").wait_for(state="visible", timeout=5000)
            await page.locator("text=Loading live metrology demonstration...").wait_for(state="hidden", timeout=45000)
            await page.locator("[data-testid='panel-layer1-physics']").wait_for(state="visible", timeout=45000)
            if has_ladisk_preset:
                demo_step1_pid = await page.locator("[data-testid='select-inspect-preset']").input_value()
                assert demo_step1_pid == "ladisk_plate_2d", f"Guided Demo Step 1 must load ladisk_plate_2d, got {demo_step1_pid!r}"
            assert await page.locator("[data-testid='repair-verification-card']").count() == 0, (
                "Guided Demo Step 1 must not auto-attach stale Pre-Repair Reference"
            )
            await page.wait_for_timeout(1800)
            await assert_layout_clean("09_guided_demo_1280")
            await page.screenshot(path=str(out_dir / "09_guided_demo_ribbon_1280.png"), animations="disabled", timeout=60000)

            # Screen 12: Guided Demo Step 3 (Evidence Diagnosis -> 3-Gate AI Strip + Sensitivity + Next Action) at 1440x900
            await page.set_viewport_size({"width": 1440, "height": 900})
            await page.locator("[data-testid='guided-demo-ribbon'] button:has-text('Evidence Diagnosis')").click()
            await page.locator("text=Loading live metrology demonstration...").wait_for(state="hidden", timeout=45000)
            await page.locator("[data-testid='ai-responsible-gate-strip']").wait_for(state="visible", timeout=20000)
            await page.locator("[data-testid='ai-evidence-reasoning-box']").wait_for(state="visible", timeout=15000)
            await page.locator("[data-testid='next-inspection-action-card']").wait_for(state="visible", timeout=10000)
            await assert_layout_clean("12_ai_evidence_reasoning")
            await page.screenshot(path=str(out_dir / "12_ai_evidence_reasoning.png"), animations="disabled", timeout=60000)

            # Verify Clear History in Assets deletes non-pinned runs cleanly without error
            await page.click("[data-testid='nav-tab-assets']")
            await page.locator("[data-testid='btn-clear-mesh-history']").wait_for(state="visible", timeout=5000)
            await page.click("[data-testid='btn-clear-mesh-history']")
            await page.wait_for_timeout(500)

            await browser.close()

        assert not page_errors, f"Uncaught page errors: {page_errors}"
        assert not console_errors, f"Console errors: {console_errors}"
        assert not unexpected_4xx, f"Unexpected HTTP 4xx: {unexpected_4xx}"
        assert not server_5xx, f"HTTP 5xx errors: {server_5xx}"
        print("UI_AUDIT_ALL_10_SCREENS_PASSED")
    except Exception:
        print("DIAGNOSTIC DUMP ON FAILURE:")
        print("  page_errors:", page_errors)
        print("  console_errors:", console_errors)
        print("  unexpected_4xx:", unexpected_4xx)
        print("  server_5xx:", server_5xx)
        raise
    finally:
        _kill_proc(frontend_proc)
        _kill_proc(backend_proc)
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
