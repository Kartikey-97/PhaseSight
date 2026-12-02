#!/usr/bin/env python3
"""Targeted Playwright E2E Verification for Phase 3 DiagnosticPanel & Model Card <dialog>.

Starts isolated FastAPI (port 8000) + Next.js (port 3000) servers against temp storage,
provisions an asset + 3 healthy baselines, verifies Batch Inspect auto-diagnostics,
Assets & History Run Inspector screening, Live Monitor active screening, native <dialog>
Model Card Escape/backdrop dismissal, and captures:
  - reports/e2e_screenshots/08_diagnostic_panel_batch.png
  - reports/e2e_screenshots/09_model_card_modal.png
Asserts 0 uncaught page errors, 0 console errors, and 0 HTTP 5xx responses.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request

from playwright.async_api import async_playwright


async def run_diagnostic_e2e() -> None:
    temp_dir = tempfile.mkdtemp(prefix="phasesight_diag_e2e_")
    screenshots_dir = Path("reports/e2e_screenshots")
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    backend_env = {
        **os.environ,
        "PHASESIGHT_STORAGE_ROOT": temp_dir,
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
    )
    frontend_proc = subprocess.Popen(
        ["npm", "run", "start", "--", "--hostname", "127.0.0.1", "--port", "3000"],
        cwd="frontend",
        env=frontend_env,
    )

    try:
        for _ in range(30):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/api/v1/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue

        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen("http://127.0.0.1:3000", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                continue

        # Seed demo asset calibrated at 510 RPM (8.5 Hz) + 3 healthy portable_baseline runs
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/v1/assets",
            data=json.dumps({
                "asset_id": "demo_bench",
                "name": "Demo Bench Unit",
                "nominal_rpm": 510.0,
                "expected_fps": 60.0,
                "default_target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
                "default_anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status in (200, 201)

        cal_ids = []
        for _ in range(3):
            r_req = urllib.request.Request(
                "http://127.0.0.1:8000/api/v1/runs/analyze",
                data=json.dumps({
                    "preset_id": "portable_baseline",
                    "target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
                    "anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
                    "asset_id": "demo_bench",
                    "nperseg": 256,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r_req, timeout=30) as r:
                cal_ids.append(json.loads(r.read().decode())["run_id"])

        bsl_req = urllib.request.Request(
            "http://127.0.0.1:8000/api/v1/baselines/build",
            data=json.dumps({
                "asset_id": "demo_bench",
                "run_ids": cal_ids,
                "require_valid_axes": ["x"],
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bsl_req, timeout=10) as r:
            assert r.status in (200, 201)

        page_errors: list[str] = []
        console_errors: list[str] = []
        http_500_errors: list[str] = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox"],
            )
            context = await browser.new_context(viewport={"width": 1440, "height": 900})
            page = await context.new_page()

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda resp: http_500_errors.append(f"{resp.request.method} {resp.url} -> {resp.status}")
                if resp.status >= 500
                else None,
            )

            await page.goto("http://127.0.0.1:3000", wait_until="domcontentloaded")
            await page.wait_for_selector('[data-testid="select-active-asset"]', timeout=15000)
            await page.wait_for_function(
                "() => Array.from(document.querySelector('[data-testid=\"select-active-asset\"]').options).some(o => o.value === 'demo_bench')",
                timeout=10000,
            )
            await page.select_option('[data-testid="select-active-asset"]', "demo_bench")

            # 1. Batch Inspect -> DiagnosticPanel + Screenshots 08 & 09
            print("=== [1/3] Batch Inspect DiagnosticPanel & Model Card <dialog> ===")
            await page.click('button:has-text("Batch Inspect")')
            await page.wait_for_selector('[data-testid="batch-select-preset"]', timeout=8000)
            await page.select_option('[data-testid="batch-select-asset"]', "demo_bench")
            await page.select_option('[data-testid="batch-select-preset"]', "portable_changed")
            await page.wait_for_selector('img[alt="Preview Frame 0"]', timeout=8000)
            await asyncio.sleep(0.3)

            await page.click('button:has-text("Run Offline Inspection Analysis")')
            await page.wait_for_selector('[data-testid="diagnostic-panel"]', timeout=20000)
            await page.wait_for_selector('[data-testid="diagnostic-status-badge"]:has-text("CANDIDATE MECHANISMS")', timeout=15000)
            await asyncio.sleep(0.4)

            diag_text = await page.inner_text('[data-testid="diagnostic-panel"]')
            assert "LOCAL AI DIAGNOSTICS" in diag_text
            assert "RBF-SVM" in diag_text
            assert "Δ1X (Shaft)" in diag_text and "Δ2X (Alignment)" in diag_text
            assert "Shaft Misalignment" in diag_text
            assert "SECTION C · RECOMMENDED PHYSICAL INSPECTION" in diag_text
            print("  Batch DiagnosticPanel assertions passed (CANDIDATE MECHANISMS -> Shaft Misalignment).")

            await page.locator('[data-testid="diagnostic-panel"]').scroll_into_view_if_needed()
            await asyncio.sleep(0.3)
            shot8 = str(screenshots_dir / "08_diagnostic_panel_batch.png")
            await page.screenshot(path=shot8, full_page=False)
            print(f"  Saved screenshot: {shot8}")

            # Open native <dialog> Model Card & Benchmarks modal
            await page.locator('[data-testid="btn-open-model-card"]').click()
            await page.wait_for_selector("dialog[open]", timeout=5000)
            await page.wait_for_selector('dialog[open]:has-text("0.999")', timeout=5000)
            await asyncio.sleep(0.3)

            modal_txt = await page.inner_text("dialog[open]")
            assert "0.999" in modal_txt and "1.000" in modal_txt and "30.0%" in modal_txt and "2.6%" in modal_txt
            shot9 = str(screenshots_dir / "09_model_card_modal.png")
            await page.screenshot(path=shot9, full_page=False)
            print(f"  Saved screenshot: {shot9}")

            # Verify Escape closes <dialog>
            await page.keyboard.press("Escape")
            await page.wait_for_function("() => !document.querySelector('dialog[open]')", timeout=5000)
            print("  Verified native <dialog> closes cleanly via Escape key.")

            # Verify backdrop click closes <dialog>
            await page.locator('[data-testid="btn-open-model-card"]').click()
            await page.wait_for_selector("dialog[open]", timeout=5000)
            await page.mouse.click(8, 8)
            await page.wait_for_function("() => !document.querySelector('dialog[open]')", timeout=5000)
            print("  Verified native <dialog> closes cleanly via backdrop click.")

            # 2. Assets & History Run Inspector -> Run AI Mechanism Screening
            print("=== [2/3] Assets & History Run Inspector Screening ===")
            await page.click('button:has-text("Assets & History")')
            await page.wait_for_selector('[data-testid="run-row"]', timeout=8000)
            await page.locator('[data-testid="run-row"]').first.click()
            await page.wait_for_selector('[data-testid="btn-run-diagnostics"]', timeout=8000)
            await page.locator('[data-testid="btn-run-diagnostics"]').click()
            await page.wait_for_selector('[data-testid="diagnostic-status-badge"]:has-text("CANDIDATE MECHANISMS")', timeout=10000)
            print("  Verified Assets & History Run Inspector DiagnosticPanel.")

            # 3. Live Monitor active session -> Live DiagnosticPanel + SessionReportModal
            print("=== [3/3] Live Monitor Active Screening & SessionReportModal ===")
            await page.click('button:has-text("Live Monitor")')
            await page.wait_for_selector('[data-testid="mode-video-replay"]', timeout=8000)
            await page.locator('[data-testid="mode-video-replay"]').click()
            await page.select_option('[data-testid="select-video-preset"]', "portable_changed")
            await page.wait_for_selector('img[alt="Preview Frame 0"]', timeout=8000)
            await page.locator('[data-testid="btn-start-session"]').click()
            await page.wait_for_selector('[data-testid="diagnostic-status-badge"]:has-text("CANDIDATE MECHANISMS")', timeout=25000)
            print("  Verified Live Monitor real-time DiagnosticPanel -> CANDIDATE MECHANISMS.")

            await page.locator('[data-testid="btn-stop-session"]').click()
            await page.wait_for_selector('h2:has-text("INSPECTION RUN REPORT")', timeout=10000)
            report_text = await page.inner_text('div:has-text("INSPECTION RUN REPORT")')
            assert "LOCAL AI DIAGNOSTICS" in report_text
            await page.click('button:has-text("Close Report")')
            print("  Verified SessionReportModal embeds DiagnosticPanel summary.")

            await browser.close()

        assert len(page_errors) == 0, f"Uncaught page errors: {page_errors}"
        assert len(console_errors) == 0, f"Console errors: {console_errors}"
        assert len(http_500_errors) == 0, f"HTTP 5xx errors: {http_500_errors}"
        print("\nPHASE 3 PLAYWRIGHT E2E VERIFICATION PASSED WITH 0 PAGE/CONSOLE/HTTP ERRORS!")

    finally:
        for proc in (backend_proc, frontend_proc):
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(run_diagnostic_e2e())
