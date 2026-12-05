"""M1 8 GB streaming throughput, latency, and peak RSS benchmark for VirtualSensorMeshTracker.

Reports both:
  1. Pure in-memory tracking throughput (FPS, mean/p95/p99 ms, Peak RSS).
  2. Real end-to-end 1080p MP4 decode + grayscale conversion + streaming tracking.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.virtual_sensors import VirtualSensorMeshTracker, VirtualSensorSpec  # noqa: E402


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _build_grid_specs(
    m_sensors: int,
    subset_size: int,
    width: int = 1920,
    height: int = 1080,
) -> list[VirtualSensorSpec]:
    cols = max(1, int(math.ceil(math.sqrt(m_sensors * (width / height)))))
    rows = max(1, int(math.ceil(m_sensors / cols)))
    margin_x = 80
    margin_y = 60
    step_x = (
        max(subset_size + 8, (width - 2 * margin_x - subset_size) // max(1, cols - 1))
        if cols > 1
        else 0
    )
    step_y = (
        max(subset_size + 8, (height - 2 * margin_y - subset_size) // max(1, rows - 1))
        if rows > 1
        else 0
    )

    specs: list[VirtualSensorSpec] = []
    for idx in range(m_sensors):
        r = idx // cols
        c = idx % cols
        x0 = min(width - subset_size - 16, margin_x + c * step_x)
        y0 = min(height - subset_size - 16, margin_y + r * step_y)
        specs.append(
            VirtualSensorSpec(
                sensor_id=f"s_{idx:02d}",
                label=f"Sensor {idx}",
                role="TARGET",
                asset_id="bench_1080p",
                bbox_xywh=(int(x0), int(y0), int(subset_size), int(subset_size)),
                ref_center_px=(x0 + subset_size / 2.0, y0 + subset_size / 2.0),
                tracker_algo="ICGN_2D",
            )
        )
    return specs


def _generate_1080p_mp4(dest_path: Path, total_frames: int, width: int = 1920, height: int = 1080) -> Path:
    """Write a real encoded 1080p MP4 clip for end-to-end VideoCapture decode+track benchmarking."""
    rng = np.random.default_rng(42)
    base_u8 = rng.normal(127.0, 48.0, (height, width)).astype(np.float32)
    base_u8 = cv2.GaussianBlur(base_u8, (0, 0), 1.0)
    f0 = np.clip(base_u8, 10.0, 245.0).astype(np.uint8)
    fa = cv2.warpAffine(
        f0,
        np.float32([[1.0, 0.0, 0.35], [0.0, 1.0, -0.20]]),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    fb = cv2.warpAffine(
        f0,
        np.float32([[1.0, 0.0, -0.35], [0.0, 1.0, 0.25]]),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    bgr0 = cv2.cvtColor(f0, cv2.COLOR_GRAY2BGR)
    bgra = cv2.cvtColor(fa, cv2.COLOR_GRAY2BGR)
    bgrb = cv2.cvtColor(fb, cv2.COLOR_GRAY2BGR)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest_path), fourcc, 60.0, (width, height), isColor=True)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter at {dest_path}")
    try:
        writer.write(bgr0)
        for idx in range(1, total_frames):
            writer.write(bgra if idx % 2 == 0 else bgrb)
    finally:
        writer.release()
    return dest_path


def run_single_config(
    m_sensors: int,
    subset_size: int,
    *,
    warmup_frames: int = 15,
    timed_frames: int = 120,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, float | int | str]:
    """Benchmark pure in-memory streaming tracking (one isolated configuration)."""
    rng = np.random.default_rng(42)
    base_u8 = rng.normal(127.0, 48.0, (height, width)).astype(np.float32)
    base_u8 = cv2.GaussianBlur(base_u8, (0, 0), 1.0)
    frame0_f32 = np.clip(base_u8, 10.0, 245.0).astype(np.float32)

    frame_a = cv2.warpAffine(
        frame0_f32,
        np.float32([[1.0, 0.0, 0.35], [0.0, 1.0, -0.20]]),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    frame_b = cv2.warpAffine(
        frame0_f32,
        np.float32([[1.0, 0.0, -0.35], [0.0, 1.0, 0.25]]),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )

    specs = _build_grid_specs(m_sensors, subset_size, width=width, height=height)
    mesh = VirtualSensorMeshTracker(
        frame0_f32,
        specs,
        auto_expand_subset=False,
        record_history=True,
    )
    del frame0_f32, base_u8

    for w_idx in range(warmup_frames):
        mesh.process_frame(frame_a if (w_idx % 2 == 0) else frame_b, w_idx / 60.0)

    latencies_ms: list[float] = []
    for k in range(timed_frames):
        cur = frame_a if (k % 2 == 0) else frame_b
        ts = (warmup_frames + k) / 60.0
        t0 = time.perf_counter()
        res = mesh.process_frame(cur, ts)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        if not res[0][3]:
            raise RuntimeError(f"Unexpected invalid frame at k={k} for M={m_sensors}, subset={subset_size}")

    _ = mesh.to_timeseries()
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(np.sum(lat_arr) / 1000.0)
    return {
        "mode": "memory_only",
        "m_sensors": int(m_sensors),
        "subset_size": int(subset_size),
        "fps": round(float(timed_frames / total_s), 2),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }


def run_video_decode_config(
    video_path: Path,
    m_sensors: int,
    subset_size: int,
    *,
    warmup_frames: int = 15,
    timed_frames: int = 120,
) -> dict[str, float | int | str]:
    """Benchmark end-to-end 1080p MP4 VideoCapture decode + grayscale + streaming tracking."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open encoded MP4 benchmark video: {video_path}")

    ok, f0_bgr = cap.read()
    if not ok or f0_bgr is None:
        cap.release()
        raise RuntimeError(f"Failed reading frame 0 from {video_path}")
    h, w = f0_bgr.shape[:2]
    f0_gray = cv2.cvtColor(f0_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    specs = _build_grid_specs(m_sensors, subset_size, width=w, height=h)
    mesh = VirtualSensorMeshTracker(
        f0_gray,
        specs,
        auto_expand_subset=False,
        record_history=True,
    )
    del f0_bgr, f0_gray

    latencies_ms: list[float] = []
    try:
        for w_idx in range(warmup_frames):
            ok_w, fw_bgr = cap.read()
            if not ok_w or fw_bgr is None:
                break
            fw_gray = cv2.cvtColor(fw_bgr, cv2.COLOR_BGR2GRAY)
            mesh.process_frame(fw_gray, (w_idx + 1) / 60.0)

        for k in range(timed_frames):
            t0 = time.perf_counter()
            ok_k, fk_bgr = cap.read()
            if not ok_k or fk_bgr is None:
                break
            fk_gray = cv2.cvtColor(fk_bgr, cv2.COLOR_BGR2GRAY)
            mesh.process_frame(fk_gray, (warmup_frames + k + 1) / 60.0)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
    finally:
        cap.release()

    _ = mesh.to_timeseries()
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(np.sum(lat_arr) / 1000.0) if lat_arr.size > 0 else 1.0
    n_done = int(lat_arr.size)
    return {
        "mode": "video_decode_1080p",
        "m_sensors": int(m_sensors),
        "subset_size": int(subset_size),
        "frames_timed": n_done,
        "fps": round(float(n_done / total_s), 2),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }


def _print_table(title: str, rows: list[dict[str, float | int | str]]) -> None:
    print(f"\n### {title}")
    print("| M | Subset | FPS | Mean (ms) | p95 (ms) | p99 (ms) | Peak RSS (MB) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['m_sensors']} | {r['subset_size']}x{r['subset_size']} | "
            f"{float(r['fps']):.2f} | {float(r['mean_ms']):.3f} | {float(r['p95_ms']):.3f} | "
            f"{float(r['p99_ms']):.3f} | {float(r['peak_rss_mb']):.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VirtualSensorMeshTracker on 1080p frames")
    parser.add_argument("--single-m", type=int, default=None)
    parser.add_argument("--single-subset", type=int, default=None)
    parser.add_argument("--mode", choices=("memory", "video_decode"), default="memory")
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--timed-frames", type=int, default=120)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / "reports" / "v2_benchmark" / "m1_hardware_profile.json",
    )
    parser.add_argument("--memory-only-suite", action="store_true")
    args = parser.parse_args()

    if args.single_m is not None and args.single_subset is not None:
        if args.mode == "video_decode":
            if args.video_path is None:
                raise SystemExit("--video-path required when --mode=video_decode")
            row = run_video_decode_config(
                args.video_path,
                args.single_m,
                args.single_subset,
                timed_frames=args.timed_frames,
            )
        else:
            row = run_single_config(
                args.single_m,
                args.single_subset,
                timed_frames=args.timed_frames,
            )
        print(json.dumps(row))
        return

    script_path = Path(__file__).resolve()
    mem_rows: list[dict[str, float | int | str]] = []
    vid_rows: list[dict[str, float | int | str]] = []

    for subset in (31, 45):
        for m_val in (4, 8, 16, 32, 64):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--mode",
                    "memory",
                    "--single-m",
                    str(m_val),
                    "--single-subset",
                    str(subset),
                    "--timed-frames",
                    str(args.timed_frames),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            mem_rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    _print_table("1. Pure In-Memory Tracking Throughput (1080p float32)", mem_rows)

    if not args.memory_only_suite:
        with tempfile.TemporaryDirectory(prefix="m1_1080p_bench_") as tmp_dir:
            mp4_path = _generate_1080p_mp4(
                Path(tmp_dir) / "bench_1080p.mp4",
                total_frames=1 + 15 + args.timed_frames + 2,
            )
            for subset in (31, 45):
                for m_val in (4, 8, 16, 32, 64):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(script_path),
                            "--mode",
                            "video_decode",
                            "--video-path",
                            str(mp4_path),
                            "--single-m",
                            str(m_val),
                            "--single-subset",
                            str(subset),
                            "--timed-frames",
                            str(args.timed_frames),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    vid_rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
        _print_table("2. End-to-End 1080p MP4 Decode + Streaming Tracking", vid_rows)

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "timed_frames": args.timed_frames,
        "memory_only": mem_rows,
        "video_decode_1080p": vid_rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
