"""M1 8 GB streaming throughput, latency, and peak RSS benchmark for VirtualSensorMeshTracker."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import cv2
import numpy as np

from phasesight.virtual_sensors import VirtualSensorMeshTracker, VirtualSensorSpec


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _build_grid_specs(m_sensors: int, subset_size: int, width: int = 1920, height: int = 1080) -> list[VirtualSensorSpec]:
    cols = max(1, int(math.ceil(math.sqrt(m_sensors * (width / height)))))
    rows = max(1, int(math.ceil(m_sensors / cols)))
    margin_x = 80
    margin_y = 60
    step_x = max(subset_size + 8, (width - 2 * margin_x - subset_size) // max(1, cols - 1)) if cols > 1 else 0
    step_y = max(subset_size + 8, (height - 2 * margin_y - subset_size) // max(1, rows - 1)) if rows > 1 else 0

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


def run_single_config(
    m_sensors: int,
    subset_size: int,
    *,
    warmup_frames: int = 15,
    timed_frames: int = 120,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, float | int]:
    """Benchmark one (M, subset_size) configuration in a clean streaming loop."""
    rng = np.random.default_rng(42)
    base_u8 = rng.normal(127.0, 48.0, (height, width)).astype(np.float32)
    base_u8 = cv2.GaussianBlur(base_u8, (0, 0), 1.0)
    frame0_f32 = np.clip(base_u8, 10.0, 245.0).astype(np.float32)

    # Pre-synthesize 2 small-shift 1080p frames (mimics 1-2 decoded frames in flight)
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
        "m_sensors": int(m_sensors),
        "subset_size": int(subset_size),
        "fps": round(float(timed_frames / total_s), 2),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VirtualSensorMeshTracker on 1080p frames")
    parser.add_argument("--single-m", type=int, default=None)
    parser.add_argument("--single-subset", type=int, default=None)
    parser.add_argument("--timed-frames", type=int, default=120)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.single_m is not None and args.single_subset is not None:
        row = run_single_config(
            args.single_m,
            args.single_subset,
            timed_frames=args.timed_frames,
        )
        print(json.dumps(row))
        return

    rows: list[dict[str, float | int]] = []
    script_path = Path(__file__).resolve()
    for subset in (31, 45):
        for m_val in (4, 8, 16, 32, 64):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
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
            rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    print("| M | Subset | FPS | Mean (ms) | p95 (ms) | p99 (ms) | Peak RSS (MB) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['m_sensors']} | {r['subset_size']}x{r['subset_size']} | "
            f"{r['fps']:.2f} | {r['mean_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['p99_ms']:.3f} | {r['peak_rss_mb']:.2f} |"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
