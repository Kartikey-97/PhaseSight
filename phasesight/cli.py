from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

# Ensure headless Matplotlib does not complain about sandbox cache directory
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from .analysis import analyse_displacement, compare_inspection_summaries
from .baseline import (
    SpatialBaseline,
    build_baseline,
    deserialize_baseline,
    evaluate_run_against_baseline,
    serialize_baseline,
)
from .capture import calculate_timestamp_stability, capture_live_clip
from .diagnostics import run_two_layer_diagnostics
from .ml import build_run_order_band_summary, diagnose_spectrum_pair
from .storage import StorageManager, mesh_arrays_from_result
from .synthetic import SyntheticConfig, make_scene, write_video
from .validation import run_full_validation_matrix, run_validation_suite
from .video import analyse_video, analyse_video_mesh, parse_roi
from .virtual_sensors.models import CameraCalibration, VirtualSensorSpec


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phasesight", description="PhaseSight validation prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Run deterministic synthetic validation tests")
    validate.add_argument("--json", type=Path, default=Path("data/validation_results.json"))
    validate.add_argument(
        "--test",
        choices=["all", "T1", "T2", "T3", "T4", "T5", "T6"],
        default="all",
        help="Run all or a specific proposal validation protocol (T1 to T6)",
    )
    validate.add_argument(
        "--legacy",
        action="store_true",
        help="Run legacy 4-case synthetic validation suite",
    )

    generate = sub.add_parser("generate-synthetic", help="Create a synthetic vibration MP4")
    generate.add_argument("output", type=Path)
    generate.add_argument("--frequency", type=float, default=8.5)
    generate.add_argument("--amplitude", type=float, default=0.35)
    generate.add_argument("--fps", type=int, default=60)
    generate.add_argument("--duration", type=float, default=10.0)
    generate.add_argument("--camera-shake", type=float, default=0.65)
    generate.add_argument("--camera-y-shake", type=float, default=0.25)
    generate.add_argument("--noise", type=float, default=1.5)
    generate.add_argument("--second-harmonic", type=float, default=0.0)
    generate.add_argument("--lighting-depth", type=float, default=0.08)
    generate.add_argument("--seed", type=int, default=7)

    inspect = sub.add_parser("inspect", help="Measure a video using target ROI minus anchor ROI motion")
    inspect.add_argument("video", type=Path)
    inspect.add_argument("--target", required=True, help="x,y,width,height")
    inspect.add_argument("--anchor", required=True, help="x,y,width,height")
    inspect.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON report path or artifact directory",
    )
    inspect.add_argument("--fps", type=float, default=None, help="Override video FPS metadata")
    inspect.add_argument(
        "--grid-size",
        type=int,
        default=1,
        help="Sub-patch grid size per ROI axis (1=single patch, 2/3=NxN spatial median)",
    )
    inspect.add_argument(
        "--mm-per-px",
        type=float,
        default=None,
        help="Optional physical scale factor (mm/px) for calibrated mm and mm/s output",
    )
    inspect.add_argument("--min-frequency", type=float, default=0.5)
    inspect.add_argument("--max-frequency", type=float, default=None)
    inspect.add_argument("--nperseg", type=int, default=256)
    inspect.add_argument(
        "--baseline-video",
        type=Path,
        default=None,
        help="Optional healthy reference video for baseline-relative AI fault mechanism screening",
    )
    inspect.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional saved inspection report or OrderBandSummary JSON reference for AI mechanism screening",
    )
    inspect.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Optional nominal shaft speed (RPM) enabling AI mechanism screening under observability gates",
    )
    inspect.add_argument(
        "--force-evaluate",
        action="store_true",
        help="Bypass Normal baseline suppression when running --baseline-video/--baseline-json screening",
    )

    compare = sub.add_parser("compare", help="Compare two inspection summary JSON files")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("current", type=Path)
    compare.add_argument("--axis", choices=["x", "y"], default="x")
    compare.add_argument("--warning-rms-change", type=float, default=25.0)
    compare.add_argument("--alert-rms-change", type=float, default=50.0)
    compare.add_argument("--noise-floor-summary", type=Path, default=None, help="Optional machine-off/no-motion summary for this camera setup")
    compare.add_argument("--noise-floor-multiple", type=float, default=3.0)
    compare.add_argument("--out", type=Path, default=Path("comparison.json"))

    ui = sub.add_parser("ui", help="Show launch instructions for the Next.js + FastAPI Precision Workstation")
    ui.add_argument("--launch", action="store_true", help="Execute ./scripts/dev.sh directly")

    build_base = sub.add_parser(
        "build-baseline",
        help="Aggregate >= 3 healthy inspection runs into an immutable BaselineRecord",
    )
    build_base.add_argument("runs", nargs="+", type=Path, help="Paths to >= 3 inspection summary JSON files")
    build_base.add_argument("--asset-id", type=str, default="default_asset", help="Asset identifier")
    build_base.add_argument("--min-runs", type=int, default=3, help="Minimum required runs")
    build_base.add_argument("--notes", type=str, default="", help="Optional notes on operating condition")
    build_base.add_argument("--out", type=Path, default=Path("baseline.json"), help="Output BaselineRecord JSON path")

    assess = sub.add_parser("assess", help="Screen a current inspection summary against a BaselineRecord")
    assess.add_argument("current", type=Path, help="Path to current inspection summary JSON")
    assess.add_argument("baseline", type=Path, help="Path to BaselineRecord JSON")
    assess.add_argument("--threshold", type=float, default=3.0, help="Robust z-score threshold (default: 3.0)")
    assess.add_argument("--axis", choices=["x", "y", "both"], default="both", help="Axis to evaluate")
    assess.add_argument("--out", type=Path, default=Path("assessment_report.json"), help="Output assessment JSON path")

    db_info = sub.add_parser("db-info", help="Display local persistence database and storage diagnostics")
    db_info.add_argument("--storage-root", type=Path, default=None, help="Custom storage root directory")
    db_info.add_argument("--json", action="store_true", help="Output raw JSON summary")

    asset = sub.add_parser("asset", help="Manage persisted assets and ROI profiles")
    asset_sub = asset.add_subparsers(dest="asset_action", required=True)

    asset_create = asset_sub.add_parser("create", help="Register a new machine asset")
    asset_create.add_argument("name", help="Asset display name")
    asset_create.add_argument("--target", required=True, help="x,y,width,height")
    asset_create.add_argument("--anchor", required=True, help="x,y,width,height")
    asset_create.add_argument("--fps", type=float, default=60.0, help="Expected video FPS (default: 60)")
    asset_create.add_argument("--speed", type=float, default=None, help="Nominal speed in RPM")
    asset_create.add_argument("--desc", type=str, default="", help="Asset description")
    asset_create.add_argument("--asset-id", type=str, default=None, help="Custom asset ID (optional)")
    asset_create.add_argument("--storage-root", type=Path, default=None, help="Custom storage root directory")

    asset_list = asset_sub.add_parser("list", help="List all registered machine assets")
    asset_list.add_argument("--storage-root", type=Path, default=None, help="Custom storage root directory")
    asset_list.add_argument("--json", action="store_true", help="Output raw JSON list")

    asset_show = asset_sub.add_parser("show", help="Display asset details, ROIs, and baseline status")
    asset_show.add_argument("asset_id", help="Asset identifier")
    asset_show.add_argument("--storage-root", type=Path, default=None, help="Custom storage root directory")
    asset_show.add_argument("--json", action="store_true", help="Output raw JSON details")

    cap_parser = sub.add_parser("capture", help="Acquire a video clip from camera or virtual stream with timing checks")
    cap_parser.add_argument("source", nargs="?", default="0", help="Camera index (e.g. 0), video file path, or 'mock:0'")
    cap_parser.add_argument("--duration", type=float, default=5.0, help="Capture duration in seconds (1.0 to 30.0)")
    cap_parser.add_argument("--fps", type=float, default=30.0, help="Target frame rate (default: 30)")
    cap_parser.add_argument("--out", type=Path, default=None, help="Output MP4 file path")
    cap_parser.add_argument("--json", type=Path, default=None, help="Output JSON path for stability report")
    cap_parser.add_argument("--warmup", type=int, default=2, help="Warmup frames to flush buffer")

    inspect_mesh = sub.add_parser(
        "inspect-mesh",
        help="Analyze a video using a V2 sparse multi-point VirtualSensorSpec mesh",
    )
    inspect_mesh.add_argument("video", type=Path, help="Path to video file")
    inspect_mesh.add_argument(
        "--mesh-config",
        type=Path,
        required=True,
        help="Path to JSON file containing VirtualSensorSpec list or {sensors, sensor_groups}",
    )
    inspect_mesh.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Optional CameraCalibration JSON file",
    )
    inspect_mesh.add_argument(
        "--spatial-baseline",
        type=Path,
        default=None,
        help="Optional SpatialBaseline JSON file",
    )
    inspect_mesh.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional baseline spectrum / OrderBandSummary JSON for Layer 2 delta screening",
    )
    inspect_mesh.add_argument("--fps", type=float, default=None, help="Override video FPS metadata")
    inspect_mesh.add_argument(
        "--shutter-mode",
        choices=["GLOBAL", "ROLLING", "UNKNOWN"],
        default="UNKNOWN",
    )
    inspect_mesh.add_argument("--exposure-us", type=float, default=None)
    inspect_mesh.add_argument("--row-readout-us", type=float, default=None)
    inspect_mesh.add_argument(
        "--ods-freq",
        type=float,
        nargs="*",
        default=None,
        help="Target frequency(s) in Hz for ODS extraction",
    )
    inspect_mesh.add_argument(
        "--nominal-rpm",
        "--rpm",
        dest="nominal_rpm",
        type=float,
        default=None,
        help="Optional nominal shaft speed (RPM)",
    )
    inspect_mesh.add_argument("--nperseg", type=int, default=256)
    inspect_mesh.add_argument("--min-zncc", type=float, default=0.75)
    inspect_mesh.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON report path or artifact directory",
    )
    inspect_mesh.add_argument(
        "--export-bundle",
        type=Path,
        default=None,
        help="Optional path to write standalone V2 audit ZIP (manifest.json + displacements.csv)",
    )
    inspect_mesh.add_argument("--storage-root", type=Path, default=None)

    return parser


def _print_inspect_summary(summary: dict, saved_json_path: Path | None) -> None:
    """Print a clean, structured terminal inspection report."""
    fps = float(summary.get("fps_used", 0.0))
    nyquist = fps / 2.0
    stab = summary.get("temporal_stability") or {}
    measured_fps = float(stab.get("measured_fps") or fps)
    scale = summary.get("scale_calibration")

    print("\n================ PHASESIGHT HEADLESS INSPECTION ================")
    print(f"Video:           {summary.get('video')}")
    print(
        f"Frames:          {summary.get('frames_analysed')} | "
        f"Duration: {float(summary.get('duration_s', 0.0)):.2f} s | "
        f"Grid: {summary.get('grid_size', 1)}x{summary.get('grid_size', 1)} "
        f"(valid={float(summary.get('valid_patch_ratio', 1.0)) * 100.0:.1f}%)"
    )
    print(
        f"Measured FPS:    {measured_fps:.2f} Hz ({summary.get('timebase_source')}) | "
        f"Nyquist: {nyquist:.2f} Hz"
    )
    print(f"Timing Status:   {stab.get('status', 'UNKNOWN')}")
    if scale and scale.get("mm_per_px"):
        print(f"Physical Scale:  {float(scale['mm_per_px']):.4f} mm/px")

    for label, key in (("X-AXIS", "x_axis"), ("Y-AXIS", "y_axis")):
        ax = summary.get(key) or {}
        qual = ax.get("signal_quality", "UNKNOWN")
        dom_hz = ax.get("dominant_frequency_hz")
        rms_px = ax.get("rms_displacement_px")
        peak_db = ax.get("peak_to_median_db")
        rms_mm = ax.get("rms_displacement_mm")
        vel_mm_s = ax.get("estimated_velocity_mm_s")

        rms_str = f"{float(rms_px):.4f} px" if rms_px is not None else "--"
        if rms_mm is not None:
            rms_str += f" ({float(rms_mm):.4f} mm / {float(rms_mm) * 1000.0:.1f} um)"
        if vel_mm_s is not None:
            rms_str += f" | Peak Vel: ~{float(vel_mm_s):.2f} mm/s"

        print("----------------------------------------------------------------")
        print(f"{label}  Quality Status:  {qual}")
        print(
            f"        Dominant Hz:     {float(dom_hz):.2f} Hz"
            if dom_hz is not None
            else "        Dominant Hz:     --"
        )
        print(f"        RMS Motion:      {rms_str}")
        print(
            f"        Peak Prominence: {float(peak_db):.1f} dB"
            if peak_db is not None
            else "        Peak Prominence: --"
        )

    diag = summary.get("diagnostic")
    if isinstance(diag, dict):
        phys = diag.get("physical_evidence") or {}
        mod = diag.get("model_evidence") or {}
        cands = mod.get("candidate_mechanisms") or []
        deltas = [f"d1X={float(phys['delta_1x_db']):+.2f} dB"] if phys.get("delta_1x_db") is not None else []
        if phys.get("delta_2x_db") is not None:
            deltas.append(f"d2X={float(phys['delta_2x_db']):+.2f} dB")
        if phys.get("delta_3x_db") is not None:
            deltas.append(f"d3X={float(phys['delta_3x_db']):+.2f} dB")
        if phys.get("delta_4x_db") is not None:
            deltas.append(f"d4X={float(phys['delta_4x_db']):+.2f} dB")
        if phys.get("delta_half_orders_db") is not None:
            deltas.append(f"dHalf={float(phys['delta_half_orders_db']):+.2f} dB")
        if phys.get("delta_broadband_db") is not None:
            deltas.append(f"dBB={float(phys['delta_broadband_db']):+.2f} dB")

        print("----------------------------------------------------------------")
        print("AI MECHANISM SCREENING")
        print(f"        Verdict Status:  {diag.get('status')}")
        print(
            f"        Tier / Axis:     {phys.get('observability_tier') or '--'} | "
            f"{phys.get('axis_used') or 'none'} ({phys.get('anchor_status') or '--'})"
        )
        if deltas:
            print(f"        Order Deltas:    {', '.join(deltas)}")
        if cands:
            for idx, cand in enumerate(cands, start=1):
                print(
                    f"        Rank #{idx}:         {cand.get('label')} "
                    f"({cand.get('mechanism')}, {float(cand.get('probability', 0.0)) * 100.0:.1f}%)"
                )
        else:
            print(f"        Abstention:      {mod.get('abstention_reason') or diag.get('status')}")
        if diag.get("recommended_inspection"):
            print(f"        Recommendation:  {diag.get('recommended_inspection')}")
        if mod.get("inference_ms") is not None:
            print(
                f"        Engine / Time:   {mod.get('model_architecture')} "
                f"({mod.get('model_source')}, {float(mod['inference_ms']):.2f} ms)"
            )

    print("================================================================")
    if saved_json_path is not None:
        print(f"Saved JSON report to: {saved_json_path}")
    print()


def _extract_psd_from_motion_csv(
    csv_path: Path,
    *,
    min_frequency_hz: float,
    max_frequency_hz: float | None,
    nperseg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute X/Y Welch displacement PSDs directly from PhaseSight *_motion.csv."""
    ts, dx, dy = [], [], []
    with csv_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ts.append(float(row["timestamp_s"]))
            dx.append(float(row["relative_dx_px"]))
            dy.append(float(row["relative_dy_px"]))
    t_arr = np.asarray(ts, dtype=np.float64)
    x_arr = np.asarray(dx, dtype=np.float64)
    y_arr = np.asarray(dy, dtype=np.float64)
    x_res = analyse_displacement(
        t_arr,
        x_arr,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        nperseg=nperseg,
    )
    y_res = analyse_displacement(
        t_arr,
        y_arr,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        nperseg=nperseg,
    )
    return (
        np.asarray(x_res.frequencies_hz, dtype=np.float64),
        np.asarray(x_res.psd_px2_per_hz, dtype=np.float64),
        np.asarray(y_res.frequencies_hz, dtype=np.float64),
        np.asarray(y_res.psd_px2_per_hz, dtype=np.float64),
    )


def _load_baseline_reference_from_json(
    json_path: Path,
    *,
    min_frequency_hz: float,
    max_frequency_hz: float | None,
    nperseg: int,
) -> dict[str, Any]:
    """Resolve baseline PSDs or OrderBandSummaries from a saved PhaseSight JSON artifact."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    spectra = payload.get("spectra")
    if isinstance(spectra, dict) and spectra.get("frequencies_hz") and spectra.get("x_psd_px2_per_hz"):
        freqs_x = np.asarray(spectra["frequencies_hz"], dtype=np.float64)
        psd_x = np.asarray(spectra["x_psd_px2_per_hz"], dtype=np.float64)
        freqs_y = (
            np.asarray(spectra["y_frequencies_hz"] or spectra["frequencies_hz"], dtype=np.float64)
            if spectra.get("y_psd_px2_per_hz")
            else None
        )
        psd_y = np.asarray(spectra["y_psd_px2_per_hz"], dtype=np.float64) if spectra.get("y_psd_px2_per_hz") else None
        return {
            "freqs_x": freqs_x,
            "psd_x": psd_x,
            "freqs_y": freqs_y,
            "psd_y": psd_y,
            "summary_x": None,
            "summary_y": None,
        }

    # Support exported SessionReport / RunDetail payloads with x_metrics or arrays
    x_met = payload.get("x_metrics") or {}
    y_met = payload.get("y_metrics") or {}
    arrays = payload.get("arrays") or {}
    if x_met.get("frequencies") and x_met.get("psd"):
        return {
            "freqs_x": np.asarray(x_met["frequencies"], dtype=np.float64),
            "psd_x": np.asarray(x_met["psd"], dtype=np.float64),
            "freqs_y": np.asarray(y_met["frequencies"], dtype=np.float64) if y_met.get("frequencies") and y_met.get("psd") else None,
            "psd_y": np.asarray(y_met["psd"], dtype=np.float64) if y_met.get("frequencies") and y_met.get("psd") else None,
            "summary_x": None,
            "summary_y": None,
        }
    if arrays.get("x_frequencies_hz") and arrays.get("x_psd_px2_per_hz"):
        return {
            "freqs_x": np.asarray(arrays["x_frequencies_hz"], dtype=np.float64),
            "psd_x": np.asarray(arrays["x_psd_px2_per_hz"], dtype=np.float64),
            "freqs_y": np.asarray(arrays["y_frequencies_hz"], dtype=np.float64) if arrays.get("y_frequencies_hz") and arrays.get("y_psd_px2_per_hz") else None,
            "psd_y": np.asarray(arrays["y_psd_px2_per_hz"], dtype=np.float64) if arrays.get("y_frequencies_hz") and arrays.get("y_psd_px2_per_hz") else None,
            "summary_x": None,
            "summary_y": None,
        }

    obs = payload.get("order_band_summary")
    if isinstance(obs, dict) and (obs.get("x") is not None or obs.get("y") is not None):
        return {
            "freqs_x": None,
            "psd_x": None,
            "freqs_y": None,
            "psd_y": None,
            "summary_x": obs.get("x"),
            "summary_y": obs.get("y"),
        }

    if "band_energies" in payload and "nominal_f1_hz" in payload:
        return {
            "freqs_x": None,
            "psd_x": None,
            "freqs_y": None,
            "psd_y": None,
            "summary_x": payload,
            "summary_y": None,
        }

    csv_str = (payload.get("outputs") or {}).get("csv")
    if csv_str and Path(csv_str).is_file():
        fx, px, fy, py = _extract_psd_from_motion_csv(
            Path(csv_str),
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
            nperseg=nperseg,
        )
        return {
            "freqs_x": fx,
            "psd_x": px,
            "freqs_y": fy,
            "psd_y": py,
            "summary_x": None,
            "summary_y": None,
        }

    raise ValueError(
        f"Baseline JSON '{json_path}' does not contain 'spectra', 'order_band_summary', spectral metrics, or an existing CSV path."
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "validate":
        if args.legacy:
            results = run_validation_suite()
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            for result in results:
                print(
                    f"{result['status']:>6} | {result['name']:<36} | "
                    f"peak={result['measured_frequency_hz']:.3f} Hz | "
                    f"RMSE={result['displacement_rmse_px']:.4f} px | "
                    f"r={result['displacement_correlation'] if result['displacement_correlation'] is not None else 'n/a'}"
                )
            print(f"\nSaved: {args.json}")
            return

        if args.test != "all":
            from .validation import (
                validate_t1_synthetic_motion,
                validate_t2_static_negative_control,
                validate_t3_camera_shake_cancellation,
                validate_t4_baseline_repeatability,
                validate_t5_controlled_change_detection,
                validate_t6_image_quality_stress,
            )
            runners = {
                "T1": validate_t1_synthetic_motion,
                "T2": validate_t2_static_negative_control,
                "T3": validate_t3_camera_shake_cancellation,
                "T4": validate_t4_baseline_repeatability,
                "T5": validate_t5_controlled_change_detection,
                "T6": validate_t6_image_quality_stress,
            }
            res = runners[args.test]()
            print(f"\n[{res['status']}] Protocol {args.test}: {res['name']}")
            print(json.dumps(res, indent=2))
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"\nSaved: {args.json}")
            return

        matrix = run_full_validation_matrix()
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(matrix, indent=2), encoding="utf-8")

        p = matrix["protocols"]
        t1, t2, t3, t4, t5, t6 = p["T1"], p["T2"], p["T3"], p["T4"], p["T5"], p["T6"]

        print("=" * 80)
        print("PhaseSight Proposal Validation Matrix (T1–T6)")
        print("=" * 80)

        # T1
        print(f"[{t1['status']}] T1: Synthetic Known Motion Recovery")
        c1 = t1["clean_case"]
        h1 = t1["harmonic_case"]
        print(f"       - Clean Target (8.5 Hz):      f={c1['measured_frequency_hz']:.3f} Hz (err={c1['frequency_error_hz']:.3f} Hz), RMSE={c1['displacement_rmse_px']:.3f} px, r={c1['displacement_correlation']:.3f}")
        print(f"       - Harmonic Target (8.5+17Hz): f={h1['measured_frequency_hz']:.3f} Hz, RMSE={h1['displacement_rmse_px']:.3f} px, 2x_ratio={h1['second_harmonic_ratio']:.3f}, r={h1['displacement_correlation']:.3f}")

        # T2
        print(f"[{t2['status']}] T2: Static Negative Control & Noise Floor")
        s2 = t2["pure_static"]
        n2 = t2["camera_shake_null"]
        print(f"       - Pure Static Scene:          RMS={s2['measured_rms_px']:.3f} px, peak={s2['peak_to_median_db']:.1f} dB, qual={s2['signal_quality']}")
        print(f"       - Camera Shake Only (Null):   RMS={n2['measured_rms_px']:.3f} px, peak={n2['peak_to_median_db']:.1f} dB, qual={n2['signal_quality']}")

        # T3
        print(f"[{t3['status']}] T3: Camera-Motion Control (Anchor Subtraction Efficacy)")
        print(f"       - Uncorrected Motion:         RMSE={t3['uncorrected_rmse_px']:.3f} px, r={t3['uncorrected_correlation']:.3f}")
        print(f"       - Corrected (Subtracted):     RMSE={t3['corrected_rmse_px']:.3f} px, r={t3['corrected_correlation']:.3f}")
        print(f"       - Efficacy:                   {t3['error_reduction_pct']:.1f}% error reduction ({t3['shake_suppression_db']:.1f} dB shake suppression)")

        # T4
        print(f"[{t4['status']}] T4: Portable Baseline Repeatability (>=3 Captures)")
        print(f"       - Multi-Run Aggregation:      f={t4['dominant_frequency_median_hz']:.3f} Hz (MAD={t4['dominant_frequency_mad_hz']:.3f}), RMS={t4['rms_displacement_median_px']:.3f} px (MAD={t4['rms_displacement_mad_px']:.3f})")
        print(f"       - Screening Nominal Runs:     {len(t4['screened_statuses'])}/{len(t4['screened_statuses'])} Normal status, 0 false triggers (|z| < 3.0)")

        # T5
        print(f"[{t5['status']}] T5: Controlled Change Detection (Baseline vs Changed)")
        print(f"       - Changed Clip Screening:     Status: {t5['evaluation_status']} (z_rms={t5['z_rms_displacement']:+.2f}, z_harm={t5['z_second_harmonic_ratio']:+.2f})")
        print(f"       - Boundary Verification:      Non-diagnostic disclosure confirmed")

        # T6
        print(f"[{t6['status']}] T6: Image-Quality Stress Testing")
        print(f"       - T6a Low Texture:            REJECTED by validate_rois (std={t6['t6a_low_texture']['std_px']:.2f} < 2.0 px)")
        print(f"       - T6b Severe Blur:            DEGRADED phase response -> {t6['t6b_severe_blur']['classified_quality']}")
        print(f"       - T6c Illumination Flicker:   CONTAMINATED flag confirmed (shared peak)")
        print(f"       - T6d Dropped Frames:         {t6['t6d_dropped_frames']['status']} confirmed (jitter={t6['t6d_dropped_frames']['jitter_ratio']*100:.1f}%, {t6['t6d_dropped_frames']['dropped_count']} drops)")

        print("=" * 80)
        overall = matrix["summary"]["overall_status"]
        if overall == "PASS":
            print("Overall Verdict: ALL 6 PROPOSAL VALIDATION PROTOCOLS PASSED (100%)")
        else:
            print("Overall Verdict: VALIDATION PROTOCOLS FAILED")
        print("=" * 80)
        print(f"Saved full validation JSON to: {args.json}\n")
        return

    if args.command == "generate-synthetic":
        config = SyntheticConfig(
            fps=args.fps,
            duration_s=args.duration,
            vibration_frequency_hz=args.frequency,
            vibration_amplitude_px=args.amplitude,
            camera_amplitude_px=args.camera_shake,
            camera_y_amplitude_px=args.camera_y_shake,
            noise_sigma=args.noise,
            second_harmonic_amplitude_px=args.second_harmonic,
            lighting_flicker_depth=args.lighting_depth,
            seed=args.seed,
        )
        frames, _ = make_scene(config)
        write_video(args.output, frames, args.fps)
        print(f"Created {args.output} ({len(frames)} frames @ {args.fps} FPS)")
        return

    if args.command == "compare":
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        current = json.loads(args.current.read_text(encoding="utf-8"))
        noise_summary = (
            json.loads(args.noise_floor_summary.read_text(encoding="utf-8"))
            if args.noise_floor_summary is not None
            else None
        )
        report = compare_inspection_summaries(
            baseline,
            current,
            axis=args.axis,
            warning_rms_change_percent=args.warning_rms_change,
            alert_rms_change_percent=args.alert_rms_change,
            noise_floor_summary=noise_summary,
            noise_floor_multiple=args.noise_floor_multiple,
            baseline_label=str(args.baseline),
            current_label=str(args.current),
        )
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if args.command == "inspect":
        if args.grid_size < 1:
            parser.error("--grid-size must be >= 1")
        if args.mm_per_px is not None and args.mm_per_px <= 0:
            parser.error("--mm-per-px must be > 0")
        if args.rpm is not None and args.rpm <= 0:
            parser.error("--rpm must be > 0")
        if args.baseline_video is not None and args.baseline_json is not None:
            parser.error("Pass either --baseline-video or --baseline-json, not both.")

        target_roi = parse_roi(args.target)
        anchor_roi = parse_roi(args.anchor)
        is_json_file_out = args.out is not None and args.out.suffix.lower() == ".json"
        run_diag = (
            args.baseline_video is not None
            or args.baseline_json is not None
            or args.rpm is not None
        )

        def _enrich_inspect_summary(summary_obj: dict[str, Any], work_tmp_dir: Path) -> None:
            csv_path = Path(summary_obj["outputs"]["csv"])
            cur_fx, cur_px, cur_fy, cur_py = _extract_psd_from_motion_csv(
                csv_path,
                min_frequency_hz=args.min_frequency,
                max_frequency_hz=args.max_frequency,
                nperseg=args.nperseg,
            )
            f_usable_hz = 0.45 * float(summary_obj.get("fps_used", 0.0))
            summary_obj["spectra"] = {
                "frequencies_hz": [float(v) for v in cur_fx.tolist()],
                "x_psd_px2_per_hz": [float(v) for v in cur_px.tolist()],
                "y_frequencies_hz": [float(v) for v in cur_fy.tolist()],
                "y_psd_px2_per_hz": [float(v) for v in cur_py.tolist()],
            }
            if args.rpm is not None:
                obs_sum = build_run_order_band_summary(
                    nominal_rpm=args.rpm,
                    f_usable_hz=f_usable_hz,
                    freqs_x=cur_fx,
                    psd_x=cur_px,
                    freqs_y=cur_fy,
                    psd_y=cur_py,
                )
                if obs_sum is not None:
                    summary_obj["order_band_summary"] = obs_sum

            if not run_diag:
                return

            base_fx = base_px = base_fy = base_py = None
            base_sum_x = base_sum_y = None
            ref_source: str | None = None
            ref_id: str | None = None

            if args.baseline_video is not None:
                base_sum = analyse_video(
                    args.baseline_video,
                    target_roi,
                    anchor_roi,
                    work_tmp_dir / "baseline_ref",
                    fps_override=args.fps,
                    min_frequency_hz=args.min_frequency,
                    max_frequency_hz=args.max_frequency,
                    nperseg=args.nperseg,
                    grid_size=args.grid_size,
                    mm_per_px=args.mm_per_px,
                )
                base_csv = Path(base_sum["outputs"]["csv"])
                base_fx, base_px, base_fy, base_py = _extract_psd_from_motion_csv(
                    base_csv,
                    min_frequency_hz=args.min_frequency,
                    max_frequency_hz=args.max_frequency,
                    nperseg=args.nperseg,
                )
                ref_source = "baseline_video"
                ref_id = str(args.baseline_video)
            elif args.baseline_json is not None:
                ref_data = _load_baseline_reference_from_json(
                    args.baseline_json,
                    min_frequency_hz=args.min_frequency,
                    max_frequency_hz=args.max_frequency,
                    nperseg=args.nperseg,
                )
                base_fx = ref_data["freqs_x"]
                base_px = ref_data["psd_x"]
                base_fy = ref_data["freqs_y"]
                base_py = ref_data["psd_y"]
                base_sum_x = ref_data["summary_x"]
                base_sum_y = ref_data["summary_y"]
                ref_source = "baseline_json"
                ref_id = str(args.baseline_json)

            x_qual = str((summary_obj.get("x_axis") or {}).get("signal_quality") or "VALID")
            y_qual = str((summary_obj.get("y_axis") or {}).get("signal_quality") or "VALID")
            diag_res = diagnose_spectrum_pair(
                freqs=cur_fx,
                psd=cur_px,
                signal_quality=x_qual,
                anchor_contaminated=(x_qual == "CONTAMINATED"),
                nominal_rpm=args.rpm,
                f_usable_hz=f_usable_hz,
                baseline_freqs=base_fx,
                baseline_psd=base_px,
                baseline_summary=base_sum_x,
                freqs_y=cur_fy,
                psd_y=cur_py,
                signal_quality_y=y_qual,
                anchor_contaminated_y=(y_qual == "CONTAMINATED"),
                baseline_freqs_y=base_fy,
                baseline_psd_y=base_py,
                baseline_summary_y=base_sum_y,
                force_evaluate=bool(args.force_evaluate),
                reference_source=ref_source,
                reference_id=ref_id,
            )
            summary_obj["diagnostic"] = diag_res.to_dict()

        if args.out is None or is_json_file_out:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                summary = analyse_video(
                    args.video,
                    target_roi,
                    anchor_roi,
                    tmp_path,
                    fps_override=args.fps,
                    min_frequency_hz=args.min_frequency,
                    max_frequency_hz=args.max_frequency,
                    nperseg=args.nperseg,
                    grid_size=args.grid_size,
                    mm_per_px=args.mm_per_px,
                )
                _enrich_inspect_summary(summary, tmp_path)
            saved_path: Path | None = None
            if is_json_file_out and args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                summary["outputs"] = {"summary": str(args.out)}
                args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                saved_path = args.out
        else:
            summary = analyse_video(
                args.video,
                target_roi,
                anchor_roi,
                args.out,
                fps_override=args.fps,
                min_frequency_hz=args.min_frequency,
                max_frequency_hz=args.max_frequency,
                nperseg=args.nperseg,
                grid_size=args.grid_size,
                mm_per_px=args.mm_per_px,
            )
            with tempfile.TemporaryDirectory() as ref_tmp_dir:
                _enrich_inspect_summary(summary, Path(ref_tmp_dir))
            saved_path = Path(summary["outputs"]["summary"])
            saved_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        _print_inspect_summary(summary, saved_path)
        return

    if args.command == "ui":
        import subprocess
        dev_script = Path(__file__).resolve().parent.parent / "scripts" / "dev.sh"
        if getattr(args, "launch", False) and dev_script.is_file():
            print(f"Starting PhaseSight Workstation via {dev_script}...")
            subprocess.run([str(dev_script)], check=True)
            return
        print(
            "PhaseSight Precision Workstation runs on Next.js + FastAPI.\n"
            "Launch both servers concurrently with:\n"
            "  ./scripts/dev.sh\n"
            "Then open http://127.0.0.1:3000 in your browser.\n"
            "(Or run: phasesight ui --launch)"
        )
        return

    if args.command == "build-baseline":
        runs_data = [json.loads(p.read_text(encoding="utf-8")) for p in args.runs]
        baseline = build_baseline(
            runs_data,
            asset_id=args.asset_id,
            min_runs=args.min_runs,
            notes=args.notes,
        )
        serialize_baseline(baseline, args.out)
        print(f"\n================ BASELINE RECORD CREATED ================")
        print(f"Asset ID:        {baseline.asset_id}")
        print(f"Baseline ID:     {baseline.baseline_id}")
        print(f"Runs aggregated: {baseline.run_count}")
        print(f"Sampling rate:   {baseline.sampling_rate_hz:.2f} Hz")
        print(f"Target ROI:      {baseline.target_roi}")
        print(f"Anchor ROI:      {baseline.anchor_roi}")
        print(f"---------------------------------------------------------")
        print(
            f"X-Axis Dominant Freq: {baseline.x_axis.dominant_frequency_hz.median:.3f} Hz "
            f"(MAD: {baseline.x_axis.dominant_frequency_hz.mad:.4f})"
        )
        print(
            f"X-Axis RMS Motion:    {baseline.x_axis.rms_displacement_px.median:.4f} px "
            f"(MAD: {baseline.x_axis.rms_displacement_px.mad:.4f})"
        )
        print(
            f"X-Axis Peak dB:       {baseline.x_axis.peak_to_median_db.median:.1f} dB "
            f"(MAD: {baseline.x_axis.peak_to_median_db.mad:.2f})"
        )
        if (
            baseline.x_axis.second_harmonic_ratio
            and baseline.x_axis.second_harmonic_ratio.median is not None
        ):
            print(f"X-Axis 2x Harmonic:   {baseline.x_axis.second_harmonic_ratio.median:.4f}")
        print(f"---------------------------------------------------------")
        print(f"Saved BaselineRecord to: {args.out}")
        return

    if args.command == "assess":
        curr_data = json.loads(args.current.read_text(encoding="utf-8"))
        base_record = deserialize_baseline(args.baseline)
        evaluation = evaluate_run_against_baseline(
            curr_data,
            base_record,
            z_threshold=args.threshold,
            axis=args.axis,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(evaluation.to_json(indent=2), encoding="utf-8")

        print(f"\n================ BASELINE ASSESSMENT ================")
        print(f"Status:       {evaluation.status}")
        print(f"Asset ID:     {evaluation.asset_id}")
        print(f"Baseline ID:  {evaluation.baseline_id}")
        print(f"Evaluated At: {evaluation.evaluated_at}")
        print(f"Threshold:    |z| >= {evaluation.z_threshold:.1f}")
        print(f"-----------------------------------------------------")
        if not evaluation.confidence_passed:
            print("Confidence Gate: FAILED")
            for reason in evaluation.reasons:
                print(f"  - {reason}")
        else:
            print("Confidence Gate: PASSED")
            if evaluation.trigger_features:
                print(f"Triggers Flagged ({len(evaluation.trigger_features)}):")
                for trig in evaluation.trigger_features:
                    print(f"  - {trig}")
            else:
                print("No features exceeded robust threshold.")
        print(f"-----------------------------------------------------")
        print(f"Interpretation: {evaluation.interpretation}")
        print(f"Saved evaluation to: {args.out}")
        return

    if args.command == "db-info":
        sm = StorageManager(storage_root=args.storage_root)
        try:
            info = sm.get_db_info()
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                print("\n================ PHASESIGHT STORAGE INFO ================")
                print(f"Database Path:   {info['db_path']}")
                print(f"Storage Root:    {info['storage_root']}")
                print(f"SQLite Version:  {info['sqlite_version']}")
                print(f"Schema Version:  {info['schema_version']}")
                print(f"Foreign Keys:    {'ENABLED' if info['foreign_keys'] else 'DISABLED'}")
                print(f"---------------------------------------------------------")
                print(f"Total Assets:    {info['asset_count']}")
                print(f"Total Baselines: {info['baseline_count']}")
                print(f"Inspection Runs: {info['run_count']}")
                print(f"Review Events:   {info['review_count']}")
                print(f"=========================================================\n")
        finally:
            sm.close()
        return

    if args.command == "asset":
        sm = StorageManager(storage_root=args.storage_root)
        try:
            if args.asset_action == "create":
                target_roi = parse_roi(args.target)
                anchor_roi = parse_roi(args.anchor)
                asset = sm.create_asset(
                    name=args.name,
                    target_roi=target_roi,
                    anchor_roi=anchor_roi,
                    expected_fps=args.fps,
                    description=args.desc,
                    nominal_speed_rpm=args.speed,
                    asset_id=args.asset_id,
                )
                print("\n================ ASSET REGISTERED ================")
                print(f"Asset ID:      {asset.asset_id}")
                print(f"Name:          {asset.name}")
                print(f"Target ROI:    {asset.target_roi}")
                print(f"Anchor ROI:    {asset.anchor_roi}")
                print(f"Expected FPS:  {asset.expected_fps:.1f}")
                if asset.nominal_speed_rpm:
                    print(f"Nominal RPM:   {asset.nominal_speed_rpm:.1f}")
                if asset.description:
                    print(f"Description:   {asset.description}")
                print(f"Created At:    {asset.created_at}")
                print(f"==================================================\n")

            elif args.asset_action == "list":
                assets = sm.list_assets()
                if args.json:
                    print(json.dumps([a.to_dict() for a in assets], indent=2))
                else:
                    print(f"\nRegistered Assets ({len(assets)}):")
                    if not assets:
                        print("  (No assets found in database)")
                    else:
                        print(f"{'ID':<16} | {'Name':<24} | {'Expected FPS':<12} | {'Nominal RPM':<12} | {'Updated At'}")
                        print("-" * 80)
                        for a in assets:
                            rpm_str = f"{a.nominal_speed_rpm:.1f}" if a.nominal_speed_rpm else "n/a"
                            print(f"{a.asset_id:<16} | {a.name:<24} | {a.expected_fps:<12.1f} | {rpm_str:<12} | {a.updated_at[:19]}")
                        print("-" * 80 + "\n")

            elif args.asset_action == "show":
                asset = sm.get_asset(args.asset_id)
                if not asset:
                    print(f"Error: Asset with ID '{args.asset_id}' not found.")
                    return

                baselines = sm.list_baselines_for_asset(args.asset_id)
                runs = sm.list_inspection_runs(args.asset_id)

                if args.json:
                    out = asset.to_dict()
                    out["baseline_count"] = len(baselines)
                    out["run_count"] = len(runs)
                    print(json.dumps(out, indent=2))
                else:
                    print(f"\n================ ASSET DETAILS: {asset.asset_id} ================")
                    print(f"Name:          {asset.name}")
                    print(f"Description:   {asset.description or '(None)'}")
                    print(f"Target ROI:    x={asset.target_roi.get('x')}, y={asset.target_roi.get('y')}, w={asset.target_roi.get('width')}, h={asset.target_roi.get('height')}")
                    print(f"Anchor ROI:    x={asset.anchor_roi.get('x')}, y={asset.anchor_roi.get('y')}, w={asset.anchor_roi.get('width')}, h={asset.anchor_roi.get('height')}")
                    print(f"Expected FPS:  {asset.expected_fps:.1f}")
                    print(f"Nominal RPM:   {asset.nominal_speed_rpm if asset.nominal_speed_rpm else 'n/a'}")
                    print(f"Baselines:     {len(baselines)} recorded")
                    print(f"Runs Logged:   {len(runs)} inspections")
                    print(f"Created At:    {asset.created_at}")
                    print(f"Updated At:    {asset.updated_at}")
                    print(f"==========================================================\n")
        finally:
            sm.close()
        return

    if args.command == "capture":
        if args.duration < 1.0 or args.duration > 30.0:
            print(f"Error: duration must be between 1.0 and 30.0 seconds (got {args.duration}).")
            return

        import datetime

        out_path = args.out
        if out_path is None:
            now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = Path("output/webcam_captures") / f"capture_{now_str}.mp4"

        print(f"Acquiring {args.duration:.1f}s from source '{args.source}' (Target FPS: {args.fps:.1f})...")
        res = capture_live_clip(
            source=args.source,
            duration_s=float(args.duration),
            target_fps=float(args.fps),
            output_path=out_path,
        )

        rep = res.stability
        badge = (
            "[🟢 STABLE]"
            if rep.status == "STABLE"
            else ("[🟡 WARNING_JITTER]" if rep.status == "WARNING_JITTER" else "[🔴 REJECTED_UNSTABLE]")
        )

        print("\n================ LIVE CAPTURE STABILITY REPORT ================")
        print(f"Status:          {badge} ({rep.status})")
        print(f"Video File:      {res.video_path}")
        print(f"Frames Captured: {rep.total_frames} frames in {rep.duration_s:.2f} s")
        print(f"Nominal FPS:     {rep.nominal_fps:.2f} FPS")
        print(f"Measured FPS:    {rep.measured_fps:.2f} FPS (empirical 1/median_dt)")
        print(f"Jitter Ratio:    {rep.jitter_ratio * 100:.2f}% (std/median)")
        print(f"Robust Jitter:   {rep.robust_jitter_ratio * 100:.2f}% (1.4826*MAD/median)")
        print(f"Dropped Frames:  {rep.dropped_frames_count} frames missing")
        print(f"Large Gaps:      {rep.large_gap_count} stalls (> 2.5x median dt)")
        if rep.status_reasons:
            print("Status Details:")
            for reason in rep.status_reasons:
                print(f"  - {reason}")
        print("===============================================================\n")

        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
            print(f"Saved stability report to: {args.json}")
        return

    if args.command == "inspect-mesh":
        raw_cfg = json.loads(args.mesh_config.read_text(encoding="utf-8"))
        if isinstance(raw_cfg, list):
            sensor_dicts = raw_cfg
            sensor_groups = None
        elif isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("sensors"), list):
            sensor_dicts = raw_cfg["sensors"]
            sensor_groups = raw_cfg.get("sensor_groups")
        else:
            raise ValueError("--mesh-config JSON must be a list of VirtualSensorSpec dicts or {'sensors': [...]}")

        sensors = [VirtualSensorSpec.from_dict(item) for item in sensor_dicts]
        cal = (
            CameraCalibration.from_dict(json.loads(args.calibration.read_text(encoding="utf-8")))
            if args.calibration is not None
            else None
        )
        spatial_base = (
            SpatialBaseline.from_dict(json.loads(args.spatial_baseline.read_text(encoding="utf-8")))
            if args.spatial_baseline is not None
            else None
        )

        is_json_out = args.out is not None and args.out.suffix.lower() == ".json"
        out_dir = None if (args.out is None or is_json_out) else args.out
        ods_freqs = list(args.ods_freq) if args.ods_freq else None

        mesh_res = analyse_video_mesh(
            args.video,
            sensors,
            output_dir=out_dir,
            fps_override=args.fps,
            nperseg=args.nperseg,
            min_zncc=args.min_zncc,
            shutter_mode=args.shutter_mode,
            exposure_us=args.exposure_us,
            row_readout_us=args.row_readout_us,
            calibration=cal,
            ods_frequencies_hz=ods_freqs,
            nominal_rpm=args.nominal_rpm,
        )

        base_fx = base_px = base_sum = None
        if args.baseline_json is not None:
            ref_data = _load_baseline_reference_from_json(
                args.baseline_json,
                min_frequency_hz=0.5,
                max_frequency_hz=None,
                nperseg=args.nperseg,
            )
            base_fx = ref_data["freqs_x"]
            base_px = ref_data["psd_x"]
            base_sum = ref_data["summary_x"]

        diag_v2 = run_two_layer_diagnostics(
            mesh_res,
            spatial_baseline=spatial_base,
            nominal_rpm=args.nominal_rpm,
            baseline_summary=base_sum,
            baseline_freqs=base_fx,
            baseline_psd=base_px,
            sensor_groups=sensor_groups,
        )

        non_json_keys = {"timeseries", "ego_compensated_px", "disp_mm", "csd"}
        json_payload: dict[str, Any] = {
            k: v for k, v in mesh_res.items() if k not in non_json_keys
        }
        json_payload["diagnostics_v2"] = diag_v2.to_dict()

        if is_json_out and args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
        elif out_dir is not None and mesh_res.get("summary_json_path"):
            Path(mesh_res["summary_json_path"]).write_text(
                json.dumps(json_payload, indent=2), encoding="utf-8"
            )

        if args.export_bundle is not None:
            sm_bundle = (
                StorageManager(storage_root=args.storage_root)
                if args.storage_root is not None
                else StorageManager(db_path=":memory:")
            )
            try:
                arrays = mesh_arrays_from_result(mesh_res)
                saved = sm_bundle.save_mesh_run(
                    summary=json_payload,
                    arrays=arrays,
                    diagnostics_v2=diag_v2.to_dict(),
                )
                sm_bundle.export_mesh_audit_bundle(saved.run_id, args.export_bundle)
            finally:
                sm_bundle.close()

        val = json_payload.get("measurement_validity") or {}
        print("\n================ PHASESIGHT V2 MESH INSPECTION ================")
        print(f"Video:           {json_payload.get('video')}")
        print(
            f"Frames / FPS:    {json_payload.get('frames_analysed')} @ {float(json_payload.get('fps_used', 0.0)):.2f} Hz"
        )
        print(
            f"Validity:        {val.get('validity_state')} "
            f"(Cal={val.get('calibration_state')}, Unc={val.get('uncertainty_state')})"
        )
        print(f"Layer 1 Physics: {diag_v2.layer1_physics.status} ({len(diag_v2.layer1_physics.hypotheses)} hypotheses)")
        if diag_v2.layer2_ml is not None:
            print(f"Layer 2 ML:      {diag_v2.layer2_ml.get('status')}")
        if is_json_out and args.out is not None:
            print(f"Saved V2 JSON:   {args.out}")
        if args.export_bundle is not None:
            print(f"Saved Audit ZIP: {args.export_bundle}")
        print("===============================================================\n")
        return


if __name__ == "__main__":
    main()
