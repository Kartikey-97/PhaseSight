#!/usr/bin/env python3
"""Phase 2 ML Training, Leakage-Free Evaluation & Cross-Dataset Audit Pipeline.

Shared between Google Colab Pro (`notebooks/train_phasesight_ml.ipynb`) and local
validation (`--synthetic-smoke`). Uses `phasesight.ml.features` as the single
source of truth for observability gating, order-band integration, and
baseline-relative feature extraction.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zipfile

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import io as scipy_io
from scipy import signal
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.ml.features import (  # noqa: E402
    FEATURE_NAMES_BY_TIER,
    OBSERVABILITY_TIERS,
    STANDALONE_FEATURE_NAMES_BY_TIER,
    TIER_2X,
    TIER_3X,
    TIER_4X,
    TIER_MECHANISMS,
    OrderBandSummary,
    acceleration_psd_to_velocity_psd,
    extract_baseline_relative_features,
    extract_order_band_summary,
    extract_standalone_order_features,
    physics_rule_ranker,
)


ORDER_BAND_KEYS: tuple[str, ...] = (
    "sub",
    "0.5x",
    "1x",
    "1.5x",
    "2x",
    "2.5x",
    "3x",
    "4x",
)

TIER_USABLE_MULTIPLIER: dict[str, float] = {
    TIER_2X: 2.5,
    TIER_3X: 3.5,
    TIER_4X: 4.5,
}

MAFAULDA_FS_HZ = 50_000.0
BRITO_FS_HZ = 25_000.0
BRITO_NOMINAL_RPM = 1238.0
MENDELEY_V3_API = "https://data.mendeley.com/public-api/datasets/zx8pfhdtnb/files?version=3"


# ---------------------------------------------------------------------------
# Serialization Helpers: OrderBandSummary <-> Compact Parquet Rows
# ---------------------------------------------------------------------------


def summary_to_record(
    summary: OrderBandSummary,
    *,
    dataset: str,
    recording_id: str,
    physical_test_id: str,
    mechanism: str,
    raw_label: str,
    severity: str,
    channel: int,
    nominal_rpm: float,
    requested_tier: str,
    speed_band: str = "",
) -> dict[str, Any]:
    """Flatten an OrderBandSummary + metadata into a compact Parquet-friendly dict."""
    rec: dict[str, Any] = {
        "dataset": str(dataset),
        "recording_id": str(recording_id),
        "physical_test_id": str(physical_test_id),
        "mechanism": str(mechanism),
        "raw_label": str(raw_label),
        "severity": str(severity),
        "channel": int(channel),
        "nominal_rpm": float(nominal_rpm),
        "speed_band": str(speed_band or f"{int(round(nominal_rpm / 500.0) * 500)}rpm"),
        "requested_tier": str(requested_tier),
        "nominal_f1_hz": float(summary.nominal_f1_hz),
        "f1_refined_hz": float(summary.f1_refined_hz),
        "noise_floor_psd": float(summary.noise_floor_psd),
        "prominence_1x_db": float(summary.prominence_1x_db),
        "prominence_2x_db": (
            float(summary.prominence_2x_db) if summary.prominence_2x_db is not None else float("nan")
        ),
        "broadband_energy": float(summary.broadband_energy),
        "broadband_bin_count": int(summary.broadband_bin_count),
        "tier": str(summary.tier or ""),
        "df_hz": float(summary.df_hz),
        "f_usable_hz": float(summary.f_usable_hz),
        "f_min_hz": float(summary.f_min_hz),
        "spectral_entropy": float(summary.spectral_entropy),
    }
    for band in ORDER_BAND_KEYS:
        col_tag = band.replace(".", "_")
        rec[f"e_{col_tag}"] = float(summary.band_energies.get(band, 0.0))
        rec[f"m_{col_tag}"] = int(summary.band_bin_counts.get(band, 0))
    return rec


def record_to_summary(row: dict[str, Any] | pd.Series) -> OrderBandSummary:
    """Reconstruct an OrderBandSummary from a cached Parquet row."""
    band_energies: dict[str, float] = {}
    band_bin_counts: dict[str, int] = {}
    for band in ORDER_BAND_KEYS:
        col_tag = band.replace(".", "_")
        m_val = int(row[f"m_{col_tag}"])
        if m_val > 0 or float(row[f"e_{col_tag}"]) > 0.0:
            band_energies[band] = float(row[f"e_{col_tag}"])
            band_bin_counts[band] = m_val

    p2x = float(row["prominence_2x_db"])
    return OrderBandSummary(
        nominal_f1_hz=float(row["nominal_f1_hz"]),
        f1_refined_hz=float(row["f1_refined_hz"]),
        noise_floor_psd=float(row["noise_floor_psd"]),
        band_energies=band_energies,
        band_bin_counts=band_bin_counts,
        prominence_1x_db=float(row["prominence_1x_db"]),
        prominence_2x_db=p2x if math.isfinite(p2x) else None,
        broadband_energy=float(row["broadband_energy"]),
        tier=str(row["tier"]) or None,
        df_hz=float(row["df_hz"]),
        f_usable_hz=float(row["f_usable_hz"]),
        f_min_hz=float(row["f_min_hz"]),
        broadband_bin_count=int(row["broadband_bin_count"]),
        spectral_entropy=float(row["spectral_entropy"]),
    )


def aggregate_baseline_summaries(
    summaries: list[OrderBandSummary],
) -> OrderBandSummary:
    """Build a robust median reference OrderBandSummary from healthy baseline runs."""
    if not summaries:
        raise ValueError("Cannot aggregate empty list of baseline summaries.")
    ref = summaries[0]
    band_energies: dict[str, float] = {}
    band_bin_counts: dict[str, int] = {}
    all_bands = set().union(*(s.band_energies.keys() for s in summaries))
    for band in ORDER_BAND_KEYS:
        if band in all_bands:
            band_energies[band] = float(
                np.median([s.band_energies.get(band, 0.0) for s in summaries])
            )
            band_bin_counts[band] = int(
                round(np.median([s.band_bin_counts.get(band, 0) for s in summaries]))
            )

    p2x_vals = [s.prominence_2x_db for s in summaries if s.prominence_2x_db is not None]
    return OrderBandSummary(
        nominal_f1_hz=float(np.median([s.nominal_f1_hz for s in summaries])),
        f1_refined_hz=float(np.median([s.f1_refined_hz for s in summaries])),
        noise_floor_psd=float(np.median([s.noise_floor_psd for s in summaries])),
        band_energies=band_energies,
        band_bin_counts=band_bin_counts,
        prominence_1x_db=float(np.median([s.prominence_1x_db for s in summaries])),
        prominence_2x_db=float(np.median(p2x_vals)) if p2x_vals else None,
        broadband_energy=float(np.median([s.broadband_energy for s in summaries])),
        tier=ref.tier,
        df_hz=float(np.median([s.df_hz for s in summaries])),
        f_usable_hz=float(np.median([s.f_usable_hz for s in summaries])),
        f_min_hz=float(np.median([s.f_min_hz for s in summaries])),
        broadband_bin_count=int(round(np.median([s.broadband_bin_count for s in summaries]))),
        spectral_entropy=float(np.median([s.spectral_entropy for s in summaries])),
    )


# ---------------------------------------------------------------------------
# Real Dataset Ingestion: MAFAULDA (Kaggle) & Brito V3 (Mendeley)
# ---------------------------------------------------------------------------


def _parse_mafaulda_filename_f1_hz(stem: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)", stem)
    if not m:
        return None
    val = float(m.group(1))
    if val <= 0.0:
        return None
    return val / 60.0 if val > 150.0 else val


def _estimate_tachometer_f1_hz(
    tach: np.ndarray,
    fs_hz: float,
    nominal_f1_hz: float | None,
) -> float:
    """Estimate shaft rotation frequency (Hz) from pulse tachometer column 0."""
    sig = np.asarray(tach, dtype=np.float64)
    lo = float(np.percentile(sig, 5))
    hi = float(np.percentile(sig, 95))
    span = hi - lo
    if span > 1e-6:
        mid = lo + 0.55 * span
        above = sig > mid
        edges = np.flatnonzero(above[1:] & (~above[:-1]))
        # Debounce crossings closer than ~3 ms (>300 Hz unrealistic on bench rig)
        min_gap = max(int(0.003 * fs_hz), 1)
        clean_edges: list[int] = []
        for idx in edges:
            if not clean_edges or (int(idx) - clean_edges[-1]) >= min_gap:
                clean_edges.append(int(idx))
        if len(clean_edges) >= 4:
            dt_pulses = np.diff(clean_edges) / float(fs_hz)
            f_tach = float(1.0 / np.median(dt_pulses))
            if nominal_f1_hz is None or abs(f_tach - nominal_f1_hz) <= 0.12 * nominal_f1_hz:
                return f_tach

    if nominal_f1_hz is not None and nominal_f1_hz > 0.0:
        return float(nominal_f1_hz)

    freqs, psd = signal.welch(
        sig - float(np.mean(sig)),
        fs=fs_hz,
        nperseg=min(32768, len(sig)),
        scaling="density",
    )
    band = (freqs >= 8.0) & (freqs <= 120.0)
    idx = int(np.flatnonzero(band)[np.argmax(psd[band])])
    return float(freqs[idx])


def _read_numeric_csv(path: Path) -> np.ndarray:
    """Load CSV/TXT vibration file safely regardless of optional header or delimiter."""
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        first_line = handle.readline().strip()
    skip = 0
    if first_line and not re.match(r"^[+-]?\d", first_line):
        skip = 1
    delim = "," if "," in first_line else (";" if ";" in first_line else None)
    try:
        arr = np.loadtxt(path, delimiter=delim, skiprows=skip, dtype=np.float64)
    except Exception:
        df = pd.read_csv(path, sep=delim, header="infer" if skip else None)
        arr = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def ingest_mafaulda_to_summaries(
    mafaulda_root: Path,
    *,
    ood_bearing_limit: int = 60,
) -> pd.DataFrame:
    """Ingest MAFAULDA 50 kHz recordings into tier-specific OrderBandSummary rows."""
    csv_files = sorted(mafaulda_root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found under MAFAULDA path: {mafaulda_root}")

    rows: list[dict[str, Any]] = []
    ood_count = 0

    for idx, csv_path in enumerate(csv_files):
        parts_lower = [p.lower() for p in csv_path.relative_to(mafaulda_root).parts]
        joined = "/".join(parts_lower)

        if "normal" in parts_lower:
            mechanism, raw_label, severity = "normal", "normal", "0g"
        elif "imbalance" in parts_lower:
            mechanism, raw_label = "unbalance", "imbalance"
            severity = parts_lower[-2] if len(parts_lower) >= 2 else "unknown"
        elif "horizontal-misalignment" in joined:
            mechanism, raw_label = "misalignment", "horizontal-misalignment"
            severity = parts_lower[-2] if len(parts_lower) >= 2 else "unknown"
        elif "vertical-misalignment" in joined:
            mechanism, raw_label = "misalignment", "vertical-misalignment"
            severity = parts_lower[-2] if len(parts_lower) >= 2 else "unknown"
        elif "underhang" in parts_lower or "overhang" in parts_lower:
            if ood_count >= ood_bearing_limit:
                continue
            mechanism = "bearing_ood"
            raw_label = "/".join(parts_lower[:-1])
            severity = parts_lower[-2] if len(parts_lower) >= 2 else "bearing"
            ood_count += 1
        else:
            continue

        arr = _read_numeric_csv(csv_path)
        if arr.shape[1] < 7 or arr.shape[0] < 4096:
            continue

        f1_nom = _parse_mafaulda_filename_f1_hz(csv_path.stem)
        f1_hz = _estimate_tachometer_f1_hz(arr[:, 0], MAFAULDA_FS_HZ, f1_nom)
        rpm = f1_hz * 60.0
        rec_id = f"maf_{idx:05d}_{csv_path.stem}"
        speed_band = (
            "<25Hz"
            if f1_hz < 25.0
            else ("25-38Hz" if f1_hz < 38.0 else ("38-50Hz" if f1_hz < 50.0 else ">=50Hz"))
        )

        nperseg = min(32768, arr.shape[0])
        for ch in range(1, 7):  # accelerometer cols 1..6 (skip col 7 mic)
            sig = arr[:, ch] - float(np.mean(arr[:, ch]))
            freqs, psd_acc = signal.welch(
                sig,
                fs=MAFAULDA_FS_HZ,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
                detrend="constant",
                scaling="density",
                average="median",
            )
            psd_vel = acceleration_psd_to_velocity_psd(freqs, psd_acc)
            for tier in OBSERVABILITY_TIERS:
                f_usable = min(TIER_USABLE_MULTIPLIER[tier] * f1_hz, 0.45 * MAFAULDA_FS_HZ)
                summary = extract_order_band_summary(
                    freqs, psd_vel, nominal_rpm=rpm, f_usable_hz=f_usable, f_min_hz=2.0
                )
                rows.append(
                    summary_to_record(
                        summary,
                        dataset="MAFAULDA",
                        recording_id=rec_id,
                        physical_test_id=rec_id,
                        mechanism=mechanism,
                        raw_label=raw_label,
                        severity=severity,
                        channel=ch,
                        nominal_rpm=rpm,
                        requested_tier=tier,
                        speed_band=speed_band,
                    )
                )

    return pd.DataFrame(rows)


def download_brito_v3(brito_dir: Path) -> Path:
    """Download Brito et al. V3 zip archives via Mendeley public API into brito_dir."""
    brito_dir.mkdir(parents=True, exist_ok=True)
    existing_data = [
        p
        for p in brito_dir.rglob("*")
        if p.suffix.lower() in (".csv", ".txt", ".mat") and p.is_file()
    ]
    if existing_data:
        return brito_dir

    req = urllib.request.Request(
        MENDELEY_V3_API,
        headers={"User-Agent": "PhaseSight-ML-Pipeline/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Unable to query Mendeley public API automatically for Brito V3 "
            f"(10.17632/zx8pfhdtnb.3): {exc}.\n"
            f"Manual fallback: download the 4 condition ZIPs from "
            "https://data.mendeley.com/datasets/zx8pfhdtnb/3 into "
            f"{brito_dir} and re-run this cell."
        ) from exc

    entries = payload if isinstance(payload, list) else payload.get("data", [])
    if not entries:
        raise RuntimeError(f"Mendeley API returned zero file entries at {MENDELEY_V3_API}.")

    for item in entries:
        fname = str(item.get("filename") or item.get("name") or "archive.zip")
        cd = item.get("content_details") or {}
        dl_url = cd.get("download_url") or item.get("download_url")
        if not dl_url:
            file_id = item.get("id")
            if file_id:
                dl_url = f"https://data.mendeley.com/public-api/datasets/zx8pfhdtnb/files/{file_id}/downloaded?version=3"
        if not dl_url:
            continue
        out_file = brito_dir / fname
        if not out_file.exists():
            dl_req = urllib.request.Request(
                str(dl_url), headers={"User-Agent": "PhaseSight-ML-Pipeline/1.0"}
            )
            with urllib.request.urlopen(dl_req, timeout=120) as dl_resp:
                out_file.write_bytes(dl_resp.read())
        if out_file.suffix.lower() == ".zip":
            extract_dir = brito_dir / out_file.stem
            if not extract_dir.exists():
                with zipfile.ZipFile(out_file, "r") as zf:
                    zf.extractall(extract_dir)

    return brito_dir


def _extract_brito_matrix(path: Path) -> np.ndarray | None:
    """Inspect .mat/.csv/.txt dynamically and return shape (N, n_channels) floats."""
    suf = path.suffix.lower()
    if suf == ".mat":
        mat = scipy_io.loadmat(path)
        arrays = [
            np.asarray(v, dtype=np.float64)
            for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number)
        ]
        if not arrays:
            return None
        best = max(arrays, key=lambda a: a.size)
        if best.ndim == 1:
            best = best[:, None]
        elif best.shape[0] < best.shape[1]:
            best = best.T
        return best
    if suf in (".csv", ".txt", ".tsv"):
        arr = _read_numeric_csv(path)
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        # Drop strictly monotonic time column if column 0 looks like timestamps
        if arr.shape[1] >= 2 and arr.shape[0] > 100:
            d0 = np.diff(arr[:50, 0])
            if np.all(d0 > 0) and np.allclose(d0, float(np.median(d0)), rtol=0.05):
                arr = arr[:, 1:]
        return arr
    return None


def ingest_brito_to_summaries(brito_root: Path) -> pd.DataFrame:
    """Ingest Brito V3 25 kHz archives into tier-specific OrderBandSummary rows."""
    candidates = sorted(
        p
        for p in brito_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".csv", ".txt", ".tsv", ".mat")
    )
    if not candidates:
        raise FileNotFoundError(f"No .csv/.txt/.mat files found under Brito root: {brito_root}")

    rows: list[dict[str, Any]] = []
    f1_nom = BRITO_NOMINAL_RPM / 60.0

    for idx, fpath in enumerate(candidates):
        rel_str = "/".join(fpath.relative_to(brito_root).parts).lower()
        if "normal" in rel_str:
            mechanism = "normal"
        elif "unbalance" in rel_str or "imbalance" in rel_str:
            mechanism = "unbalance"
        elif "misalignment" in rel_str:
            mechanism = "misalignment"
        elif "looseness" in rel_str:
            mechanism = "looseness"
        else:
            continue

        m_test = re.search(r"test[_\s-]*0*([1-5])", rel_str, flags=re.IGNORECASE)
        if m_test:
            phys_test_id = f"Test {int(m_test.group(1)):02d}"
        else:
            m_num = re.search(r"(?:^|[_\s/-])0*([1-5])(?:[_\s/.-]|$)", fpath.stem)
            phys_test_id = f"Test {int(m_num.group(1)):02d}" if m_num else f"Test {idx % 5 + 1:02d}"

        arr = _extract_brito_matrix(fpath)
        if arr is None or arr.shape[0] < 2048 or arr.shape[1] < 1:
            continue

        n_ch = min(4, arr.shape[1])
        rec_id = f"brito_{mechanism}_{phys_test_id.replace(' ', '')}_{idx:04d}"
        nperseg = min(16384, arr.shape[0])

        for ch in range(1, n_ch + 1):
            sig = arr[:, ch - 1] - float(np.mean(arr[:, ch - 1]))
            freqs, psd_acc = signal.welch(
                sig,
                fs=BRITO_FS_HZ,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
                detrend="constant",
                scaling="density",
                average="median",
            )
            psd_vel = acceleration_psd_to_velocity_psd(freqs, psd_acc)
            for tier in OBSERVABILITY_TIERS:
                f_usable = min(TIER_USABLE_MULTIPLIER[tier] * f1_nom, 0.45 * BRITO_FS_HZ)
                summary = extract_order_band_summary(
                    freqs, psd_vel, nominal_rpm=BRITO_NOMINAL_RPM, f_usable_hz=f_usable, f_min_hz=2.0
                )
                rows.append(
                    summary_to_record(
                        summary,
                        dataset="BritoV3",
                        recording_id=rec_id,
                        physical_test_id=phys_test_id,
                        mechanism=mechanism,
                        raw_label=mechanism,
                        severity=phys_test_id,
                        channel=ch,
                        nominal_rpm=BRITO_NOMINAL_RPM,
                        requested_tier=tier,
                        speed_band="1238rpm",
                    )
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fast Physics-Grounded Synthetic Data Generator (for --synthetic-smoke)
# ---------------------------------------------------------------------------


def generate_synthetic_smoke_summaries(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic multi-dataset OrderBandSummary tables in < 1s for smoke tests.

    Dataset A mimics MAFAULDA (variable RPM 750..3000, normal/unbalance/misalignment +
    bearing_ood); Dataset B mimics Brito V3 (1238 RPM, 5 physical installations Test 01..05,
    normal/unbalance/misalignment/looseness, with an elevated static 2X structural
    resonance bias on standalone signals so baseline-relative normalization shines).
    """
    rng = np.random.default_rng(seed)
    freqs = np.arange(0.0, 260.0, 0.25, dtype=np.float64)

    def _synth_psd(
        f1: float,
        *,
        amp_1x: float,
        amp_2x: float,
        amp_3x: float,
        amp_4x: float,
        amp_half: float,
        amp_sub: float,
        floor: float,
        gain_bias: float = 1.0,
        f2x_structural_offset: float = 0.0,
    ) -> np.ndarray:
        psd = floor * rng.uniform(0.75, 1.25, size=len(freqs))
        for mult, amp in (
            (0.5, amp_half * 0.7),
            (1.0, amp_1x),
            (1.5, amp_half * 0.6),
            (2.0, amp_2x + f2x_structural_offset),
            (3.0, amp_3x),
            (4.0, amp_4x),
        ):
            center = mult * f1
            psd += amp * np.exp(-0.5 * ((freqs - center) / 0.35) ** 2)
        if amp_sub > 0.0:
            sub_center = 0.42 * f1
            psd += amp_sub * np.exp(-0.5 * ((freqs - sub_center) / 0.6) ** 2)
        return np.maximum(psd * gain_bias, 1e-12)

    # Dataset A (MAFAULDA-like)
    maf_rows: list[dict[str, Any]] = []
    speeds = [780.0, 1080.0, 1440.0, 1800.0, 2280.0, 2880.0]
    severities = {
        "unbalance": [("low", 2.2), ("mid", 4.5), ("high", 8.0)],
        "misalignment": [("0.5mm", 2.0), ("1.0mm", 4.2), ("2.0mm", 7.5)],
    }

    rec_counter = 0
    for rpm in speeds:
        f1 = rpm / 60.0
        speed_band = (
            "<25Hz"
            if f1 < 25.0
            else ("25-38Hz" if f1 < 38.0 else ("38-50Hz" if f1 < 50.0 else ">=50Hz"))
        )
        for ch in range(1, 5):
            ch_gain = 1.0 + 0.3 * ch
            # Normal baseline per speed + channel
            rec_counter += 1
            n_psd = _synth_psd(
                f1,
                amp_1x=0.10,
                amp_2x=0.015,
                amp_3x=0.004,
                amp_4x=0.002,
                amp_half=0.001,
                amp_sub=0.001,
                floor=1e-4,
                gain_bias=ch_gain,
            )
            for tier in OBSERVABILITY_TIERS:
                s = extract_order_band_summary(
                    freqs, n_psd, nominal_rpm=rpm, f_usable_hz=TIER_USABLE_MULTIPLIER[tier] * f1
                )
                maf_rows.append(
                    summary_to_record(
                        s,
                        dataset="MAFAULDA",
                        recording_id=f"maf_n_{int(rpm)}_{rec_counter}",
                        physical_test_id=f"maf_n_{int(rpm)}",
                        mechanism="normal",
                        raw_label="normal",
                        severity="0g",
                        channel=ch,
                        nominal_rpm=rpm,
                        requested_tier=tier,
                        speed_band=speed_band,
                    )
                )

            # Unbalance & Misalignment runs
            for mech, sev_list in severities.items():
                for sev_name, sev_mult in sev_list:
                    rec_counter += 1
                    rid = f"maf_{mech[:3]}_{int(rpm)}_{sev_name}_{rec_counter}"
                    for trial in range(2):
                        dir_boost = 1.6 if (mech == "misalignment" and ch in (1, 3)) else 1.0
                        if mech == "unbalance":
                            psd = _synth_psd(
                                f1,
                                amp_1x=0.10 * sev_mult * rng.uniform(0.85, 1.25),
                                amp_2x=0.018 * (1.0 + 0.1 * sev_mult) * rng.uniform(0.8, 1.2),
                                amp_3x=0.005 * rng.uniform(0.8, 1.3),
                                amp_4x=0.003 * rng.uniform(0.8, 1.2),
                                amp_half=0.001,
                                amp_sub=0.0015,
                                floor=1e-4 * rng.uniform(0.9, 1.15),
                                gain_bias=ch_gain,
                            )
                        else:
                            psd = _synth_psd(
                                f1,
                                amp_1x=0.12 * (1.0 + 0.15 * sev_mult) * rng.uniform(0.8, 1.2),
                                amp_2x=0.020 * (2.5 * sev_mult * dir_boost) * rng.uniform(0.8, 1.25),
                                amp_3x=0.007 * (1.2 * sev_mult) * rng.uniform(0.8, 1.2),
                                amp_4x=0.004 * (0.8 * sev_mult),
                                amp_half=0.0015,
                                amp_sub=0.0015,
                                floor=1e-4 * rng.uniform(0.9, 1.2),
                                gain_bias=ch_gain,
                            )
                        for tier in OBSERVABILITY_TIERS:
                            s = extract_order_band_summary(
                                freqs,
                                psd,
                                nominal_rpm=rpm,
                                f_usable_hz=TIER_USABLE_MULTIPLIER[tier] * f1,
                            )
                            maf_rows.append(
                                summary_to_record(
                                    s,
                                    dataset="MAFAULDA",
                                    recording_id=f"{rid}_t{trial}",
                                    physical_test_id=rid,
                                    mechanism=mech,
                                    raw_label=mech,
                                    severity=sev_name,
                                    channel=ch,
                                    nominal_rpm=rpm,
                                    requested_tier=tier,
                                    speed_band=speed_band,
                                )
                            )

            # Bearing OOD faults (high broadband + sub-synchronous + weak/non-harmonic tone)
            if ch <= 2:
                rec_counter += 1
                ood_psd = _synth_psd(
                    f1,
                    amp_1x=0.11 * rng.uniform(0.9, 1.1),
                    amp_2x=0.02 * rng.uniform(0.8, 1.2),
                    amp_3x=0.008 * rng.uniform(0.8, 1.2),
                    amp_4x=0.006,
                    amp_half=0.003,
                    amp_sub=0.08 * rng.uniform(0.8, 1.4),
                    floor=0.008 * rng.uniform(0.8, 1.3),
                    gain_bias=ch_gain,
                )
                for tier in OBSERVABILITY_TIERS:
                    s = extract_order_band_summary(
                        freqs, ood_psd, nominal_rpm=rpm, f_usable_hz=TIER_USABLE_MULTIPLIER[tier] * f1
                    )
                    maf_rows.append(
                        summary_to_record(
                            s,
                            dataset="MAFAULDA",
                            recording_id=f"maf_brg_{int(rpm)}_{rec_counter}",
                            physical_test_id=f"maf_brg_{int(rpm)}",
                            mechanism="bearing_ood",
                            raw_label="underhang_outer_race",
                            severity="20g",
                            channel=ch,
                            nominal_rpm=rpm,
                            requested_tier=tier,
                            speed_band=speed_band,
                        )
                    )

    # Dataset B (Brito-like: 5 installations, structural 2X resonance shifts standalone ratio)
    brito_rows: list[dict[str, Any]] = []
    f1_brito = BRITO_NOMINAL_RPM / 60.0
    for test_idx in range(1, 6):
        phys_id = f"Test {test_idx:02d}"
        inst_scale = 0.7 + 0.25 * test_idx
        for mech in ("normal", "unbalance", "misalignment", "looseness"):
            for win_idx in range(3):
                rid = f"brito_{mech}_{test_idx}_{win_idx}"
                for ch in range(1, 5):
                    # High baseline 2X resonance (~0.12) breaks standalone classifiers cross-dataset!
                    structural_2x = 0.12 * inst_scale
                    if mech == "normal":
                        psd = _synth_psd(
                            f1_brito,
                            amp_1x=0.14 * inst_scale * rng.uniform(0.92, 1.08),
                            amp_2x=0.01 * rng.uniform(0.9, 1.1),
                            amp_3x=0.005,
                            amp_4x=0.003,
                            amp_half=0.001,
                            amp_sub=0.001,
                            floor=1.5e-4 * rng.uniform(0.9, 1.1),
                            f2x_structural_offset=structural_2x,
                        )
                    elif mech == "unbalance":
                        psd = _synth_psd(
                            f1_brito,
                            amp_1x=0.14 * inst_scale * rng.uniform(4.0, 6.5),
                            amp_2x=0.015 * rng.uniform(0.9, 1.3),
                            amp_3x=0.006,
                            amp_4x=0.003,
                            amp_half=0.0012,
                            amp_sub=0.0012,
                            floor=1.6e-4,
                            f2x_structural_offset=structural_2x,
                        )
                    elif mech == "misalignment":
                        dir_scale = 1.5 if ch in (2, 4) else 0.9
                        psd = _synth_psd(
                            f1_brito,
                            amp_1x=0.14 * inst_scale * rng.uniform(1.1, 1.6),
                            amp_2x=0.01 * rng.uniform(1.0, 1.2) + 0.55 * inst_scale * dir_scale * rng.uniform(0.85, 1.3),
                            amp_3x=0.018 * inst_scale * rng.uniform(0.8, 1.3),
                            amp_4x=0.006 * inst_scale,
                            amp_half=0.0015,
                            amp_sub=0.0015,
                            floor=1.7e-4,
                            f2x_structural_offset=structural_2x,
                        )
                    else:  # looseness
                        psd = _synth_psd(
                            f1_brito,
                            amp_1x=0.14 * inst_scale * rng.uniform(1.2, 1.8),
                            amp_2x=0.08 * inst_scale * rng.uniform(0.8, 1.3),
                            amp_3x=0.09 * inst_scale * rng.uniform(0.9, 1.4),
                            amp_4x=0.05 * inst_scale * rng.uniform(0.9, 1.3),
                            amp_half=0.045 * inst_scale * rng.uniform(0.85, 1.35),
                            amp_sub=0.020 * inst_scale,
                            floor=9e-4 * rng.uniform(0.85, 1.25),
                            f2x_structural_offset=structural_2x,
                        )
                    for tier in OBSERVABILITY_TIERS:
                        s = extract_order_band_summary(
                            freqs,
                            psd,
                            nominal_rpm=BRITO_NOMINAL_RPM,
                            f_usable_hz=TIER_USABLE_MULTIPLIER[tier] * f1_brito,
                        )
                        brito_rows.append(
                            summary_to_record(
                                s,
                                dataset="BritoV3",
                                recording_id=rid,
                                physical_test_id=phys_id,
                                mechanism=mech,
                                raw_label=mech,
                                severity=phys_id,
                                channel=ch,
                                nominal_rpm=BRITO_NOMINAL_RPM,
                                requested_tier=tier,
                                speed_band="1238rpm",
                            )
                        )

    return pd.DataFrame(maf_rows), pd.DataFrame(brito_rows)


# ---------------------------------------------------------------------------
# Pairing & Feature Matrix Construction (Strict Zero-Leakage)
# ---------------------------------------------------------------------------


def build_mafaulda_feature_table(
    df_summaries: pd.DataFrame,
    tier: str,
    *,
    feature_mode: str,
    include_ood: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build MAFAULDA feature rows by pairing each fault with closest-RPM same-channel normal."""
    sub = df_summaries[df_summaries["requested_tier"] == tier].copy()
    normals = sub[sub["mechanism"] == "normal"]
    target_mechs = ("unbalance", "misalignment", "bearing_ood") if include_ood else ("unbalance", "misalignment")
    faults = sub[sub["mechanism"].isin(target_mechs)]

    normal_lookup: dict[int, tuple[np.ndarray, list[OrderBandSummary]]] = {}
    for ch, grp in normals.groupby("channel"):
        rpms = grp["nominal_rpm"].to_numpy(dtype=np.float64)
        sums = [record_to_summary(row) for _, row in grp.iterrows()]
        normal_lookup[int(ch)] = (rpms, sums)

    feat_cols = list(
        FEATURE_NAMES_BY_TIER[tier]
        if feature_mode == "baseline_relative"
        else STANDALONE_FEATURE_NAMES_BY_TIER[tier]
    )

    feat_rows: list[dict[str, float]] = []
    meta_rows: list[dict[str, Any]] = []
    for _, row in faults.iterrows():
        ch = int(row["channel"])
        if ch not in normal_lookup:
            continue
        rpms_arr, norm_sums = normal_lookup[ch]
        best_i = int(np.argmin(np.abs(rpms_arr - float(row["nominal_rpm"]))))
        cur_sum = record_to_summary(row)
        base_sum = norm_sums[best_i]

        if feature_mode == "baseline_relative":
            feats = extract_baseline_relative_features(cur_sum, base_sum, tier)
        else:
            feats = extract_standalone_order_features(cur_sum, tier)

        feat_rows.append(feats)
        meta_rows.append(
            {
                "recording_id": row["recording_id"],
                "physical_test_id": row["physical_test_id"],
                "mechanism": row["mechanism"],
                "severity": row["severity"],
                "channel": ch,
                "nominal_rpm": float(row["nominal_rpm"]),
                "speed_band": row["speed_band"],
            }
        )

    return pd.DataFrame(feat_rows)[feat_cols], pd.DataFrame(meta_rows)


def build_brito_fold_feature_tables(
    df_summaries: pd.DataFrame,
    tier: str,
    *,
    train_tests: list[str],
    eval_tests: list[str],
    feature_mode: str,
    allowed_mechanisms: tuple[str, ...] = ("unbalance", "misalignment", "looseness"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct Brito train & eval feature tables using ONLY train-fold Normal baselines."""
    sub = df_summaries[df_summaries["requested_tier"] == tier].copy()
    train_normals = sub[
        (sub["mechanism"] == "normal") & (sub["physical_test_id"].isin(train_tests))
    ]
    if train_normals.empty:
        raise ValueError(f"No training-fold Normal baselines found in tests: {train_tests}")

    # Aggregate median Normal baseline per channel strictly from training installations
    base_by_ch: dict[int, OrderBandSummary] = {}
    for ch, grp in train_normals.groupby("channel"):
        base_by_ch[int(ch)] = aggregate_baseline_summaries(
            [record_to_summary(r) for _, r in grp.iterrows()]
        )
    fallback_base = aggregate_baseline_summaries(list(base_by_ch.values()))

    feat_cols = list(
        FEATURE_NAMES_BY_TIER[tier]
        if feature_mode == "baseline_relative"
        else STANDALONE_FEATURE_NAMES_BY_TIER[tier]
    )

    def _featurize(test_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        subset = sub[
            (sub["mechanism"].isin(allowed_mechanisms)) & (sub["physical_test_id"].isin(test_ids))
        ]
        f_list: list[dict[str, float]] = []
        m_list: list[dict[str, Any]] = []
        for _, row in subset.iterrows():
            ch = int(row["channel"])
            base_sum = base_by_ch.get(ch, fallback_base)
            cur_sum = record_to_summary(row)
            if feature_mode == "baseline_relative":
                feats = extract_baseline_relative_features(cur_sum, base_sum, tier)
            else:
                feats = extract_standalone_order_features(cur_sum, tier)
            f_list.append(feats)
            m_list.append(
                {
                    "recording_id": row["recording_id"],
                    "physical_test_id": row["physical_test_id"],
                    "mechanism": row["mechanism"],
                    "channel": ch,
                }
            )
        return pd.DataFrame(f_list)[feat_cols], pd.DataFrame(m_list)

    x_tr, m_tr = _featurize(train_tests)
    x_ev, m_ev = _featurize(eval_tests)
    return x_tr, m_tr, x_ev, m_ev


# ---------------------------------------------------------------------------
# Models, Evaluation, Support Gates & Abstention
# ---------------------------------------------------------------------------


def _standalone_rule_proba(row: pd.Series, mechanisms: list[str]) -> dict[str, float]:
    """Physics ratio fallback rule strictly for standalone-feature ablation."""
    r2 = float(row.get("ratio_2x_1x_db", -20.0))
    r3 = float(row.get("ratio_3x_1x_db", -25.0))
    rh = float(row.get("ratio_half_1x_db", -25.0))
    raw = {
        "unbalance": max(-r2 - 6.0, 0.0),
        "misalignment": max(r2 + 10.0, 0.0),
        "looseness": max(r3 + 12.0, 0.0) + max(rh + 12.0, 0.0),
    }
    logits = np.array([raw[m] / 4.0 for m in mechanisms], dtype=np.float64)
    logits -= float(np.max(logits))
    ex = np.exp(logits)
    probs = ex / float(np.sum(ex))
    return {m: float(p) for m, p in zip(mechanisms, probs)}


def predict_physics_rule(
    X_df: pd.DataFrame,
    class_names: list[str],
    tier: str,
    feature_mode: str,
) -> np.ndarray:
    """Vectorized probability predictions for the deterministic physics rule baseline."""
    rows: list[list[float]] = []
    for _, row in X_df.iterrows():
        scores = (
            physics_rule_ranker(row.to_dict(), tier)
            if feature_mode == "baseline_relative"
            else _standalone_rule_proba(row, TIER_MECHANISMS[tier])
        )
        probs = np.array([scores.get(c, 0.0) for c in class_names], dtype=np.float64)
        s = float(np.sum(probs))
        probs = probs / s if s > 0.0 else np.full(len(class_names), 1.0 / len(class_names))
        rows.append(probs.tolist())
    return np.asarray(rows, dtype=np.float64)


def make_ml_estimators() -> dict[str, Callable[[], Any]]:
    """Construct the 3 learned comparator estimators matching Colab spec."""
    return {
        "LogisticRegression": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RBF-SVM": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=1.0,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=42,
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "ShallowLightGBM": lambda: lgb.LGBMClassifier(
            max_depth=3,
            num_leaves=7,
            n_estimators=80,
            min_child_samples=30,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        ),
    }


def _fit_and_predict_proba(
    model_name: str,
    factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    class_names: list[str],
    tier: str,
    feature_mode: str,
) -> tuple[Any, np.ndarray]:
    if model_name == "PhysicsRule":
        return None, predict_physics_rule(X_eval, class_names, tier, feature_mode)

    le = LabelEncoder()
    le.fit(class_names)
    y_idx = le.transform(y_train)
    est = factory()
    est.fit(X_train.to_numpy(dtype=np.float64), y_idx)
    raw_proba = est.predict_proba(X_eval.to_numpy(dtype=np.float64))

    # Align probabilities cleanly onto canonical class_names order
    aligned = np.zeros((len(X_eval), len(class_names)), dtype=np.float64)
    present_classes = list(est.classes_) if hasattr(est, "classes_") else list(range(len(class_names)))
    for col_i, cls_idx in enumerate(present_classes):
        cls_name = le.inverse_transform([int(cls_idx)])[0]
        target_i = class_names.index(cls_name)
        aligned[:, target_i] = raw_proba[:, col_i]
    row_sums = np.sum(aligned, axis=1, keepdims=True)
    aligned = np.where(row_sums > 0.0, aligned / np.maximum(row_sums, 1e-12), 1.0 / len(class_names))
    return (est, le), aligned


def _score_predictions(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
) -> dict[str, float]:
    y_pred = np.array([class_names[int(i)] for i in np.argmax(proba, axis=1)])
    labels_idx = np.array([class_names.index(y) for y in y_true])
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0))
    ll = float(log_loss(labels_idx, np.clip(proba, 1e-7, 1.0 - 1e-7), labels=list(range(len(class_names)))))
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": f1,
        "log_loss": ll,
    }


def fit_empirical_feature_support(
    X_train: pd.DataFrame,
    groups: np.ndarray | pd.Series,
    *,
    pad_iqr: float = 1.5,
) -> dict[str, dict[str, float]]:
    """Compute per-feature empirical support quantiles across independent training groups."""
    grouped = X_train.assign(_grp=np.asarray(groups)).groupby("_grp").median(numeric_only=True)
    support_source = grouped if len(grouped) >= 4 else X_train
    support: dict[str, dict[str, float]] = {}
    for col in X_train.columns:
        vals = support_source[col].to_numpy(dtype=np.float64)
        q01, q25, q50, q75, q99 = np.percentile(vals, [1, 25, 50, 75, 99])
        iqr = float(max(q75 - q25, 1.0))
        support[col] = {
            "q01": float(q01),
            "q25": float(q25),
            "q50": float(q50),
            "q75": float(q75),
            "q99": float(q99),
            "iqr": iqr,
            "low_fence": float(q01 - pad_iqr * iqr),
            "high_fence": float(q99 + pad_iqr * iqr),
        }
    return support


def evaluate_abstention_gate(
    X_df: pd.DataFrame,
    proba: np.ndarray,
    support: dict[str, dict[str, float]],
    *,
    min_margin: float = 0.25,
    max_norm_entropy: float = 0.85,
) -> list[dict[str, Any]]:
    """Apply entropy/margin + empirical robust-support gate for OOD abstention."""
    k = proba.shape[1]
    max_ent = math.log(max(k, 2))
    out: list[dict[str, Any]] = []

    for i in range(len(X_df)):
        p = np.clip(proba[i], 1e-12, 1.0)
        p = p / float(np.sum(p))
        p_sorted = np.sort(p)[::-1]
        margin = float(p_sorted[0] - p_sorted[1]) if k >= 2 else float(p_sorted[0])
        norm_ent = float(-np.sum(p * np.log(p)) / max_ent) if max_ent > 0 else 0.0

        row = X_df.iloc[i]
        ood_feats: list[str] = []
        for col, bounds in support.items():
            if col == "elevated_harmonic_count":
                continue
            val = float(row[col])
            if val < bounds["low_fence"] or val > bounds["high_fence"]:
                ood_feats.append(f"{col}={val:.2f}")

        reasons: list[str] = []
        if ood_feats:
            reasons.append(f"out_of_support({', '.join(ood_feats[:2])})")
        if margin < min_margin:
            reasons.append(f"low_margin({margin:.2f}<{min_margin:.2f})")
        if norm_ent > max_norm_entropy:
            reasons.append(f"high_entropy({norm_ent:.2f}>{max_norm_entropy:.2f})")

        out.append(
            {
                "abstained": len(reasons) > 0,
                "reason": "; ".join(reasons) if reasons else "confident_in_distribution",
                "margin": margin,
                "norm_entropy": norm_ent,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Experiments 1, 2 & Export
# ---------------------------------------------------------------------------


def _assign_paired_severity_groups(meta_df: pd.DataFrame, n_folds: int = 3) -> np.ndarray:
    """Assign each (mechanism, severity) pair to balanced folds without recording/severity leak."""
    def _sev_sort_key(val: str) -> tuple[float, str]:
        m = re.search(r"(\d+(?:\.\d+)?)", str(val))
        return (float(m.group(1)) if m else float("inf"), str(val))

    mapping: dict[tuple[str, str], int] = {}
    for mech, grp in meta_df.groupby("mechanism"):
        sevs = sorted(grp["severity"].astype(str).unique(), key=_sev_sort_key)
        for i, sv in enumerate(sevs):
            mapping[(str(mech), sv)] = i % max(min(n_folds, len(sevs)), 1)

    return np.array(
        [mapping[(str(r["mechanism"]), str(r["severity"]))] for _, r in meta_df.iterrows()],
        dtype=int,
    )


def run_experiment_1_shootout(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
) -> dict[str, Any]:
    """Experiment 1: Leakage-free within-dataset 4 Models x 2 Feature Sets shootout."""
    results: dict[str, Any] = {"mafaulda_speed_cv": [], "mafaulda_severity_cv": [], "brito_loocv": []}
    model_factories: dict[str, Any] = {"PhysicsRule": None, **make_ml_estimators()}

    # 1A & 1B: MAFAULDA TIER_2X (Unbalance vs Misalignment)
    maf_classes = ["unbalance", "misalignment"]
    for fmode in ("baseline_relative", "standalone"):
        X_m, meta_m = build_mafaulda_feature_table(maf_df, TIER_2X, feature_mode=fmode)
        y_m = meta_m["mechanism"].to_numpy()
        rec_groups = meta_m["recording_id"].to_numpy()

        # (a) Speed-band holdout (grouped cleanly by speed band; enforce no recording leak)
        for m_name, fac in model_factories.items():
            speed_bands = sorted(meta_m["speed_band"].unique())
            all_probs = np.zeros((len(X_m), len(maf_classes)), dtype=np.float64)
            covered = np.zeros(len(X_m), dtype=bool)
            for sb in speed_bands:
                te_mask = (meta_m["speed_band"] == sb).to_numpy()
                tr_mask = ~te_mask
                if len(np.unique(y_m[tr_mask])) < 2 or np.sum(te_mask) == 0:
                    continue
                _, probs = _fit_and_predict_proba(
                    m_name, fac, X_m.iloc[tr_mask], y_m[tr_mask], X_m.iloc[te_mask], maf_classes, TIER_2X, fmode
                )
                all_probs[te_mask] = probs
                covered[te_mask] = True
            sc = _score_predictions(y_m[covered], all_probs[covered], maf_classes)
            results["mafaulda_speed_cv"].append(
                {"model": m_name, "feature_mode": fmode, **sc, "n_eval": int(np.sum(covered))}
            )

        # (b) Severity-level holdout (paired across mechanisms; zero shared recording IDs)
        sev_folds = _assign_paired_severity_groups(meta_m, n_folds=3)
        unique_folds = sorted(set(sev_folds.tolist()))
        for m_name, fac in model_factories.items():
            all_probs = np.zeros((len(X_m), len(maf_classes)), dtype=np.float64)
            covered = np.zeros(len(X_m), dtype=bool)
            for fld in unique_folds:
                te_mask = sev_folds == fld
                tr_mask = ~te_mask
                if len(np.unique(y_m[tr_mask])) < 2 or not np.any(te_mask):
                    continue
                _, probs = _fit_and_predict_proba(
                    m_name, fac, X_m.iloc[tr_mask], y_m[tr_mask], X_m.iloc[te_mask], maf_classes, TIER_2X, fmode
                )
                all_probs[te_mask] = probs
                covered[te_mask] = True
            sc = _score_predictions(y_m[covered], all_probs[covered], maf_classes)
            results["mafaulda_severity_cv"].append(
                {
                    "model": m_name,
                    "feature_mode": fmode,
                    **sc,
                    "n_eval": int(np.sum(covered)),
                    "n_recordings": int(len(np.unique(rec_groups))),
                }
            )

    # 1C: Brito V3 TIER_3X Strict Leave-One-Physical-Test-Out CV (Test 01..05)
    brito_classes = ["unbalance", "misalignment", "looseness"]
    all_tests = sorted(
        t for t in brito_df["physical_test_id"].unique() if not brito_df[brito_df["physical_test_id"] == t].empty
    )
    for fmode in ("baseline_relative", "standalone"):
        for m_name, fac in model_factories.items():
            fold_details: list[dict[str, Any]] = []
            oof_y: list[str] = []
            oof_probs: list[np.ndarray] = []
            inst_y: list[str] = []
            inst_probs: list[np.ndarray] = []

            for held_out in all_tests:
                train_tests = [t for t in all_tests if t != held_out]
                X_tr, m_tr, X_ev, m_ev = build_brito_fold_feature_tables(
                    brito_df, TIER_3X, train_tests=train_tests, eval_tests=[held_out], feature_mode=fmode
                )
                if X_tr.empty or X_ev.empty:
                    continue
                _, probs = _fit_and_predict_proba(
                    m_name, fac, X_tr, m_tr["mechanism"].to_numpy(), X_ev, brito_classes, TIER_3X, fmode
                )
                y_ev = m_ev["mechanism"].to_numpy()
                sc_fold = _score_predictions(y_ev, probs, brito_classes)
                fold_details.append({"held_out_test": held_out, **sc_fold, "n_channels": len(y_ev)})
                oof_y.extend(y_ev.tolist())
                oof_probs.append(probs)

                # Installation-level aggregation (mean proba per physical_test_id x true class)
                for mech_cls in brito_classes:
                    mask_cls = y_ev == mech_cls
                    if np.any(mask_cls):
                        inst_y.append(mech_cls)
                        inst_probs.append(np.mean(probs[mask_cls], axis=0))

            if oof_probs:
                sc_all = _score_predictions(np.array(oof_y), np.vstack(oof_probs), brito_classes)
                sc_inst = _score_predictions(np.array(inst_y), np.vstack(inst_probs), brito_classes)
                results["brito_loocv"].append(
                    {
                        "model": m_name,
                        "feature_mode": fmode,
                        **sc_all,
                        "installation_macro_f1": sc_inst["macro_f1"],
                        "installation_accuracy": sc_inst["accuracy"],
                        "n_installations_per_class": len(all_tests),
                        "per_fold": fold_details,
                    }
                )

    return results


def run_experiment_2_transfer_and_ood(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
) -> dict[str, Any]:
    """Experiment 2: Shared-class zero-shot transfer (MAFAULDA <-> Brito) + OOD abstention."""
    shared_classes = ["unbalance", "misalignment"]
    model_factories: dict[str, Any] = {"PhysicsRule": None, **make_ml_estimators()}
    brito_tests = sorted(brito_df["physical_test_id"].unique())
    mid_split = max(len(brito_tests) // 2, 1)
    # Normal baselines come cleanly from training normal subset when evaluating reverse/forward
    brito_norm_tests = brito_tests

    transfer_rows: list[dict[str, Any]] = []
    ood_audit: dict[str, Any] = {}

    for fmode in ("baseline_relative", "standalone"):
        X_maf, m_maf = build_mafaulda_feature_table(maf_df, TIER_2X, feature_mode=fmode)
        X_maf_all, m_maf_all = build_mafaulda_feature_table(
            maf_df, TIER_2X, feature_mode=fmode, include_ood=True
        )
        # Brito binary (unbalance vs misalignment), using independent Normal pool
        X_bri_bin, m_bri_bin, _, _ = build_brito_fold_feature_tables(
            brito_df,
            TIER_2X,
            train_tests=brito_norm_tests,
            eval_tests=brito_norm_tests,
            feature_mode=fmode,
            allowed_mechanisms=("unbalance", "misalignment"),
        )
        # Also prepare unseen Brito Looseness in TIER_2X feature space for OOD gate audit
        X_bri_loo, m_bri_loo, _, _ = build_brito_fold_feature_tables(
            brito_df,
            TIER_2X,
            train_tests=brito_norm_tests[:mid_split] if mid_split >= 1 else brito_norm_tests,
            eval_tests=brito_norm_tests,
            feature_mode=fmode,
            allowed_mechanisms=("looseness",),
        )

        for m_name, fac in model_factories.items():
            # Direction 1: MAFAULDA -> Brito
            _, p_m2b = _fit_and_predict_proba(
                m_name, fac, X_maf, m_maf["mechanism"].to_numpy(), X_bri_bin, shared_classes, TIER_2X, fmode
            )
            sc_m2b = _score_predictions(m_bri_bin["mechanism"].to_numpy(), p_m2b, shared_classes)
            transfer_rows.append(
                {"direction": "MAFAULDA -> Brito", "model": m_name, "feature_mode": fmode, **sc_m2b}
            )

            # Direction 2: Brito -> MAFAULDA
            _, p_b2m = _fit_and_predict_proba(
                m_name, fac, X_bri_bin, m_bri_bin["mechanism"].to_numpy(), X_maf, shared_classes, TIER_2X, fmode
            )
            sc_b2m = _score_predictions(m_maf["mechanism"].to_numpy(), p_b2m, shared_classes)
            transfer_rows.append(
                {"direction": "Brito -> MAFAULDA", "model": m_name, "feature_mode": fmode, **sc_b2m}
            )

            # OOD & Abstention evaluation on BaselineRelative ShallowLightGBM & LogisticRegression
            if fmode == "baseline_relative" and m_name in ("LogisticRegression", "ShallowLightGBM"):
                support = fit_empirical_feature_support(X_maf, m_maf["speed_band"], pad_iqr=1.5)
                ood_brg_mask = (m_maf_all["mechanism"] == "bearing_ood").to_numpy()
                X_brg_ood = X_maf_all.iloc[ood_brg_mask].reset_index(drop=True)

                _, p_id = _fit_and_predict_proba(
                    m_name, fac, X_maf, m_maf["mechanism"].to_numpy(), X_bri_bin, shared_classes, TIER_2X, fmode
                )
                _, p_brg = _fit_and_predict_proba(
                    m_name, fac, X_maf, m_maf["mechanism"].to_numpy(), X_brg_ood, shared_classes, TIER_2X, fmode
                )
                _, p_loo = _fit_and_predict_proba(
                    m_name, fac, X_maf, m_maf["mechanism"].to_numpy(), X_bri_loo, shared_classes, TIER_2X, fmode
                )

                gates_id = evaluate_abstention_gate(X_bri_bin, p_id, support)
                gates_brg = evaluate_abstention_gate(X_brg_ood, p_brg, support)
                gates_loo = evaluate_abstention_gate(X_bri_loo, p_loo, support)

                retained_mask = np.array([not g["abstained"] for g in gates_id])
                retained_acc = (
                    float(
                        _score_predictions(
                            m_bri_bin["mechanism"].to_numpy()[retained_mask],
                            p_id[retained_mask],
                            shared_classes,
                        )["accuracy"]
                    )
                    if np.any(retained_mask)
                    else 0.0
                )
                ood_audit[m_name] = {
                    "in_dist_retention_rate": float(np.mean(retained_mask)),
                    "retained_in_dist_accuracy": retained_acc,
                    "bearing_ood_rejection_rate": float(np.mean([g["abstained"] for g in gates_brg])) if gates_brg else 0.0,
                    "unseen_looseness_rejection_rate": float(np.mean([g["abstained"] for g in gates_loo])) if gates_loo else 0.0,
                }

    return {"cross_dataset_transfer": transfer_rows, "ood_abstention": ood_audit}


def train_and_export_artifacts(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Fit per-tier BaselineRelative fault rankers and export .joblib + model_card.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    factories = make_ml_estimators()

    # Select top learned model on BaselineRelative LOOCV (Brito TIER_3X macro-F1 / MAFAULDA)
    brito_rel = [r for r in exp1["brito_loocv"] if r["feature_mode"] == "baseline_relative" and r["model"] != "PhysicsRule"]
    winner_name = (
        max(brito_rel, key=lambda r: (r["macro_f1"], r["accuracy"]))["model"]
        if brito_rel
        else "LogisticRegression"
    )
    winner_factory = factories[winner_name]

    brito_tests = sorted(brito_df["physical_test_id"].unique())
    tier_bundles: dict[str, Any] = {}
    audit_predictions: list[dict[str, Any]] = []
    latencies_ms: dict[str, float] = {}

    for tier in OBSERVABILITY_TIERS:
        classes = list(TIER_MECHANISMS[tier])
        if tier == TIER_2X:
            X_maf, m_maf = build_mafaulda_feature_table(maf_df, tier, feature_mode="baseline_relative")
            X_bri, m_bri, _, _ = build_brito_fold_feature_tables(
                brito_df,
                tier,
                train_tests=brito_tests,
                eval_tests=brito_tests,
                feature_mode="baseline_relative",
                allowed_mechanisms=("unbalance", "misalignment"),
            )
            X_train = pd.concat([X_maf, X_bri], ignore_index=True)
            y_train = np.concatenate([m_maf["mechanism"].to_numpy(), m_bri["mechanism"].to_numpy()])
            groups = np.concatenate([m_maf["speed_band"].to_numpy(), m_bri["physical_test_id"].to_numpy()])
            eval_df = X_bri
            eval_meta = m_bri
        else:
            X_train, m_train, _, _ = build_brito_fold_feature_tables(
                brito_df,
                tier,
                train_tests=brito_tests,
                eval_tests=brito_tests,
                feature_mode="baseline_relative",
                allowed_mechanisms=("unbalance", "misalignment", "looseness"),
            )
            y_train = m_train["mechanism"].to_numpy()
            groups = m_train["physical_test_id"].to_numpy()
            eval_df = X_train
            eval_meta = m_train

        fitted, proba = _fit_and_predict_proba(
            winner_name, winner_factory, X_train, y_train, eval_df, classes, tier, "baseline_relative"
        )
        est, le = fitted
        support = fit_empirical_feature_support(X_train, groups, pad_iqr=1.5)
        gates = evaluate_abstention_gate(eval_df, proba, support)

        # Measure per-sample CPU inference latency
        one_row = eval_df.iloc[[0]].to_numpy(dtype=np.float64)
        t0 = time.perf_counter()
        n_rep = 200
        for _ in range(n_rep):
            _ = est.predict_proba(one_row)
        latencies_ms[tier] = ((time.perf_counter() - t0) * 1000.0) / n_rep

        # Record predicted vs actual audit rows (sample first 15 per tier for compact readability)
        for i in range(min(len(eval_df), 15)):
            row_feats = eval_df.iloc[i].to_dict()
            p_vec = proba[i]
            pred_cls = classes[int(np.argmax(p_vec))]
            audit_predictions.append(
                {
                    "tier": tier,
                    "physical_test_id": str(eval_meta.iloc[i]["physical_test_id"]),
                    "channel": int(eval_meta.iloc[i]["channel"]),
                    "actual": str(eval_meta.iloc[i]["mechanism"]),
                    "predicted": pred_cls,
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, p_vec)},
                    "abstained": gates[i]["abstained"],
                    "abstention_reason": gates[i]["reason"],
                    "delta_1x_db": round(float(row_feats["delta_1x_db"]), 3),
                    "delta_2x_db": round(float(row_feats["delta_2x_db"]), 3),
                }
            )

        tier_bundles[tier] = {
            "tier": tier,
            "model_name": winner_name,
            "feature_names": list(FEATURE_NAMES_BY_TIER[tier]),
            "mechanisms": classes,
            "estimator": est,
            "label_encoder": le,
            "feature_support": support,
            "abstention_config": {"min_margin": 0.25, "max_norm_entropy": 0.85, "pad_iqr": 1.5},
        }

    artifact_payload = {
        "schema_version": "phasesight_ml_v2",
        "selected_model": winner_name,
        "feature_mode": "baseline_relative",
        "tiers": tier_bundles,
    }
    joblib_path = output_dir / "phasesight_fault_ranker.joblib"
    joblib.dump(artifact_payload, joblib_path, compress=3)
    size_kb = float(joblib_path.stat().st_size) / 1024.0

    model_card = {
        "schema_version": "phasesight_ml_v2",
        "selected_model": winner_name,
        "artifact_path": str(joblib_path),
        "artifact_size_kb": round(size_kb, 2),
        "cpu_latency_ms_per_sample": {k: round(v, 4) for k, v in latencies_ms.items()},
        "feature_names_by_tier": {k: list(v) for k, v in FEATURE_NAMES_BY_TIER.items()},
        "mechanisms_by_tier": TIER_MECHANISMS,
        "experiment_1_shootout": exp1,
        "experiment_2_transfer_and_ood": exp2,
        "predicted_vs_actual_audit": audit_predictions,
        "limitations": [
            "Brito et al. V3 contains n=5 physical test installations per fault class.",
            "Training PSDs originate from accelerometers converted to Velocity PSD; cross-domain transfer to optical cameras relies on baseline-relative dimensionless deltas.",
            "Bearing faults are excluded from trained mechanisms and guarded via OOD entropy/margin + empirical support gates.",
        ],
    }
    card_path = output_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    return model_card


# ---------------------------------------------------------------------------
# Reporting & CLI Entrypoint
# ---------------------------------------------------------------------------


def print_ablation_summary(exp1: dict[str, Any], exp2: dict[str, Any], card: dict[str, Any]) -> None:
    """Print concise tables comparing 4 Models x 2 Feature Sets and export metrics."""
    print("\n=== Experiment 1A: MAFAULDA Speed-Band Holdout (TIER_2X: Unbalance vs Misalignment) ===")
    print(f"{'Model':20s} {'FeatureSet':18s} {'Acc':>7s} {'MacroF1':>8s} {'LogLoss':>8s}")
    for r in exp1["mafaulda_speed_cv"]:
        print(f"{r['model']:20s} {r['feature_mode']:18s} {r['accuracy']:7.3f} {r['macro_f1']:8.3f} {r['log_loss']:8.3f}")

    print("\n=== Experiment 1B: MAFAULDA Severity-Level Holdout (TIER_2X, recording-grouped) ===")
    print(f"{'Model':20s} {'FeatureSet':18s} {'Acc':>7s} {'MacroF1':>8s} {'LogLoss':>8s}")
    for r in exp1["mafaulda_severity_cv"]:
        print(f"{r['model']:20s} {r['feature_mode']:18s} {r['accuracy']:7.3f} {r['macro_f1']:8.3f} {r['log_loss']:8.3f}")

    print("\n=== Experiment 1C: Brito V3 Leave-One-Physical-Test-Out (TIER_3X, n=5 installations/class) ===")
    print(f"{'Model':20s} {'FeatureSet':18s} {'Acc':>7s} {'MacroF1':>8s} {'InstF1':>8s} {'LogLoss':>8s}")
    for r in exp1["brito_loocv"]:
        print(
            f"{r['model']:20s} {r['feature_mode']:18s} {r['accuracy']:7.3f} "
            f"{r['macro_f1']:8.3f} {r['installation_macro_f1']:8.3f} {r['log_loss']:8.3f}"
        )

    winner_brito = [
        r for r in exp1["brito_loocv"]
        if r["feature_mode"] == "baseline_relative" and r["model"] == card["selected_model"]
    ]
    if winner_brito:
        print(f"\n  Brito Per-Fold Breakdown ({card['selected_model']} | baseline_relative | n=5 installations/class):")
        for fd in winner_brito[0]["per_fold"]:
            print(
                f"    Fold {fd['held_out_test']}: acc={fd['accuracy']:.3f}, "
                f"macro_f1={fd['macro_f1']:.3f}, n_channels={fd['n_channels']}"
            )

    print("\n=== Experiment 2: Cross-Dataset Zero-Shot Transfer (MAFAULDA <-> Brito, TIER_2X) ===")
    print(f"{'Direction':20s} {'Model':20s} {'FeatureSet':18s} {'Acc':>7s} {'MacroF1':>8s}")
    for r in exp2["cross_dataset_transfer"]:
        print(f"{r['direction']:20s} {r['model']:20s} {r['feature_mode']:18s} {r['accuracy']:7.3f} {r['macro_f1']:8.3f}")

    print("\n=== Experiment 2B: OOD & Unknown-Fault Abstention Gate ===")
    for m_name, metrics in exp2["ood_abstention"].items():
        print(
            f"  {m_name:20s}: ID_retained={metrics['in_dist_retention_rate']:.3f} "
            f"(acc={metrics['retained_in_dist_accuracy']:.3f}), "
            f"BearingOOD_rejected={metrics['bearing_ood_rejection_rate']:.3f}, "
            f"UnseenLooseness_rejected={metrics['unseen_looseness_rejection_rate']:.3f}"
        )

    print(
        f"\n=== Exported Model Artifact ===\n"
        f"Winner: {card['selected_model']} | Size: {card['artifact_size_kb']:.2f} KB | "
        f"CPU Latency (ms/sample): {card['cpu_latency_ms_per_sample']}\n"
        f"Artifact: {card['artifact_path']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PhaseSight Phase 2 ML Training & Audit Pipeline")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/phasesight_ml_cache"),
        help="Directory for cached summary .parquet tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/phasesight_ml_artifacts"),
        help="Directory for exported .joblib and model_card.json.",
    )
    parser.add_argument(
        "--mafaulda-dir",
        type=Path,
        default=None,
        help="Local path to downloaded MAFAULDA root (optional).",
    )
    parser.add_argument(
        "--brito-dir",
        type=Path,
        default=None,
        help="Local path to Brito V3 directory (optional; auto-downloads if omitted).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run end-to-end training, CV, OOD audit, and artifact export on synthetic data.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        maf_df, brito_df = generate_synthetic_smoke_summaries(seed=42)
        maf_pq = args.cache_dir / "mafaulda_smoke_summaries.parquet"
        bri_pq = args.cache_dir / "brito_smoke_summaries.parquet"
        maf_df.to_parquet(maf_pq, index=False)
        brito_df.to_parquet(bri_pq, index=False)
        # Re-read parquet to validate zero-loss serialization round-trip
        maf_df = pd.read_parquet(maf_pq)
        brito_df = pd.read_parquet(bri_pq)
    else:
        maf_pq = args.cache_dir / "mafaulda_summaries.parquet"
        bri_pq = args.cache_dir / "brito_summaries.parquet"

        if maf_pq.exists():
            maf_df = pd.read_parquet(maf_pq)
        else:
            if args.mafaulda_dir is None:
                import kagglehub  # type: ignore

                args.mafaulda_dir = Path(kagglehub.dataset_download("vuxuancu/mafaulda-full"))
            maf_df = ingest_mafaulda_to_summaries(args.mafaulda_dir)
            maf_df.to_parquet(maf_pq, index=False)

        if bri_pq.exists():
            brito_df = pd.read_parquet(bri_pq)
        else:
            b_dir = args.brito_dir or (args.cache_dir / "brito_raw")
            download_brito_v3(b_dir)
            brito_df = ingest_brito_to_summaries(b_dir)
            brito_df.to_parquet(bri_pq, index=False)

    exp1 = run_experiment_1_shootout(maf_df, brito_df)
    exp2 = run_experiment_2_transfer_and_ood(maf_df, brito_df)
    card = train_and_export_artifacts(maf_df, brito_df, exp1, exp2, args.output_dir)

    print_ablation_summary(exp1, exp2, card)
    print(f"Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
