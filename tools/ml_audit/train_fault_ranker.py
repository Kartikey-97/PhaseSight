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
import io
import json
import math
from pathlib import Path
import re
import shutil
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
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.utils import Bunch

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
QASIM_FS_HZ = 25_600.0
MENDELEY_BRITO_DATASET_ID = "zx8pfhdtnb"
MENDELEY_QASIM_DATASET_ID = "y8mv28hjwb"
MENDELEY_V3_DATASET_API = "https://data.mendeley.com/public-api/datasets/zx8pfhdtnb?version=3"
MENDELEY_V3_FILES_API = "https://data.mendeley.com/public-api/datasets/zx8pfhdtnb/files?folder_id=root&version=3"
MENDELEY_USER_AGENT = "PhaseSight-Research/1.0"

BRITO_TEST_NUM_TO_MECHANISM: dict[int, str] = {
    **{t: "normal" for t in (1, 3, 6, 9, 17)},
    **{t: "misalignment" for t in (2, 10, 11, 13, 16)},
    **{t: "unbalance" for t in (4, 7, 15, 18, 20)},
    **{t: "looseness" for t in (5, 8, 12, 14, 19)},
}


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


def _fetch_mendeley_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": MENDELEY_USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_mendeley_file_entries(
    dataset_id: str = MENDELEY_BRITO_DATASET_ID,
    version: int = 3,
) -> list[dict[str, Any]]:
    """Query Mendeley root dataset endpoint, falling back to root folder files API + recursion."""
    root_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}?version={version}"
    files_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files?folder_id=root&version={version}"
    payload = _fetch_mendeley_json(root_url)
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("files"), list) and payload["files"]:
        entries = list(payload["files"])
    else:
        files_payload = _fetch_mendeley_json(files_url)
        if isinstance(files_payload, list):
            entries = list(files_payload)
        elif isinstance(files_payload, dict):
            entries = list(files_payload.get("files") or files_payload.get("data") or [])

    flat_files: list[dict[str, Any]] = []
    pending = list(entries)
    seen_folders: set[str] = set()
    while pending:
        item = pending.pop(0)
        is_folder = bool(item.get("is_folder")) or str(item.get("type", "")).lower() == "folder"
        fid = str(item.get("id") or "")
        if is_folder and fid and fid not in seen_folders:
            seen_folders.add(fid)
            sub_url = (
                f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files"
                f"?folder_id={fid}&version={version}"
            )
            sub_payload = _fetch_mendeley_json(sub_url)
            sub_list = (
                sub_payload
                if isinstance(sub_payload, list)
                else list(sub_payload.get("files") or sub_payload.get("data") or [])
            )
            pending.extend(sub_list)
        else:
            flat_files.append(item)
    return flat_files


def download_mendeley_dataset(
    target_dir: Path,
    *,
    dataset_id: str,
    version: int,
    label: str,
) -> Path:
    """Download public Mendeley dataset files into target_dir with size-verified caching."""
    target_dir.mkdir(parents=True, exist_ok=True)
    existing_local = [
        p
        for p in target_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".zip", ".npy", ".csv", ".txt", ".mat")
    ]

    try:
        entries = _extract_mendeley_file_entries(dataset_id=dataset_id, version=version)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        if existing_local:
            return target_dir
        raise RuntimeError(
            f"Unable to query Mendeley public API automatically for {label} "
            f"(10.17632/{dataset_id}.{version}): {exc}.\n"
            f"Manual fallback: download from https://data.mendeley.com/datasets/{dataset_id}/{version} "
            f"into {target_dir}."
        ) from exc

    if not entries:
        if existing_local:
            return target_dir
        raise RuntimeError(f"Mendeley API returned zero file entries for {dataset_id} v{version}.")

    for item in entries:
        fname = str(item.get("filename") or item.get("name") or "").strip()
        if not fname:
            continue
        cd = item.get("content_details") or {}
        dl_url = cd.get("download_url") or item.get("download_url")
        if not dl_url:
            file_id = item.get("id")
            if file_id:
                dl_url = (
                    f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files/"
                    f"{file_id}/downloaded?version={version}"
                )
        if not dl_url:
            continue

        expected_size = cd.get("size") if cd.get("size") is not None else item.get("size")
        out_file = target_dir / Path(fname).name
        if out_file.exists() and (
            expected_size is None or out_file.stat().st_size == int(expected_size)
        ):
            continue

        part_file = out_file.with_suffix(out_file.suffix + ".part")
        dl_req = urllib.request.Request(
            str(dl_url), headers={"User-Agent": MENDELEY_USER_AGENT}
        )
        with urllib.request.urlopen(dl_req, timeout=180) as dl_resp, part_file.open("wb") as fh:
            shutil.copyfileobj(dl_resp, fh, length=1024 * 1024)
        part_file.replace(out_file)

    return target_dir


def download_brito_v3(brito_dir: Path) -> Path:
    """Download Brito et al. V3 archives via Mendeley V3 API into brito_dir."""
    return download_mendeley_dataset(
        brito_dir,
        dataset_id=MENDELEY_BRITO_DATASET_ID,
        version=3,
        label="Brito V3",
    )


def download_qasim_2026(qasim_dir: Path) -> Path:
    """Download Qasim & Almubarak (2026) cross-speed dataset via Mendeley V1 API."""
    return download_mendeley_dataset(
        qasim_dir,
        dataset_id=MENDELEY_QASIM_DATASET_ID,
        version=1,
        label="Qasim & Almubarak (2026) Cross-Speed",
    )


def _orient_brito_array(arr: np.ndarray) -> np.ndarray:
    """Orient 1D/2D Brito recording array to shape (n_samples, n_channels)."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    elif out.ndim > 2:
        out = out.reshape(-1, out.shape[-1])
    if out.shape[0] < out.shape[1]:
        out = out.T
    return out


def _extract_brito_matrix(path: Path) -> np.ndarray | None:
    """Inspect .npy/.mat/.csv/.txt dynamically and return shape (N, n_channels) floats."""
    suf = path.suffix.lower()
    if suf == ".npy":
        return _orient_brito_array(np.load(path, allow_pickle=False))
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
        return _orient_brito_array(best)
    if suf in (".csv", ".txt", ".tsv"):
        arr = _orient_brito_array(_read_numeric_csv(path))
        if arr.shape[1] >= 2 and arr.shape[0] > 100:
            d0 = np.diff(arr[:50, 0])
            if np.all(d0 > 0) and np.allclose(d0, float(np.median(d0)), rtol=0.05):
                arr = arr[:, 1:]
        return arr
    return None


def _extract_brito_bytes(member_name: str, raw_bytes: bytes) -> np.ndarray | None:
    """Parse .npy/.npz/.mat/.csv/.txt bytes read directly from a Brito .zip archive."""
    suf = Path(member_name).suffix.lower()
    if suf == ".npy":
        return _orient_brito_array(np.load(io.BytesIO(raw_bytes), allow_pickle=False))
    if suf == ".mat":
        mat = scipy_io.loadmat(io.BytesIO(raw_bytes))
        arrays = [
            np.asarray(v, dtype=np.float64)
            for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number)
        ]
        if not arrays:
            return None
        return _orient_brito_array(max(arrays, key=lambda a: a.size))
    if suf in (".csv", ".txt", ".tsv"):
        txt = raw_bytes.decode("utf-8", errors="ignore")
        lines = txt.splitlines()
        if not lines:
            return None
        first_line = lines[0].strip()
        skip = 1 if (first_line and not re.match(r"^[+-]?\d", first_line)) else 0
        delim = "," if "," in first_line else (";" if ";" in first_line else None)
        arr = np.loadtxt(io.StringIO("\n".join(lines[skip:])), delimiter=delim, dtype=np.float64)
        arr = _orient_brito_array(arr)
        if arr.shape[1] >= 2 and arr.shape[0] > 100:
            d0 = np.diff(arr[:50, 0])
            if np.all(d0 > 0) and np.allclose(d0, float(np.median(d0)), rtol=0.05):
                arr = arr[:, 1:]
        return arr
    return None


def _infer_brito_mechanism_and_test(label_text: str) -> tuple[str, int] | None:
    """Parse (mechanism, raw_test_num) strictly from Test 01..20 identifier & path keywords."""
    m_test = re.search(r"test[_\s-]*0*(\d+)", label_text, flags=re.IGNORECASE)
    if not m_test:
        raise ValueError(
            f"Could not parse Brito 'Test XX' installation number from '{label_text}'."
        )
    raw_test_num = int(m_test.group(1))
    low = label_text.lower()
    if "normal" in low:
        mech = "normal"
    elif "unbalance" in low or "imbalance" in low:
        mech = "unbalance"
    elif "misalignment" in low:
        mech = "misalignment"
    elif "looseness" in low:
        mech = "looseness"
    elif raw_test_num in BRITO_TEST_NUM_TO_MECHANISM:
        mech = BRITO_TEST_NUM_TO_MECHANISM[raw_test_num]
    else:
        return None
    return mech, raw_test_num


def ingest_brito_to_summaries(
    brito_root: Path,
    *,
    stride: int = 4,
) -> pd.DataFrame:
    """Ingest Brito V3 25 kHz (.npy in Test *.zip or extracted files) into OrderBandSummary rows."""
    data_exts = (".npy", ".csv", ".txt", ".tsv", ".mat")

    # Collect items grouped by (mechanism, raw_test_num), deduplicating extracted vs zip copies
    grouped_items: dict[tuple[str, int], list[tuple[str, Callable[[], np.ndarray | None]]]] = {}
    seen_disk_keys: set[tuple[int, str]] = set()

    disk_files = sorted(
        p
        for p in brito_root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in data_exts
        and "__macosx" not in str(p).lower()
        and not p.name.startswith("._")
    )
    for fpath in disk_files:
        rel_str = "/".join(fpath.relative_to(brito_root).parts)
        parsed = _infer_brito_mechanism_and_test(rel_str)
        if parsed is None:
            continue
        mech, raw_test_num = parsed
        seen_disk_keys.add((raw_test_num, fpath.name))
        grouped_items.setdefault((mech, raw_test_num), []).append(
            (rel_str, lambda p=fpath: _extract_brito_matrix(p))
        )

    zip_files = sorted(
        p
        for p in brito_root.rglob("*.zip")
        if p.is_file() and "__macosx" not in str(p).lower() and not p.name.startswith("._")
    )
    for zpath in zip_files:
        rel_zip = "/".join(zpath.relative_to(brito_root).parts)
        with zipfile.ZipFile(zpath, "r") as zf:
            members = sorted(
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and Path(info.filename).suffix.lower() in data_exts
                and "__macosx" not in info.filename.lower()
                and not Path(info.filename).name.startswith("._")
            )
            for member in members:
                combined_label = f"{rel_zip}/{member}"
                parsed = _infer_brito_mechanism_and_test(combined_label)
                if parsed is None:
                    continue
                mech, raw_test_num = parsed
                if (raw_test_num, Path(member).name) in seen_disk_keys:
                    continue
                grouped_items.setdefault((mech, raw_test_num), []).append(
                    (
                        combined_label,
                        lambda zp=zpath, mb=member: _load_zip_member_matrix(zp, mb),
                    )
                )

    if not grouped_items:
        raise FileNotFoundError(
            f"No Brito .npy/.csv/.txt/.mat or Test *.zip recordings found under: {brito_root}"
        )

    # Map each class's raw_test_num values sorted ascending into canonical fold IDs Test 01..Test 05
    raw_nums_by_mech: dict[str, list[int]] = {}
    for mech, raw_num in grouped_items:
        raw_nums_by_mech.setdefault(mech, []).append(raw_num)
    fold_map: dict[tuple[str, int], str] = {}
    for mech, nums in raw_nums_by_mech.items():
        for rank, raw_num in enumerate(sorted(set(nums))):
            fold_map[(mech, raw_num)] = f"Test {rank + 1:02d}"

    rows: list[dict[str, Any]] = []
    f1_nom = BRITO_NOMINAL_RPM / 60.0
    step = max(int(stride), 1)

    for (mech, raw_test_num), items in sorted(grouped_items.items()):
        fold_id = fold_map[(mech, raw_test_num)]
        raw_tag = f"rawTest{raw_test_num:02d}"
        sampled = sorted(items, key=lambda kv: kv[0])[::step]

        for rec_idx, (_, loader_fn) in enumerate(sampled):
            arr = loader_fn()
            if arr is None or arr.shape[0] < 2048 or arr.shape[1] < 1:
                continue

            n_ch = min(4, arr.shape[1])
            rec_id = f"brito_{mech}_{raw_tag}_{rec_idx:04d}"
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
                        freqs,
                        psd_vel,
                        nominal_rpm=BRITO_NOMINAL_RPM,
                        f_usable_hz=f_usable,
                        f_min_hz=2.0,
                    )
                    rows.append(
                        summary_to_record(
                            summary,
                            dataset="BritoV3",
                            recording_id=rec_id,
                            physical_test_id=fold_id,
                            mechanism=mech,
                            raw_label=mech,
                            severity=raw_tag,
                            channel=ch,
                            nominal_rpm=BRITO_NOMINAL_RPM,
                            requested_tier=tier,
                            speed_band="1238rpm",
                        )
                    )

    return pd.DataFrame(rows)


def _load_zip_member_matrix(zip_path: Path, member: str) -> np.ndarray | None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw = zf.read(member)
    return _extract_brito_bytes(member, raw)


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
    probs = np.clip(ex / float(np.sum(ex)), 1e-12, 1.0)
    probs = probs / float(np.sum(probs))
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
        probs = probs / s if s > 0.0 else np.full(len(class_names), 1.0 / len(class_names), dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / float(np.sum(probs))
        rows.append(probs.tolist())
    return np.ascontiguousarray(rows, dtype=np.float64)


def _make_svm_pipeline(class_weight: str | None = "balanced") -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight=class_weight,
                        random_state=42,
                    ),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )


def _make_lgbm_clf(class_weight: str | None = "balanced") -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        max_depth=3,
        num_leaves=7,
        n_estimators=80,
        min_child_samples=30,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight=class_weight,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )


def make_ml_estimators(class_weight: str | None = "balanced") -> dict[str, Callable[[], Any]]:
    """Construct the 4 learned comparator estimators matching Colab spec."""
    return {
        "LogisticRegression": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        class_weight=class_weight,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RBF-SVM": lambda: _make_svm_pipeline(class_weight=class_weight),
        "ShallowLightGBM": lambda: _make_lgbm_clf(class_weight=class_weight),
        "SoftVotingEnsemble": lambda: VotingClassifier(
            estimators=[
                ("svm", _make_svm_pipeline(class_weight=class_weight)),
                ("lgbm", _make_lgbm_clf(class_weight=class_weight)),
            ],
            voting="soft",
        ),
    }


def compute_joint_sample_weights(
    y_train: np.ndarray,
    dataset_tags: np.ndarray,
    class_names: list[str],
) -> np.ndarray:
    """Balance both class budget (1/C each) and dataset budget within shared classes."""
    y_arr = np.asarray(y_train, dtype=str)
    ds_arr = np.asarray(dataset_tags, dtype=str)
    weights = np.ones(len(y_arr), dtype=np.float64)
    present_classes = [c for c in class_names if np.any(y_arr == c)]
    if not present_classes:
        return weights

    class_budget = 1.0 / float(len(present_classes))
    for cls in present_classes:
        cls_mask = y_arr == cls
        ds_for_cls = sorted(set(ds_arr[cls_mask].tolist()))
        ds_budget = class_budget / float(max(len(ds_for_cls), 1))
        for ds in ds_for_cls:
            pair_mask = cls_mask & (ds_arr == ds)
            cnt = int(np.sum(pair_mask))
            if cnt > 0:
                weights[pair_mask] = ds_budget / float(cnt)

    mean_w = float(np.mean(weights))
    if mean_w > 0.0:
        weights /= mean_w
    return weights


def _fit_single_estimator(
    est: Any,
    X_np: np.ndarray,
    y_idx: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> Any:
    """Fit sklearn/LightGBM/VotingClassifier cleanly on pure float64 arrays with optional weights."""
    X_clean = np.ascontiguousarray(X_np, dtype=np.float64)
    if sample_weight is None:
        est.fit(X_clean, y_idx)
        return est

    sw = np.asarray(sample_weight, dtype=np.float64)
    if isinstance(est, VotingClassifier):
        le_sub = LabelEncoder().fit(y_idx)
        fitted_subs: list[Any] = []
        named = Bunch()
        for name, sub_est in est.estimators:
            _fit_single_estimator(sub_est, X_clean, y_idx, sw)
            fitted_subs.append(sub_est)
            named[name] = sub_est
        est.le_ = le_sub
        est.classes_ = le_sub.classes_
        est.estimators_ = fitted_subs
        est.named_estimators_ = named
        return est

    if isinstance(est, Pipeline):
        est.fit(X_clean, y_idx, clf__sample_weight=sw)
        return est

    est.fit(X_clean, y_idx, sample_weight=sw)
    return est


def _fit_and_predict_proba(
    model_name: str,
    factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    class_names: list[str],
    tier: str,
    feature_mode: str,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[Any, np.ndarray]:
    if model_name == "PhysicsRule":
        return None, predict_physics_rule(X_eval, class_names, tier, feature_mode)

    le = LabelEncoder()
    le.fit(class_names)
    y_idx = le.transform(y_train)
    est = factory()
    X_train_np = np.ascontiguousarray(X_train, dtype=np.float64)
    X_eval_np = np.ascontiguousarray(X_eval, dtype=np.float64)
    _fit_single_estimator(est, X_train_np, y_idx, sample_weight=sample_weight)
    raw_proba = np.asarray(est.predict_proba(X_eval_np), dtype=np.float64)

    # Align probabilities cleanly onto canonical class_names order
    aligned = np.zeros((len(X_eval_np), len(class_names)), dtype=np.float64)
    present_classes = list(est.classes_) if hasattr(est, "classes_") else list(range(len(class_names)))
    for col_i, cls_idx in enumerate(present_classes):
        cls_name = le.inverse_transform([int(cls_idx)])[0]
        target_i = class_names.index(cls_name)
        aligned[:, target_i] = raw_proba[:, col_i]
    aligned = np.clip(aligned, 1e-12, 1.0)
    aligned = aligned / np.sum(aligned, axis=1, keepdims=True)
    return (est, le), aligned


def _score_predictions(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
) -> dict[str, float]:
    probs_clean = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    probs_clean = probs_clean / np.sum(probs_clean, axis=1, keepdims=True)
    y_pred = np.array([class_names[int(i)] for i in np.argmax(probs_clean, axis=1)])
    labels_idx = np.array([class_names.index(y) for y in y_true])
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0))
    ll = float(log_loss(labels_idx, probs_clean, labels=list(range(len(class_names)))))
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


_ORDER_CLIP_COLS = (
    "delta_1x_db",
    "delta_2x_db",
    "delta_3x_db",
    "delta_4x_db",
    "delta_2x_minus_1x_db",
    "delta_3x_minus_1x_db",
)


def _apply_ood_feature_clipping(
    X_df: pd.DataFrame,
    knn_cols: list[str],
    clip_bounds: dict[str, tuple[float | None, float | None]],
) -> np.ndarray:
    """Clip strong textbook order deltas to training [p01, p99] so severe faults stay in-manifold."""
    arr = np.ascontiguousarray(X_df[knn_cols].to_numpy(dtype=np.float64, copy=True), dtype=np.float64)
    for j, col in enumerate(knn_cols):
        lo, hi = clip_bounds.get(col, (None, None))
        if lo is not None:
            arr[:, j] = np.maximum(arr[:, j], lo)
        if hi is not None:
            arr[:, j] = np.minimum(arr[:, j], hi)
    return np.ascontiguousarray(arr, dtype=np.float64)


def fit_abstention_gate(
    X_train: pd.DataFrame,
    *,
    n_neighbors: int = 15,
    knn_quantile: float = 99.5,
    min_scale_db: float = 2.0,
    min_knn_threshold: float = 1.5,
) -> dict[str, Any]:
    """Fit physics-aware OOD gate (broadband p99 + clipped RobustScaler NearestNeighbors)."""
    knn_cols = [c for c in X_train.columns if c != "elevated_harmonic_count"]
    clip_bounds: dict[str, tuple[float | None, float | None]] = {}
    for col in knn_cols:
        vals = X_train[col].to_numpy(dtype=np.float64)
        if col in _ORDER_CLIP_COLS:
            clip_bounds[col] = (float(np.percentile(vals, 1)), float(np.percentile(vals, 99)))
        else:
            clip_bounds[col] = (None, None)

    X_clipped = _apply_ood_feature_clipping(X_train, knn_cols, clip_bounds)
    scaler = RobustScaler()
    scaler.fit(X_clipped)
    scaler.scale_ = np.maximum(scaler.scale_, float(min_scale_db))
    X_scaled = np.ascontiguousarray(scaler.transform(X_clipped), dtype=np.float64)

    k_eff = min(int(n_neighbors), max(len(X_train) - 1, 1))
    nn = NearestNeighbors(n_neighbors=min(k_eff + 1, len(X_train)), metric="euclidean")
    nn.fit(X_scaled)
    if len(X_train) > 1:
        dists, _ = nn.kneighbors(X_scaled, n_neighbors=k_eff + 1)
        train_dists = np.mean(dists[:, 1:], axis=1)
        knn_dist_p995 = float(max(np.percentile(train_dists, knn_quantile), min_knn_threshold))
    else:
        knn_dist_p995 = 1e6

    bb_vals = X_train["delta_broadband_db"].to_numpy(dtype=np.float64)
    bb_p99 = float(np.percentile(bb_vals, 99))

    return {
        "knn_cols": knn_cols,
        "clip_bounds": clip_bounds,
        "scaler": scaler,
        "nn": nn,
        "k_neighbors": k_eff,
        "knn_dist_p995": knn_dist_p995,
        "bb_p99": bb_p99,
    }


def evaluate_abstention(
    X_df: pd.DataFrame,
    proba: np.ndarray,
    ood_gate: dict[str, Any],
    *,
    min_prob: float = 0.60,
    min_margin: float = 0.18,
    bb_dominance_margin_db: float = 6.0,
    quiet_order_max_db: float = 1.5,
    broadband_rise_min_db: float = 4.0,
) -> list[dict[str, Any]]:
    """Two-part physics-aware abstention gate (Uncertainty/Margin + Broadband/kNN Anomaly)."""
    if len(X_df) == 0:
        return []

    knn_cols = list(ood_gate["knn_cols"])
    X_clipped = _apply_ood_feature_clipping(X_df, knn_cols, ood_gate["clip_bounds"])
    X_scaled = np.ascontiguousarray(ood_gate["scaler"].transform(X_clipped), dtype=np.float64)
    dists, _ = ood_gate["nn"].kneighbors(X_scaled, n_neighbors=int(ood_gate["k_neighbors"]))
    mean_knn_dists = np.mean(dists, axis=1)

    bb_p99 = float(ood_gate["bb_p99"])
    knn_thresh = float(ood_gate["knn_dist_p995"])
    order_check_cols = [
        c
        for c in ("delta_1x_db", "delta_2x_db", "delta_3x_db", "delta_half_orders_db")
        if c in X_df.columns
    ]

    k_cls = proba.shape[1]
    out: list[dict[str, Any]] = []
    for i in range(len(X_df)):
        p = np.clip(proba[i], 1e-12, 1.0)
        p = p / float(np.sum(p))
        p_sorted = np.sort(p)[::-1]
        max_prob = float(p_sorted[0])
        margin = float(p_sorted[0] - p_sorted[1]) if k_cls >= 2 else max_prob

        row = X_df.iloc[i]
        d1 = float(row.get("delta_1x_db", 0.0))
        d2 = float(row.get("delta_2x_db", 0.0))
        bb = float(row.get("delta_broadband_db", 0.0))
        max_order = max(float(row[c]) for c in order_check_cols) if order_check_cols else 0.0
        knn_d = float(mean_knn_dists[i])

        unknown_reasons: list[str] = []
        if bb > bb_p99 and bb > max(d1, d2) + bb_dominance_margin_db:
            unknown_reasons.append(f"broadband_dominant({bb:.2f}>{max(d1, d2) + bb_dominance_margin_db:.2f})")
        if max_order < quiet_order_max_db and bb >= broadband_rise_min_db:
            unknown_reasons.append(f"non_order_broadband_rise(ord={max_order:.2f},bb={bb:.2f})")
        if knn_d > knn_thresh:
            unknown_reasons.append(f"clipped_knn_ood({knn_d:.2f}>{knn_thresh:.2f})")

        uncertain_reasons: list[str] = []
        if max_prob < min_prob:
            uncertain_reasons.append(f"low_prob({max_prob:.2f}<{min_prob:.2f})")
        if margin < min_margin:
            uncertain_reasons.append(f"low_margin({margin:.2f}<{min_margin:.2f})")

        if unknown_reasons:
            label = "UNKNOWN_FAULT_PATTERN"
            abstained = True
            reason = f"UNKNOWN_FAULT_PATTERN: {'; '.join(unknown_reasons)}"
        elif uncertain_reasons:
            label = "MECHANISM_UNCERTAIN"
            abstained = True
            reason = f"MECHANISM_UNCERTAIN: {'; '.join(uncertain_reasons)}"
        else:
            label = "ACCEPTED"
            abstained = False
            reason = "confident_in_distribution"

        out.append(
            {
                "abstained": abstained,
                "label": label,
                "reason": reason,
                "max_prob": max_prob,
                "margin": margin,
                "knn_distance": knn_d,
            }
        )
    return out


evaluate_abstention_gate = evaluate_abstention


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


def _build_joint_tier_training_data(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
    tier: str,
    *,
    maf_mask: np.ndarray | None = None,
    brito_tests: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Build combined MAFAULDA + Brito BaselineRelative table & balanced dataset/class weights."""
    classes = list(TIER_MECHANISMS[tier])
    maf_src = maf_df.iloc[maf_mask].copy() if maf_mask is not None else maf_df
    X_maf, m_maf = build_mafaulda_feature_table(maf_src, tier, feature_mode="baseline_relative")
    b_tests = brito_tests if brito_tests is not None else sorted(brito_df["physical_test_id"].unique())
    X_bri, m_bri, _, _ = build_brito_fold_feature_tables(
        brito_df,
        tier,
        train_tests=b_tests,
        eval_tests=b_tests,
        feature_mode="baseline_relative",
        allowed_mechanisms=tuple(classes),
    )
    X_joint = pd.concat([X_maf, X_bri], ignore_index=True)
    y_joint = np.concatenate([m_maf["mechanism"].to_numpy(), m_bri["mechanism"].to_numpy()])
    ds_tags = np.concatenate(
        [np.full(len(m_maf), "MAFAULDA", dtype=object), np.full(len(m_bri), "BritoV3", dtype=object)]
    )
    groups = np.concatenate([m_maf["speed_band"].to_numpy(), m_bri["physical_test_id"].to_numpy()])
    meta_joint = pd.concat(
        [
            m_maf.assign(dataset="MAFAULDA"),
            m_bri.assign(dataset="BritoV3"),
        ],
        ignore_index=True,
    )
    sample_weights = compute_joint_sample_weights(y_joint, ds_tags, classes)
    comp = {
        "n_total": int(len(X_joint)),
        "mafaulda_counts": {str(k): int(v) for k, v in m_maf["mechanism"].value_counts().to_dict().items()},
        "brito_counts": {str(k): int(v) for k, v in m_bri["mechanism"].value_counts().to_dict().items()},
        "weighting": "balanced_class_and_dataset_equal",
    }
    return X_joint, y_joint, sample_weights, groups, meta_joint, comp


def _audit_single_tier_ood(
    m_name: str,
    fac: Callable[[], Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_id_eval: pd.DataFrame,
    y_id_eval: np.ndarray,
    X_brg_ood: pd.DataFrame,
    classes: list[str],
    tier: str,
    *,
    X_extra_ood: pd.DataFrame | None = None,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    ood_gate = fit_abstention_gate(X_tr)
    _, p_id = _fit_and_predict_proba(
        m_name, fac, X_tr, y_tr, X_id_eval, classes, tier, "baseline_relative", sample_weight=sample_weight
    )
    _, p_brg = _fit_and_predict_proba(
        m_name, fac, X_tr, y_tr, X_brg_ood, classes, tier, "baseline_relative", sample_weight=sample_weight
    )
    gates_id = evaluate_abstention(X_id_eval, p_id, ood_gate)
    gates_brg = evaluate_abstention(X_brg_ood, p_brg, ood_gate)

    retained_mask = np.array([not g["abstained"] for g in gates_id])
    retained_acc = (
        float(_score_predictions(y_id_eval[retained_mask], p_id[retained_mask], classes)["accuracy"])
        if np.any(retained_mask)
        else 0.0
    )
    res: dict[str, Any] = {
        "in_dist_retention_rate": float(np.mean(retained_mask)) if len(retained_mask) else 0.0,
        "retained_in_dist_accuracy": retained_acc,
        "bearing_ood_rejection_rate": (
            float(np.mean([g["abstained"] for g in gates_brg])) if gates_brg else 0.0
        ),
        "n_id_eval": int(len(X_id_eval)),
        "n_bearing_ood": int(len(X_brg_ood)),
    }
    if X_extra_ood is not None and not X_extra_ood.empty:
        _, p_ext = _fit_and_predict_proba(
            m_name, fac, X_tr, y_tr, X_extra_ood, classes, tier, "baseline_relative", sample_weight=sample_weight
        )
        gates_ext = evaluate_abstention(X_extra_ood, p_ext, ood_gate)
        res["unseen_looseness_rejection_rate"] = (
            float(np.mean([g["abstained"] for g in gates_ext])) if gates_ext else 0.0
        )
    return res


def run_experiment_2_transfer_and_ood(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
) -> dict[str, Any]:
    """Experiment 2: Shared-class zero-shot transfer (MAFAULDA <-> Brito) + all-tier OOD abstention."""
    shared_classes = ["unbalance", "misalignment"]
    ml_balanced = make_ml_estimators(class_weight="balanced")
    ml_weighted = make_ml_estimators(class_weight=None)
    model_factories: dict[str, Any] = {"PhysicsRule": None, **ml_balanced}
    brito_tests = sorted(brito_df["physical_test_id"].unique())
    mid_split = max(len(brito_tests) // 2, 1)
    brito_norm_tests = brito_tests

    transfer_rows: list[dict[str, Any]] = []
    ood_by_tier: dict[str, dict[str, Any]] = {t: {} for t in OBSERVABILITY_TIERS}
    audit_models = ("LogisticRegression", "RBF-SVM", "ShallowLightGBM", "SoftVotingEnsemble")

    for fmode in ("baseline_relative", "standalone"):
        X_maf, m_maf = build_mafaulda_feature_table(maf_df, TIER_2X, feature_mode=fmode)
        X_maf_all, m_maf_all = build_mafaulda_feature_table(
            maf_df, TIER_2X, feature_mode=fmode, include_ood=True
        )
        X_bri_bin, m_bri_bin, _, _ = build_brito_fold_feature_tables(
            brito_df,
            TIER_2X,
            train_tests=brito_norm_tests,
            eval_tests=brito_norm_tests,
            feature_mode=fmode,
            allowed_mechanisms=("unbalance", "misalignment"),
        )
        X_bri_loo, _, _, _ = build_brito_fold_feature_tables(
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

            # OOD & Abstention evaluation on TIER_2X across all learned comparators
            if fmode == "baseline_relative" and m_name in audit_models:
                ood_brg_mask = (m_maf_all["mechanism"] == "bearing_ood").to_numpy()
                X_brg_ood = X_maf_all.iloc[ood_brg_mask].reset_index(drop=True)
                ood_by_tier[TIER_2X][m_name] = _audit_single_tier_ood(
                    m_name,
                    fac,
                    X_maf,
                    m_maf["mechanism"].to_numpy(),
                    X_bri_bin,
                    m_bri_bin["mechanism"].to_numpy(),
                    X_brg_ood,
                    shared_classes,
                    TIER_2X,
                    X_extra_ood=X_bri_loo,
                )

    # All-tier OOD audit for TIER_3X & TIER_4X (joint MAFAULDA + Brito with holdout ID split)
    speed_bands = sorted(maf_df["speed_band"].dropna().unique().tolist())
    hold_sb = speed_bands[-1] if len(speed_bands) >= 2 else None
    hold_brito = brito_tests[-1] if len(brito_tests) >= 2 else None
    tr_brito_tests = [t for t in brito_tests if t != hold_brito] if hold_brito else brito_tests
    ev_brito_tests = [hold_brito] if hold_brito else brito_tests

    for tier in (TIER_3X, TIER_4X):
        tier_classes = list(TIER_MECHANISMS[tier])
        sub_tier = maf_df[maf_df["requested_tier"] == tier]
        if hold_sb is not None:
            maf_tr_df = maf_df[
                (maf_df["speed_band"] != hold_sb) | (maf_df["mechanism"] == "normal")
            ]
            maf_ev_df = maf_df[
                (maf_df["speed_band"] == hold_sb) | (maf_df["mechanism"] == "normal")
            ]
            X_maf_ev, m_maf_ev = build_mafaulda_feature_table(
                maf_ev_df[maf_ev_df["mechanism"].isin(("normal", "unbalance", "misalignment"))],
                tier,
                feature_mode="baseline_relative",
            )
            ev_sb_mask = (m_maf_ev["speed_band"] == hold_sb).to_numpy()
            X_maf_ev = X_maf_ev.iloc[ev_sb_mask].reset_index(drop=True)
            m_maf_ev = m_maf_ev.iloc[ev_sb_mask].reset_index(drop=True)
        else:
            maf_tr_df = maf_df
            X_maf_ev, m_maf_ev = build_mafaulda_feature_table(maf_df, tier, feature_mode="baseline_relative")

        X_tr_joint, y_tr_joint, sw_joint, _, _, _ = _build_joint_tier_training_data(
            maf_tr_df, brito_df, tier, brito_tests=tr_brito_tests
        )
        _, _, X_bri_ev, m_bri_ev = build_brito_fold_feature_tables(
            brito_df,
            tier,
            train_tests=tr_brito_tests,
            eval_tests=ev_brito_tests,
            feature_mode="baseline_relative",
            allowed_mechanisms=tuple(tier_classes),
        )
        X_id_eval = pd.concat([X_maf_ev, X_bri_ev], ignore_index=True)
        y_id_eval = np.concatenate([m_maf_ev["mechanism"].to_numpy(), m_bri_ev["mechanism"].to_numpy()])

        X_maf_all_t, m_maf_all_t = build_mafaulda_feature_table(
            sub_tier, tier, feature_mode="baseline_relative", include_ood=True
        )
        ood_mask_t = (m_maf_all_t["mechanism"] == "bearing_ood").to_numpy()
        X_brg_ood_t = X_maf_all_t.iloc[ood_mask_t].reset_index(drop=True)

        for m_name in audit_models:
            ood_by_tier[tier][m_name] = _audit_single_tier_ood(
                m_name,
                ml_weighted[m_name],
                X_tr_joint,
                y_tr_joint,
                X_id_eval,
                y_id_eval,
                X_brg_ood_t,
                tier_classes,
                tier,
                sample_weight=sw_joint,
            )

    return {
        "cross_dataset_transfer": transfer_rows,
        "ood_abstention": ood_by_tier[TIER_2X],
        "ood_abstention_by_tier": ood_by_tier,
    }


def train_and_export_artifacts(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Fit joint MAFAULDA+Brito BaselineRelative fault rankers for all 3 tiers & export artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    factories_weighted = make_ml_estimators(class_weight=None)

    # Select top learned model on BaselineRelative LOOCV (tie-break: lower log_loss, then RBF-SVM)
    brito_rel = [r for r in exp1["brito_loocv"] if r["feature_mode"] == "baseline_relative" and r["model"] != "PhysicsRule"]
    winner_name = (
        max(
            brito_rel,
            key=lambda r: (
                round(float(r["macro_f1"]), 4),
                round(float(r["accuracy"]), 4),
                -round(float(r["log_loss"]), 4),
                1 if r["model"] == "RBF-SVM" else 0,
            ),
        )["model"]
        if brito_rel
        else "RBF-SVM"
    )
    winner_factory = factories_weighted[winner_name]

    tier_bundles: dict[str, Any] = {}
    audit_predictions: list[dict[str, Any]] = []
    latencies_ms: dict[str, float] = {}
    tier_training_summary: dict[str, Any] = {}

    for tier in OBSERVABILITY_TIERS:
        classes = list(TIER_MECHANISMS[tier])
        X_train, y_train, sw_train, groups, meta_train, comp = _build_joint_tier_training_data(
            maf_df, brito_df, tier
        )
        tier_training_summary[tier] = comp

        fitted, proba = _fit_and_predict_proba(
            winner_name,
            winner_factory,
            X_train,
            y_train,
            X_train,
            classes,
            tier,
            "baseline_relative",
            sample_weight=sw_train,
        )
        est, le = fitted
        support = fit_empirical_feature_support(X_train, groups, pad_iqr=1.5)
        ood_gate = fit_abstention_gate(X_train)
        gates = evaluate_abstention(X_train, proba, ood_gate)

        # Measure per-sample CPU inference latency using pure contiguous NumPy float64 array
        one_row = np.ascontiguousarray(X_train.iloc[[0]].to_numpy(dtype=np.float64), dtype=np.float64)
        t0 = time.perf_counter()
        n_rep = 200
        for _ in range(n_rep):
            _ = est.predict_proba(one_row)
        latencies_ms[tier] = ((time.perf_counter() - t0) * 1000.0) / n_rep

        # Record compact sample across MAFAULDA & Brito rows
        maf_indices = [idx for idx, ds in enumerate(meta_train["dataset"].tolist()) if ds == "MAFAULDA"][:8]
        bri_indices = [idx for idx, ds in enumerate(meta_train["dataset"].tolist()) if ds == "BritoV3"][:8]
        for i in maf_indices + bri_indices:
            row_feats = X_train.iloc[i].to_dict()
            p_vec = proba[i]
            pred_cls = classes[int(np.argmax(p_vec))]
            audit_predictions.append(
                {
                    "tier": tier,
                    "dataset": str(meta_train.iloc[i]["dataset"]),
                    "physical_test_id": str(meta_train.iloc[i]["physical_test_id"]),
                    "channel": int(meta_train.iloc[i]["channel"]),
                    "actual": str(meta_train.iloc[i]["mechanism"]),
                    "predicted": pred_cls,
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, p_vec)},
                    "abstained": gates[i]["abstained"],
                    "abstention_label": gates[i]["label"],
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
            "ood_gate": ood_gate,
            "training_composition": comp,
            "abstention_config": {
                "min_prob": 0.60,
                "min_margin": 0.18,
                "bb_dominance_margin_db": 6.0,
                "quiet_order_max_db": 1.5,
                "broadband_rise_min_db": 4.0,
                "knn_quantile": 99.5,
            },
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
        "training_composition_by_tier": tier_training_summary,
        "feature_names_by_tier": {k: list(v) for k, v in FEATURE_NAMES_BY_TIER.items()},
        "mechanisms_by_tier": TIER_MECHANISMS,
        "experiment_1_shootout": exp1,
        "experiment_2_transfer_and_ood": exp2,
        "predicted_vs_actual_audit": audit_predictions,
        "limitations": [
            "Brito et al. V3 contains n=5 physical test installations per fault class (sole source of structural looseness).",
            "Joint TIER_2X/TIER_3X/TIER_4X training pairs MAFAULDA (unbalance/misalignment across 49 speeds) with Brito V3 under balanced class & dataset weighting.",
            "Training PSDs originate from accelerometers converted to Velocity PSD; cross-domain transfer to optical cameras relies on baseline-relative dimensionless deltas.",
            "Bearing faults are excluded from trained mechanisms and guarded via OOD entropy/margin + empirical support gates.",
        ],
    }
    card_path = output_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    return model_card


# ---------------------------------------------------------------------------
# Experiment 2C: Cold 3rd-Machine Validation (Qasim & Almubarak Sep 2026)
# ---------------------------------------------------------------------------


def _infer_qasim_label_and_rpm(label_text: str) -> tuple[str, float] | None:
    low = label_text.lower()
    if "normal" in low or "health" in low:
        mech = "normal"
    elif "imbalance" in low or "unbalance" in low:
        mech = "unbalance"
    elif "misalign" in low:
        mech = "misalignment"
    else:
        return None

    m_rpm = re.search(r"(?<!\d)(600|900|1200|1500|1800|2400|3000)\s*(?:rpm)?(?!\d)", low)
    if m_rpm:
        rpm = float(m_rpm.group(1))
    else:
        m_hz = re.search(r"(\d+(?:\.\d+)?)\s*hz", low)
        if m_hz:
            rpm = float(m_hz.group(1)) * 60.0
        else:
            rpm = 900.0
    return mech, rpm


def ingest_qasim_to_summaries(
    qasim_root: Path,
    *,
    fs_hz: float = QASIM_FS_HZ,
) -> pd.DataFrame:
    """Ingest Qasim & Almubarak (2026) 25.6 kHz cross-speed dataset into OrderBandSummary rows."""
    data_exts = (".npy", ".csv", ".txt", ".tsv", ".mat")
    items: list[tuple[str, Callable[[], np.ndarray | None]]] = []

    for fpath in sorted(qasim_root.rglob("*")):
        if not fpath.is_file():
            continue
        if "__macosx" in str(fpath).lower() or fpath.name.startswith("._"):
            continue
        if fpath.suffix.lower() in data_exts:
            rel_str = "/".join(fpath.relative_to(qasim_root).parts)
            items.append((rel_str, lambda p=fpath: _extract_brito_matrix(p)))

    for zpath in sorted(qasim_root.rglob("*.zip")):
        if not zpath.is_file() or "__macosx" in str(zpath).lower():
            continue
        rel_zip = "/".join(zpath.relative_to(qasim_root).parts)
        with zipfile.ZipFile(zpath, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                if Path(info.filename).suffix.lower() in data_exts and "__macosx" not in info.filename.lower():
                    combined = f"{rel_zip}/{info.filename}"
                    items.append((combined, lambda zp=zpath, mb=info.filename: _load_zip_member_matrix(zp, mb)))

    rows: list[dict[str, Any]] = []
    for idx, (label, loader_fn) in enumerate(items):
        parsed = _infer_qasim_label_and_rpm(label)
        if parsed is None:
            continue
        mech, rpm = parsed
        arr = loader_fn()
        if arr is None or arr.shape[0] < 2048 or arr.shape[1] < 1:
            continue

        # Drop leading monotonic time/index column if present
        start_col = 0
        if arr.shape[1] >= 2:
            diffs = np.diff(arr[: min(200, len(arr)), 0])
            if np.all(diffs > 0) and float(np.std(diffs)) < 0.05 * max(float(np.mean(diffs)), 1e-12):
                start_col = 1

        f1_nom = rpm / 60.0
        rec_id = f"qasim_{idx:05d}"
        nperseg = min(16384, arr.shape[0])
        for ch_idx in range(start_col, min(arr.shape[1], start_col + 4)):
            sig = arr[:, ch_idx] - float(np.mean(arr[:, ch_idx]))
            freqs, psd_acc = signal.welch(
                sig,
                fs=fs_hz,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
                detrend="constant",
                scaling="density",
                average="median",
            )
            psd_vel = acceleration_psd_to_velocity_psd(freqs, psd_acc)
            for tier in OBSERVABILITY_TIERS:
                f_usable = min(TIER_USABLE_MULTIPLIER[tier] * f1_nom, 0.45 * fs_hz)
                summary = extract_order_band_summary(
                    freqs, psd_vel, nominal_rpm=rpm, f_usable_hz=f_usable, f_min_hz=2.0
                )
                rows.append(
                    summary_to_record(
                        summary,
                        dataset="Qasim2026",
                        recording_id=rec_id,
                        physical_test_id=f"{int(rpm)}rpm",
                        mechanism=mech,
                        raw_label=label,
                        severity=f"{int(rpm)}rpm",
                        channel=ch_idx - start_col + 1,
                        nominal_rpm=rpm,
                        requested_tier=tier,
                        speed_band=f"{int(rpm)}rpm",
                    )
                )
    if not rows:
        raise ValueError(f"Could not parse Qasim 2026 normal/imbalance/misalignment files under {qasim_root}")
    return pd.DataFrame(rows)


def run_experiment_2c_qasim_validation(
    maf_df: pd.DataFrame,
    brito_df: pd.DataFrame,
    qasim_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate cold zero-shot transfer of joint (MAFAULDA + Brito) ranker to 3rd machine (Qasim 2026)."""
    shared_classes = ["unbalance", "misalignment"]
    factories_weighted = make_ml_estimators(class_weight=None)

    X_tr, y_tr, sw_tr, _, _, _ = _build_joint_tier_training_data(maf_df, brito_df, TIER_2X)
    sub_q = qasim_df[qasim_df["requested_tier"] == TIER_2X].copy()
    normals_q = sub_q[sub_q["mechanism"] == "normal"]
    faults_q = sub_q[sub_q["mechanism"].isin(shared_classes)]

    norm_by_key: dict[tuple[int, int], OrderBandSummary] = {}
    for (rpm_val, ch_val), grp in normals_q.groupby(["nominal_rpm", "channel"]):
        norm_by_key[(int(round(rpm_val)), int(ch_val))] = aggregate_baseline_summaries(
            [record_to_summary(r) for _, r in grp.iterrows()]
        )
    if not norm_by_key:
        raise ValueError("Qasim 2026 summary table has no Normal reference baselines.")

    feat_cols = list(FEATURE_NAMES_BY_TIER[TIER_2X])
    f_rows, m_rows = [], []
    for _, row in faults_q.iterrows():
        key = (int(round(float(row["nominal_rpm"]))), int(row["channel"]))
        if key not in norm_by_key:
            # Fallback to same-RPM any-channel Normal if single channel differs
            same_rpm = [v for (r_k, _), v in norm_by_key.items() if r_k == key[0]]
            if not same_rpm:
                continue
            base_sum = same_rpm[0]
        else:
            base_sum = norm_by_key[key]
        cur_sum = record_to_summary(row)
        f_rows.append(extract_baseline_relative_features(cur_sum, base_sum, TIER_2X))
        m_rows.append(
            {
                "mechanism": row["mechanism"],
                "nominal_rpm": float(row["nominal_rpm"]),
                "channel": int(row["channel"]),
            }
        )

    X_q = pd.DataFrame(f_rows)[feat_cols]
    meta_q = pd.DataFrame(m_rows)
    y_q = meta_q["mechanism"].to_numpy()
    ood_gate = fit_abstention_gate(X_tr)

    model_rows: list[dict[str, Any]] = []
    for m_name in ("RBF-SVM", "SoftVotingEnsemble", "ShallowLightGBM", "LogisticRegression"):
        _, proba = _fit_and_predict_proba(
            m_name,
            factories_weighted[m_name],
            X_tr,
            y_tr,
            X_q,
            shared_classes,
            TIER_2X,
            "baseline_relative",
            sample_weight=sw_tr,
        )
        sc = _score_predictions(y_q, proba, shared_classes)
        gates = evaluate_abstention(X_q, proba, ood_gate)
        retained = np.array([not g["abstained"] for g in gates])
        ret_acc = (
            float(_score_predictions(y_q[retained], proba[retained], shared_classes)["accuracy"])
            if np.any(retained)
            else 0.0
        )
        model_rows.append(
            {
                "model": m_name,
                **sc,
                "retention_rate": float(np.mean(retained)) if len(retained) else 0.0,
                "retained_accuracy": ret_acc,
                "n_eval": int(len(X_q)),
            }
        )

    return {"dataset": "Qasim & Almubarak (Sep 2026, y8mv28hjwb v1)", "tier": TIER_2X, "models": model_rows}


# ---------------------------------------------------------------------------
# Reporting & CLI Entrypoint
# ---------------------------------------------------------------------------


def print_ablation_summary(exp1: dict[str, Any], exp2: dict[str, Any], card: dict[str, Any]) -> None:
    """Print concise tables comparing Models x Feature Sets and export metrics."""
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

    print("\n=== Experiment 2B: OOD & Unknown-Fault Abstention Gate (All Tiers) ===")
    for tier, tier_map in exp2.get("ood_abstention_by_tier", {TIER_2X: exp2["ood_abstention"]}).items():
        print(f"  [{tier}]")
        for m_name, metrics in tier_map.items():
            loo_str = (
                f", UnseenLooseness_rejected={metrics['unseen_looseness_rejection_rate']:.3f}"
                if "unseen_looseness_rejection_rate" in metrics
                else ""
            )
            print(
                f"    {m_name:20s}: ID_retained={metrics['in_dist_retention_rate']:.3f} "
                f"(acc={metrics['retained_in_dist_accuracy']:.3f}), "
                f"BearingOOD_rejected={metrics['bearing_ood_rejection_rate']:.3f}{loo_str}"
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
        "--out-dir",
        dest="output_dir",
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
            brito_df = ingest_brito_to_summaries(b_dir, stride=4)
            brito_df.to_parquet(bri_pq, index=False)

    exp1 = run_experiment_1_shootout(maf_df, brito_df)
    exp2 = run_experiment_2_transfer_and_ood(maf_df, brito_df)
    card = train_and_export_artifacts(maf_df, brito_df, exp1, exp2, args.output_dir)

    print_ablation_summary(exp1, exp2, card)
    print(f"Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
