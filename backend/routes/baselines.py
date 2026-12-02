"""Statistical baseline management endpoints."""

from __future__ import annotations

from typing import Any
from fastapi import APIRouter, Depends, HTTPException, status

from backend.deps import get_storage
from backend.schemas import BaselineBuildRequest, sanitize_json
from phasesight.baseline import build_baseline
from phasesight.ml import (
    aggregate_order_band_summaries,
    extract_order_band_summary,
    order_band_summary_from_dict,
    order_band_summary_to_dict,
)
from phasesight.storage import StorageManager

router = APIRouter(prefix="/baselines", tags=["baselines"])


def _flatten_axis(axis_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    if not axis_dict:
        return None
    res = dict(axis_dict)
    for feat in ("dominant_frequency_hz", "rms_displacement_px", "peak_to_median_db", "second_harmonic_ratio"):
        sub = axis_dict.get(feat)
        if isinstance(sub, dict):
            res[f"{feat}_median"] = sub.get("median")
            res[f"{feat}_mad"] = sub.get("mad_scaled")
    return res


@router.get("")
def list_baselines(
    asset_id: str | None = None, storage: StorageManager = Depends(get_storage)
) -> list[dict[str, Any]]:
    """List stored baselines, optionally filtered by asset."""
    if asset_id:
        baselines = storage.list_baselines_for_asset(asset_id)
    else:
        assets = storage.list_assets()
        baselines = []
        for a in assets:
            baselines.extend(storage.list_baselines_for_asset(a.asset_id))

    res_list = []
    for b in baselines:
        d = b.to_dict()
        rec = d.get("baseline_record") or {}
        d["x_baseline"] = _flatten_axis(rec.get("x_axis"))
        d["y_baseline"] = _flatten_axis(rec.get("y_axis"))
        d["run_ids"] = rec.get("baseline_run_ids", [])
        res_list.append(sanitize_json(d))

    return res_list


@router.post("/build", status_code=status.HTTP_201_CREATED)
def build_new_baseline(
    request: BaselineBuildRequest, storage: StorageManager = Depends(get_storage)
) -> dict[str, Any]:
    """Aggregate N >= 3 healthy inspection runs into an immutable statistical baseline."""
    asset = storage.get_asset(request.asset_id)
    if not asset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{request.asset_id}' not found.",
        )

    runs: list[dict[str, Any]] = []
    for rid in request.run_ids:
        rec = storage.get_inspection_run(rid)
        if not rec:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{rid}' not found.",
            )
        runs.append(rec.summary)

    try:
        baseline_record = build_baseline(
            runs=runs,
            asset_id=request.asset_id,
            require_valid_axes=request.require_valid_axes,
            notes=request.notes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )

    camera_settings: dict[str, Any] = {}
    if asset.nominal_speed_rpm and float(asset.nominal_speed_rpm) > 0:
        nom_rpm = float(asset.nominal_speed_rpm)
        x_sums, y_sums = [], []
        for rid in request.run_ids:
            rec = storage.get_inspection_run(rid)
            if not rec:
                continue
            cached_obs = (rec.summary or {}).get("order_band_summary")
            if isinstance(cached_obs, dict) and cached_obs.get("nominal_rpm") == nom_rpm:
                if isinstance(cached_obs.get("x"), dict):
                    x_sums.append(order_band_summary_from_dict(cached_obs["x"]))
                if isinstance(cached_obs.get("y"), dict):
                    y_sums.append(order_band_summary_from_dict(cached_obs["y"]))
                continue
            if rec.npz_rel_path:
                try:
                    arrs = storage.load_run_arrays(rec.npz_rel_path)
                    f_u = 0.45 * float(rec.measured_fps or (rec.summary or {}).get("fps_used") or 30.0)
                    for arr_list, f_a, p_a in (
                        (x_sums, arrs.x_frequencies_hz, arrs.x_psd_px2_per_hz),
                        (y_sums, arrs.y_frequencies_hz, arrs.y_psd_px2_per_hz),
                    ):
                        if f_a is not None and p_a is not None and len(f_a) >= 4:
                            eff_u = min(f_u, float(f_a[-1]))
                            if eff_u > 2.0:
                                arr_list.append(
                                    extract_order_band_summary(
                                        f_a, p_a, nominal_rpm=nom_rpm, f_usable_hz=eff_u
                                    )
                                )
                except Exception:
                    pass
        if x_sums or y_sums:
            camera_settings["ml_baseline_order_summary"] = {
                "nominal_rpm": nom_rpm,
                "x": order_band_summary_to_dict(aggregate_order_band_summaries(x_sums))
                if x_sums
                else None,
                "y": order_band_summary_to_dict(aggregate_order_band_summaries(y_sums))
                if y_sums
                else None,
            }

    stored = storage.create_baseline(
        asset_id=request.asset_id,
        baseline_record=baseline_record,
        camera_settings=camera_settings,
        notes=request.notes,
    )
    result = stored.to_dict()
    result["x_baseline"] = _flatten_axis(baseline_record.x_axis.to_dict())
    result["y_baseline"] = _flatten_axis(baseline_record.y_axis.to_dict())
    result["run_ids"] = baseline_record.baseline_run_ids
    return sanitize_json(result)
