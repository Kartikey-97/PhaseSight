"""Idempotent startup seeding of curated healthy baselines for first-click AI Diagnostics."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from backend.presets import CURATED_PRESETS, get_preset, resolve_video_path
from phasesight.baseline import SpatialBaseline
from phasesight.diagnostics import run_two_layer_diagnostics
from phasesight.storage import StorageManager, mesh_arrays_from_result
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors.models import CameraCalibration, OdsResult, VirtualSensorSpec

logger = logging.getLogger(__name__)

PORTABLE_BASELINE_ASSET_ID = "portable_rotor_bench"
PORTABLE_BASELINE_ID = "sb_portable_healthy_510rpm"
PORTABLE_BASELINE_RUN_ID = "mesh_seed_portable_510rpm"


def seed_system_preset_calibrations(storage: StorageManager) -> int:
    """Persist built-in preset calibrations under '__system__' so all workspaces can read them.

    Also upgrades any legacy 'default'-owned copies of built-in preset calibrations or
    seeded baseline records left over from pre-v3 databases.
    """
    seeded_count = 0
    for preset in CURATED_PRESETS.values():
        cal_dict = preset.get("default_calibration")
        if not isinstance(cal_dict, dict):
            continue
        try:
            cal = CameraCalibration.from_dict(cal_dict)
            storage.save_calibration(cal, asset_id=None, owner_id="__system__")
            seeded_count += 1
        except Exception as exc:
            logger.warning(
                "Could not seed preset calibration '%s': %s",
                cal_dict.get("calibration_id"),
                exc,
            )

    # Ensure legacy v2->v3 migrated seeded baseline records are visible to all workspaces
    try:
        with storage._tx() as cur:
            cur.execute(
                "UPDATE spatial_baselines SET owner_id = '__system__' WHERE baseline_id = ? AND owner_id = 'default';",
                (PORTABLE_BASELINE_ID,),
            )
            cur.execute(
                "UPDATE mesh_runs SET owner_id = '__system__' WHERE run_id = ? AND owner_id = 'default';",
                (PORTABLE_BASELINE_RUN_ID,),
            )
    except Exception as exc:
        logger.warning("Could not normalize seeded baseline ownership: %s", exc)
    return seeded_count


def seed_default_healthy_baselines(
    storage: StorageManager,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Ensure curated healthy reference baselines exist on fresh/ephemeral startup.

    Idempotent: returns immediately if the pre-seeded healthy baseline already exists.
    Never overwrites user-created baselines or raises during app boot.
    """
    if storage.get_spatial_baseline(PORTABLE_BASELINE_ID) is not None:
        return {"seeded": False, "baseline_id": PORTABLE_BASELINE_ID, "reason": "already_exists"}

    preset = get_preset("portable_baseline", base_dir=base_dir)
    if preset is None or not preset.get("exists"):
        return {"seeded": False, "baseline_id": PORTABLE_BASELINE_ID, "reason": "preset_missing"}

    try:
        video_path = resolve_video_path(
            "portable_baseline",
            None,
            storage.storage_root / "uploads",
            base_dir=base_dir,
        )
    except Exception as exc:
        logger.warning("Skipping portable healthy baseline seed (video unavailable): %s", exc)
        return {"seeded": False, "baseline_id": PORTABLE_BASELINE_ID, "reason": str(exc)}

    t_roi = dict(preset["default_target_roi"])
    a_roi = dict(preset["default_anchor_roi"])
    nominal_rpm = float(preset.get("recommended_nominal_rpm") or 510.0)
    fps_override = float(preset.get("recommended_fps_override") or 60.0)
    exposure_us = float(preset.get("recommended_exposure_us") or 1000.0)
    nperseg = int(preset.get("recommended_nperseg") or 128)

    if storage.get_asset(PORTABLE_BASELINE_ASSET_ID) is None:
        storage.create_asset(
            asset_id=PORTABLE_BASELINE_ASSET_ID,
            name="Portable Rotor Bench (510 RPM)",
            target_roi=t_roi,
            anchor_roi=a_roi,
            expected_fps=fps_override,
            nominal_speed_rpm=nominal_rpm,
            description="Curated 510 RPM portable benchmark fixture with pre-seeded healthy baseline.",
        )

    sensors = [
        VirtualSensorSpec(
            sensor_id="T1",
            label="Primary Rotor Bearing",
            role="TARGET",
            asset_id=PORTABLE_BASELINE_ASSET_ID,
            bbox_xywh=(int(t_roi["x"]), int(t_roi["y"]), 80, 80),
            ref_center_px=(float(t_roi["x"]) + 40.0, float(t_roi["y"]) + 40.0),
            tracker_algo="AUTO",
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="T2",
            label="Drive End Housing",
            role="TARGET",
            asset_id=PORTABLE_BASELINE_ASSET_ID,
            bbox_xywh=(int(t_roi["x"]) + 80, int(t_roi["y"]) + 80, 80, 80),
            ref_center_px=(float(t_roi["x"]) + 120.0, float(t_roi["y"]) + 120.0),
            tracker_algo="AUTO",
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="A1",
            label="Static Reference Anchor",
            role="STATIC_ANCHOR",
            asset_id=PORTABLE_BASELINE_ASSET_ID,
            bbox_xywh=(int(a_roi["x"]), int(a_roi["y"]), 80, 80),
            ref_center_px=(float(a_roi["x"]) + 40.0, float(a_roi["y"]) + 40.0),
            tracker_algo="AUTO",
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]

    mesh_res = analyse_video_mesh(
        video_path,
        sensors,
        fps_override=fps_override,
        nperseg=nperseg,
        shutter_mode="GLOBAL",
        exposure_us=exposure_us,
        nominal_rpm=nominal_rpm,
    )
    mesh_res["machine_type"] = "ROTATING"

    diag_v2 = run_two_layer_diagnostics(
        mesh_res,
        spatial_baseline=None,
        nominal_rpm=nominal_rpm,
        primary_sensor_id="T1",
        machine_type="ROTATING",
    ).to_dict()
    l1 = diag_v2.get("layer1_physics")
    if isinstance(l1, dict):
        l1["hypotheses"] = []

    arrays = mesh_arrays_from_result(mesh_res)
    storage.save_mesh_run(
        summary=mesh_res,
        arrays=arrays,
        asset_id=PORTABLE_BASELINE_ASSET_ID,
        calibration_id=None,
        spatial_baseline_id=None,
        diagnostics_v2=diag_v2,
        run_id=PORTABLE_BASELINE_RUN_ID,
        owner_id="__system__",
    )

    refs: dict[str, OdsResult] = {}
    sensor_ids: list[str] = []
    for ods_obj in mesh_res.get("ods_results") or []:
        ods = ods_obj if isinstance(ods_obj, OdsResult) else OdsResult.from_dict(ods_obj)
        refs[f"{ods.frequency_hz:.2f}"] = ods
        if not sensor_ids:
            sensor_ids = list(ods.sensor_ids)

    if not refs:
        return {"seeded": False, "baseline_id": PORTABLE_BASELINE_ID, "reason": "no_ods_results"}

    sb = SpatialBaseline(
        baseline_id=PORTABLE_BASELINE_ID,
        asset_id=PORTABLE_BASELINE_ASSET_ID,
        sensor_ids=sensor_ids,
        reference_ods_by_freq=refs,
        notes=(
            "Pre-seeded healthy 510 RPM reference baseline "
            f"[source_run_id:{PORTABLE_BASELINE_RUN_ID}]"
        ),
    )
    storage.save_spatial_baseline(sb, owner_id="__system__")
    logger.info("Seeded healthy SpatialBaseline '%s' (%d ODS freqs)", PORTABLE_BASELINE_ID, len(refs))
    return {"seeded": True, "baseline_id": PORTABLE_BASELINE_ID, "run_id": PORTABLE_BASELINE_RUN_ID}


def should_auto_seed_on_startup() -> bool:
    """Return True when running as a live server (skip inside isolated pytest runs)."""
    if os.environ.get("PHASESIGHT_DISABLE_AUTO_SEED", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return True
