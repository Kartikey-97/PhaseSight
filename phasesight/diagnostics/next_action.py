"""Deterministic Next-Inspection Decision Engine for PhaseSight."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Mapping, Sequence


ActionPriority = Literal["BLOCKER", "RECOMMENDED", "VERIFY"]
UiActionHook = Literal["save_baseline", "open_calibrate", "open_settings"]


@dataclass(frozen=True)
class NextInspectionAction:
    """Single concrete next-step recommendation telling the user what to do and what it unlocks."""

    priority: ActionPriority
    code: str
    title: str
    detail: str
    unlocks: str
    ui_action: UiActionHook | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snap_standard_fps(min_hz: float) -> int:
    req_fps = max(30.0, float(min_hz) / 0.42)
    for preset_fps in (60, 120, 250, 500, 1000):
        if preset_fps >= req_fps:
            return preset_fps
    return int(math.ceil(req_fps / 100.0) * 100)


def build_next_inspection_plan(
    *,
    validity_state: str | None,
    validity_reasons: Sequence[str] = (),
    calibration_level: str | None = None,
    machine_type: str | None = "ROTATING",
    nominal_rpm: float | None = None,
    f_usable_hz: float | None = None,
    layer2_status: str | None = None,
    layer2_reason: str | None = None,
    observability_tier: str | None = None,
    has_baseline: bool = False,
    top_candidate: str | None = None,
    top_anchor_rms_px: float | None = None,
) -> list[dict[str, Any]]:
    """Build 1-3 concrete, ranked inspection/acquisition actions grounded in metrology gates & ML state."""
    reasons = {str(r) for r in validity_reasons}
    actions: list[NextInspectionAction] = []
    seen_codes: set[str] = set()

    def _add(action: NextInspectionAction) -> None:
        if action.code not in seen_codes and len(actions) < 3:
            seen_codes.add(action.code)
            actions.append(action)

    # 1. Hard Physical Blockers (anchor, shake, roll, parallax, texture, Nyquist ceiling)
    if "CONTAMINATED_ANCHOR" in reasons:
        rms_note = f" (measured anchor motion {top_anchor_rms_px:.3f} px)" if top_anchor_rms_px is not None else ""
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="RELOCATE_ANCHOR",
                title="Relocate Reference Anchor to Stationary Frame",
                detail=(
                    f"The static anchor region is vibrating{rms_note}, coupling bedplate motion into target channels. "
                    "Place an Anchor box on a rigid building column, guard, or isolated mount."
                ),
                unlocks="Unlocks valid ODS mode shape & AI fault ranking",
                ui_action="open_settings",
            )
        )

    if "EXCESSIVE_CAMERA_SHAKE" in reasons or "EXCESSIVE_CAMERA_ROLL" in reasons:
        kind = "roll" if "EXCESSIVE_CAMERA_ROLL" in reasons else "camera shake"
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="STABILIZE_MOUNT",
                title="Stabilize Tripod or Camera Mount",
                detail=(
                    f"Excessive {kind} exceeded the ego-motion residual ceiling. Rigidly clamp the tripod or "
                    "add >= 4 coplanar stationary background anchors."
                ),
                unlocks="Clears motion-blur / ego-motion lock",
                ui_action="open_settings",
            )
        )

    if "PARALLAX_EXCEEDS_SNR" in reasons or "DEGRADED_PARALLAX_UNVERIFIED" in reasons:
        is_blocker = validity_state == "REJECTED" or "PARALLAX_EXCEEDS_SNR" in reasons
        _add(
            NextInspectionAction(
                priority="BLOCKER" if is_blocker else "RECOMMENDED",
                code="VERIFY_COPLANAR_ALIGNMENT",
                title="Align Anchor Coplanar with Machine Target",
                detail=(
                    "Out-of-plane depth parallax between anchor and target distorts apparent motion during camera shake. "
                    "Move the anchor onto the same physical plane or calibrate planar homography."
                ),
                unlocks="Eliminates perspective parallax bias",
                ui_action="open_calibrate",
            )
        )

    if "REJECTED_LOW_TEXTURE" in reasons or "LOW_TEXTURE_SNR" in reasons or "NO_VALID_SENSORS" in reasons:
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="IMPROVE_TEXTURE_LIGHTING",
                title="Select High-Contrast Texture or Improve Lighting",
                detail=(
                    "Target boxes lack trackable edge or speckle contrast (< minimum gradient SNR). "
                    "Move target ROIs onto bolts, flanges, or markings and raise illumination."
                ),
                unlocks="Restores sub-pixel tracking lock",
                ui_action="open_settings",
            )
        )

    if "REJECTED_SATURATED" in reasons:
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="REDUCE_EXPOSURE_GLARE",
                title="Reduce Camera Exposure or Avoid Specular Glare",
                detail=(
                    "Sensor pixels clipped near pure black (<=2) or pure white (>=253), corrupting sub-pixel gradients. "
                    "Lower lens exposure/gain or move ROIs away from mirror reflections."
                ),
                unlocks="Restores linear grayscale texture for IC-GN tracking",
                ui_action="open_settings",
            )
        )

    if "TRACKING_CORRELATION_LOW" in reasons:
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="RESTORE_TRACKING_CORRELATION",
                title="Improve Target Pattern or Tracking Lock",
                detail=(
                    "Mean ZNCC correlation fell below the sub-pixel lock threshold across frames. "
                    "Re-center target ROIs on rigid matte features or increase texture size."
                ),
                unlocks="Restores >=90% frame-to-frame ZNCC correlation",
                ui_action="open_settings",
            )
        )

    if "TIMESTAMP_JITTER_EXCESSIVE" in reasons or "DROPPED_FRAMES_EXCESSIVE" in reasons:
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="STABILIZE_FRAME_TIMING",
                title="Eliminate Dropped Frames or Set True Camera FPS",
                detail=(
                    "Capture timing exhibited excessive dropped frames or interval jitter, aliasing spectral bins. "
                    "Close background capture load or lock hardware trigger / verified FPS."
                ),
                unlocks="Restores uniform spectral timebase",
                ui_action="open_settings",
            )
        )

    if "INSUFFICIENT_ANCHORS" in reasons:
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="ADD_STATIONARY_ANCHORS",
                title="Place Stationary Background Anchors",
                detail=(
                    "At least one uncontaminated stationary anchor ROI is required to separate machine motion from camera tripod shake."
                ),
                unlocks="Unlocks ego-motion separation & physical validity",
                ui_action="open_settings",
            )
        )

    if "FUNDAMENTAL_ABOVE_NYQUIST" in reasons or "INSUFFICIENT_BANDWIDTH" in reasons:
        f1 = (float(nominal_rpm) / 60.0) if (nominal_rpm and nominal_rpm > 0) else 25.0
        rec_fps = _snap_standard_fps(3.5 * f1)
        _add(
            NextInspectionAction(
                priority="BLOCKER" if "FUNDAMENTAL_ABOVE_NYQUIST" in reasons else "RECOMMENDED",
                code="INCREASE_CAMERA_FPS",
                title=f"Capture at >= {rec_fps} FPS for Full Harmonic Bandwidth",
                detail=(
                    f"Current camera bandwidth is too low relative to shaft speed ({nominal_rpm or 0:.0f} RPM). "
                    f"Switch Settings FPS or re-record at >= {rec_fps} FPS to resolve 1X–3X harmonics without aliasing."
                ),
                unlocks="Unlocks TIER_3X unbalance / alignment / looseness separation",
                ui_action="open_settings",
            )
        )

    # 2. Missing Healthy Baseline (for valid/degraded rotating runs)
    if (
        not has_baseline
        and machine_type == "ROTATING"
        and validity_state != "REJECTED"
        and layer2_status == "OUTSIDE_ENVELOPE"
        and layer2_reason
        and "baseline" in layer2_reason.lower()
    ):
        _add(
            NextInspectionAction(
                priority="RECOMMENDED",
                code="ESTABLISH_BASELINE",
                title="Save a Healthy Baseline from This Camera Angle",
                detail=(
                    "Baseline-relative delta features prevent false alarms across different cameras and mounts. "
                    "Pin this clip (if healthy) or record 3 healthy baseline runs first."
                ),
                unlocks="Activates AI fault ranking & repair verification",
                ui_action="save_baseline",
            )
        )

    # 3. Calibration Improvement (PIXEL_ONLY)
    if ("PIXEL_ONLY" in reasons or "PIXEL_ONLY_UNCALIBRATED" in reasons or calibration_level == "PIXEL_ONLY") and validity_state != "REJECTED":
        _add(
            NextInspectionAction(
                priority="RECOMMENDED",
                code="CALIBRATE_PLANAR_SCALE",
                title="Run 4-Point Planar Calibration",
                detail="Define 4 known planar points (or a reference scale) to convert pixel amplitudes into physical millimeters (mm).",
                unlocks="Upgrades Trust state from Uncalibrated (px) to Calibrated (mm)",
                ui_action="open_calibrate",
            )
        )

    # 4. Bandwidth expansion hint when in TIER_2X
    if (
        observability_tier == "TIER_2X"
        and nominal_rpm
        and nominal_rpm > 0
        and validity_state != "REJECTED"
    ):
        rec_fps = _snap_standard_fps(3.3 * (float(nominal_rpm) / 60.0))
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="EXPAND_TO_TIER_3X",
                title=f"Capture >= {rec_fps} FPS to Cover 3X Looseness",
                detail=(
                    f"Usable ceiling ({f_usable_hz or 0:.1f} Hz) currently bounds inference to 1X/2X (unbalance & misalignment). "
                    f"Higher frame rate ({rec_fps}+ FPS) expands observability past 3X."
                ),
                unlocks="Enables 3-class fault ranking incl. looseness",
                ui_action="open_settings",
            )
        )

    # 5. Outcome-specific verification actions
    if layer2_status == "UNKNOWN_FAULT_PATTERN":
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="VERIFY_WITH_ACCELEROMETER",
                title="Inspect Bearings / Rub with Contact Accelerometer",
                detail="Elevated non-synchronous broadband energy sits outside the optical 1X–4X shaft manifold; check high-frequency impact envelopes.",
                unlocks="Confirms bearing, cavitation, or rub faults",
                ui_action=None,
            )
        )
    elif layer2_status == "MECHANISM_UNCERTAIN":
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="DISAMBIGUATE_ORTHOGONAL_VIEW",
                title="Add Orthogonal View or Independent Probe Check",
                detail="Harmonic deltas sit near the decision margin or baseline floor; capture a perpendicular view or verify load parity.",
                unlocks="Improves fault class separation margin",
                ui_action=None,
            )
        )
    elif layer2_status == "CANDIDATE_MECHANISMS":
        cand_map = {
            "unbalance": ("Verify Rotor Balance & Clean Impeller", "Confirms 1X mass distribution and supports post-repair check"),
            "misalignment": ("Check Coupling Alignment & Soft-Foot Shims", "Verifies angular/parallel offset driving 2X response"),
            "looseness": ("Inspect Anchor Bolts, Pedestal & Grout Torque", "Confirms structural looseness driving multi-harmonic response"),
        }
        ttl, unl = cand_map.get(
            top_candidate or "",
            ("Perform Targeted Mechanical Inspection", "Confirms optical screening candidate physically"),
        )
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="PHYSICAL_CONFIRMATION_CHECK",
                title=ttl,
                detail="Optical screening prioritizes candidates for inspection; confirm physically and run a post-repair comparison after adjustment.",
                unlocks=unl,
                ui_action=None,
            )
        )
    elif machine_type == "STRUCTURAL" and validity_state != "REJECTED":
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="COMPARE_MODAL_BASELINE",
                title="Pin Structural Modal Baseline or Inspect Nodal Lines",
                detail="Compare natural frequencies (f1, f2) and ODS mode shape against a healthy reference to track structural stiffening or damage.",
                unlocks="Enables modal shift & MAC tracking",
                ui_action="save_baseline",
            )
        )
    elif validity_state == "REJECTED" or layer2_status == "MEASUREMENT_REJECTED":
        _add(
            NextInspectionAction(
                priority="BLOCKER",
                code="REACQUIRE_VALID_CLIP",
                title="Resolve Physical Gate Lock Before Interpreting",
                detail=(
                    "Physical metrology gates rejected this capture; resolve sensor tracking, frame timing, anchor, or mount stability issues and re-acquire."
                ),
                unlocks="Clears Hard AI Interlock",
                ui_action="open_settings",
            )
        )
    elif layer2_status == "WITHIN_BASELINE" or not actions:
        _add(
            NextInspectionAction(
                priority="VERIFY",
                code="ROUTINE_RESCREEN",
                title="Continue Scheduled Optical Screening",
                detail="Current signatures remain consistent with baseline or cleared valid checks; re-screen after operating load or maintenance changes.",
                unlocks="Maintains longitudinal asset audit trail",
                ui_action=None,
            )
        )

    priority_rank = {"BLOCKER": 0, "RECOMMENDED": 1, "VERIFY": 2}
    actions.sort(key=lambda a: priority_rank.get(a.priority, 9))
    return [a.to_dict() for a in actions[:3]]
