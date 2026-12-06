"""Complex Operational Deflection Shape interpolation restricted strictly inside measured convex hull."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial import ConvexHull, Delaunay, QhullError

from phasesight.metrology.validity import (
    CROSS_PHASE,
    ODS,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    MeasurementValidity,
)
from phasesight.virtual_sensors.models import OdsResult


VibeFieldStatus = Literal[
    "OK",
    "INSUFFICIENT_VALID_SENSORS",
    "COLLINEAR_1D_SUPPORT",
    "BLOCKED_BY_METROLOGY_GATE",
]


def _grid_to_json(arr: np.ndarray | None) -> list[list[float | None]] | None:
    if arr is None:
        return None
    out: list[list[float | None]] = []
    for row in arr:
        out.append([float(v) if math.isfinite(float(v)) else None for v in row])
    return out


@dataclass(frozen=True)
class VibeFieldResult:
    """Delaunay convex-hull interpolated complex ODS amplitude/phase field (zero extrapolation)."""

    status: VibeFieldStatus
    frequency_hz: float
    grid_width: int
    grid_height: int
    frame_width: int
    frame_height: int
    valid_sensor_ids: list[str]
    sensor_positions_px: dict[str, tuple[float, float]]
    hull_vertices_px: list[tuple[float, float]]
    amplitude_grid: np.ndarray  # (grid_height, grid_width), NaN outside convex hull
    real_grid: np.ndarray  # (grid_height, grid_width), NaN outside convex hull
    imag_grid: np.ndarray  # (grid_height, grid_width), NaN outside convex hull
    lono_rel_error: float | None
    lono_method: str | None = None
    lono_evaluated_count: int = 0
    baseline_diff_mag_grid: np.ndarray | None = None  # |z_cur - z_base|, NaN outside
    baseline_amp_delta_grid: np.ndarray | None = None  # |A_cur| - |A_base|, NaN outside
    disclosure_note: str = (
        "Interpolated strictly inside measured sensor Convex Hull (NaN outside; zero spatial extrapolation)."
    )
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize VibeField grids and LONO metrics to strict NaN-free JSON."""
        return {
            "status": self.status,
            "frequency_hz": float(self.frequency_hz),
            "grid_width": int(self.grid_width),
            "grid_height": int(self.grid_height),
            "frame_width": int(self.frame_width),
            "frame_height": int(self.frame_height),
            "valid_sensor_ids": list(self.valid_sensor_ids),
            "sensor_positions_px": {
                k: [float(v[0]), float(v[1])] for k, v in self.sensor_positions_px.items()
            },
            "hull_vertices_px": [[float(x), float(y)] for x, y in self.hull_vertices_px],
            "amplitude_grid": _grid_to_json(self.amplitude_grid),
            "real_grid": _grid_to_json(self.real_grid),
            "imag_grid": _grid_to_json(self.imag_grid),
            "lono_rel_error": float(self.lono_rel_error) if self.lono_rel_error is not None else None,
            "lono_method": self.lono_method,
            "lono_evaluated_count": int(self.lono_evaluated_count),
            "baseline_diff_mag_grid": _grid_to_json(self.baseline_diff_mag_grid),
            "baseline_amp_delta_grid": _grid_to_json(self.baseline_amp_delta_grid),
            "disclosure_note": self.disclosure_note,
            "reasons": list(self.reasons),
        }


def _points_span_2d(pts: np.ndarray) -> bool:
    if len(pts) < 3:
        return False
    centered = pts - np.mean(pts, axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    s1 = float(svals[0])
    s2 = float(svals[1]) if len(svals) > 1 else 0.0
    # Require >= 4% cross-axis principal span so 1D shaft lines/needles trigger COLLINEAR_1D_SUPPORT
    return s1 > 1e-6 and s2 >= 2.0 and (s2 / s1) >= 0.04


def _is_sliver_hull(pts: np.ndarray, hull: ConvexHull) -> bool:
    """Return True if 2D ConvexHull is an elongated sliver with negligible 2D interior area."""
    hv = pts[hull.vertices]
    if len(hv) < 3:
        return True
    dists = np.linalg.norm(hv[:, None, :] - hv[None, :, :], axis=2)
    diam = float(np.max(dists)) if dists.size > 0 else 0.0
    if diam <= 1e-6:
        return True
    area_ratio = float(hull.volume) / (diam * diam)
    return area_ratio < 0.02


def _interpolate_complex_surface(
    tri: Delaunay,
    z_vals: np.ndarray,
    grid_pts: np.ndarray,
    inside_mask: np.ndarray,
    method: Literal["linear", "cubic"],
) -> tuple[np.ndarray, np.ndarray]:
    re_vals = np.asarray(z_vals.real, dtype=np.float64)
    im_vals = np.asarray(z_vals.imag, dtype=np.float64)
    if method == "cubic" and len(z_vals) >= 4:
        try:
            interp_re = CloughTocher2DInterpolator(tri, re_vals, fill_value=np.nan)
            interp_im = CloughTocher2DInterpolator(tri, im_vals, fill_value=np.nan)
            out_re = interp_re(grid_pts)
            out_im = interp_im(grid_pts)
            if np.any(np.isfinite(out_re[inside_mask])):
                return (
                    np.where(inside_mask, out_re, np.nan),
                    np.where(inside_mask, out_im, np.nan),
                )
        except Exception:
            pass

    interp_re = LinearNDInterpolator(tri, re_vals, fill_value=np.nan)
    interp_im = LinearNDInterpolator(tri, im_vals, fill_value=np.nan)
    out_re = interp_re(grid_pts)
    out_im = interp_im(grid_pts)
    return (
        np.where(inside_mask, out_re, np.nan),
        np.where(inside_mask, out_im, np.nan),
    )


def _compute_lono_error(
    pts: np.ndarray,
    z_vals: np.ndarray,
    method: Literal["linear", "cubic"],
) -> tuple[float | None, str | None, int]:
    """Compute Leave-One-Node-Out interpolation relative complex error across >= 4 valid sensors."""
    n = len(pts)
    if n < 4:
        return None, None, 0

    interior_errs_sq: list[float] = []
    interior_refs_sq: list[float] = []
    for k in range(n):
        train_idx = [j for j in range(n) if j != k]
        train_pts = pts[train_idx]
        if not _points_span_2d(train_pts):
            continue
        try:
            tri_k = Delaunay(train_pts)
        except QhullError:
            continue
        if int(tri_k.find_simplex(pts[[k]])[0]) < 0:
            continue
        train_z = z_vals[train_idx]
        if method == "cubic" and len(train_pts) >= 4:
            try:
                p_re = float(CloughTocher2DInterpolator(tri_k, train_z.real)(pts[[k]])[0])
                p_im = float(CloughTocher2DInterpolator(tri_k, train_z.imag)(pts[[k]])[0])
            except Exception:
                p_re = float(LinearNDInterpolator(tri_k, train_z.real)(pts[[k]])[0])
                p_im = float(LinearNDInterpolator(tri_k, train_z.imag)(pts[[k]])[0])
        else:
            p_re = float(LinearNDInterpolator(tri_k, train_z.real)(pts[[k]])[0])
            p_im = float(LinearNDInterpolator(tri_k, train_z.imag)(pts[[k]])[0])
        if math.isfinite(p_re) and math.isfinite(p_im):
            diff = (p_re + 1j * p_im) - z_vals[k]
            interior_errs_sq.append(float(abs(diff) ** 2))
            interior_refs_sq.append(float(abs(z_vals[k]) ** 2))

    if interior_errs_sq:
        denom = math.sqrt(sum(interior_refs_sq))
        rel = math.sqrt(sum(interior_errs_sq)) / denom if denom > 1e-12 else 0.0
        return float(rel), "INTERIOR_DELAUNAY_LONO", len(interior_errs_sq)

    # All nodes lie on the convex hull boundary (e.g., 4 corners): evaluate OLS linear plane LONO
    b_errs_sq: list[float] = []
    b_refs_sq: list[float] = []
    for k in range(n):
        train_idx = [j for j in range(n) if j != k]
        train_pts = pts[train_idx]
        if not _points_span_2d(train_pts):
            continue
        a_mat = np.column_stack([train_pts[:, 0], train_pts[:, 1], np.ones(len(train_pts), dtype=np.float64)])
        coef_re, *_ = np.linalg.lstsq(a_mat, z_vals[train_idx].real, rcond=None)
        coef_im, *_ = np.linalg.lstsq(a_mat, z_vals[train_idx].imag, rcond=None)
        x_q = np.array([pts[k, 0], pts[k, 1], 1.0], dtype=np.float64)
        pred_z = complex(float(x_q @ coef_re), float(x_q @ coef_im))
        diff = pred_z - z_vals[k]
        b_errs_sq.append(float(abs(diff) ** 2))
        b_refs_sq.append(float(abs(z_vals[k]) ** 2))

    if b_errs_sq:
        denom = math.sqrt(sum(b_refs_sq))
        rel = math.sqrt(sum(b_errs_sq)) / denom if denom > 1e-12 else 0.0
        return float(rel), "BOUNDARY_LINEAR_PLANE_LONO", len(b_errs_sq)

    return None, None, 0


def compute_vibefield(
    ods: OdsResult,
    sensor_positions_px: Mapping[str, tuple[float, float]],
    grid_width: int = 96,
    grid_height: int = 64,
    frame_width: int = 1280,
    frame_height: int = 720,
    baseline_ods: OdsResult | None = None,
    *,
    interpolation_method: Literal["linear", "cubic"] = "linear",
    validity: MeasurementValidity | None = None,
) -> VibeFieldResult:
    """Interpolate complex ODS phasors strictly inside the convex hull of >= 3 valid sensors."""
    gw = max(4, int(grid_width))
    gh = max(4, int(grid_height))
    fw = max(4, int(frame_width))
    fh = max(4, int(frame_height))

    nan_grid = np.full((gh, gw), np.nan, dtype=np.float64)

    valid_ids: list[str] = []
    pts_list: list[tuple[float, float]] = []
    z_list: list[complex] = []
    pos_out: dict[str, tuple[float, float]] = {}

    for sid, amp, phi_deg, is_ok in zip(ods.sensor_ids, ods.amplitudes, ods.phases_deg, ods.valid_mask):
        if not is_ok or sid not in sensor_positions_px:
            continue
        px, py = sensor_positions_px[sid]
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        valid_ids.append(sid)
        pts_list.append((float(px), float(py)))
        pos_out[sid] = (float(px), float(py))
        rad = math.radians(float(phi_deg))
        z_list.append(float(amp) * complex(math.cos(rad), math.sin(rad)))

    if validity is not None:
        gate_reasons: list[str] = []
        if validity.validity_state == "REJECTED":
            gate_reasons.append("Measurement validity is REJECTED; phase-resolved VibeField blocked.")
        if REASON_DEGRADED_PARALLAX_UNVERIFIED in validity.reasons:
            gate_reasons.append("Unverified ego-motion parallax (DEGRADED_PARALLAX_UNVERIFIED); VibeField blocked.")
        if CROSS_PHASE not in validity.permitted_analyses or ODS not in validity.permitted_analyses:
            gate_reasons.append(
                "Cross-phase / ODS stripped from permitted_analyses; phase-resolved VibeField blocked."
            )
        p_max = validity.frequency_envelope.phase_f_max_hz
        if p_max is None or float(ods.frequency_hz) > float(p_max):
            gate_reasons.append(
                f"Query frequency {ods.frequency_hz:.2f} Hz exceeds safe phase limit ({p_max}); VibeField blocked."
            )
        if gate_reasons:
            return VibeFieldResult(
                status="BLOCKED_BY_METROLOGY_GATE",
                frequency_hz=float(ods.frequency_hz),
                grid_width=gw,
                grid_height=gh,
                frame_width=fw,
                frame_height=fh,
                valid_sensor_ids=valid_ids,
                sensor_positions_px=pos_out,
                hull_vertices_px=[],
                amplitude_grid=nan_grid.copy(),
                real_grid=nan_grid.copy(),
                imag_grid=nan_grid.copy(),
                lono_rel_error=None,
                lono_method=None,
                lono_evaluated_count=0,
                reasons=gate_reasons,
            )

    pts = np.asarray(pts_list, dtype=np.float64)
    z_vals = np.asarray(z_list, dtype=np.complex128)

    if len(valid_ids) < 3:
        return VibeFieldResult(
            status="INSUFFICIENT_VALID_SENSORS",
            frequency_hz=float(ods.frequency_hz),
            grid_width=gw,
            grid_height=gh,
            frame_width=fw,
            frame_height=fh,
            valid_sensor_ids=valid_ids,
            sensor_positions_px=pos_out,
            hull_vertices_px=[],
            amplitude_grid=nan_grid.copy(),
            real_grid=nan_grid.copy(),
            imag_grid=nan_grid.copy(),
            lono_rel_error=None,
            lono_method=None,
            lono_evaluated_count=0,
            reasons=[
                f"Need >= 3 valid coherent sensors for VibeField; got {len(valid_ids)}."
            ],
        )

    if not _points_span_2d(pts):
        return VibeFieldResult(
            status="COLLINEAR_1D_SUPPORT",
            frequency_hz=float(ods.frequency_hz),
            grid_width=gw,
            grid_height=gh,
            frame_width=fw,
            frame_height=fh,
            valid_sensor_ids=valid_ids,
            sensor_positions_px=pos_out,
            hull_vertices_px=[],
            amplitude_grid=nan_grid.copy(),
            real_grid=nan_grid.copy(),
            imag_grid=nan_grid.copy(),
            lono_rel_error=None,
            lono_method=None,
            lono_evaluated_count=0,
            reasons=[
                "Sensor geometry forms a 1D collinear/narrow-span line (< 4% cross-axis ratio); render 1D beam profile instead of 2D surface."
            ],
        )

    try:
        hull = ConvexHull(pts)
        tri = Delaunay(pts)
    except QhullError as exc:
        return VibeFieldResult(
            status="COLLINEAR_1D_SUPPORT",
            frequency_hz=float(ods.frequency_hz),
            grid_width=gw,
            grid_height=gh,
            frame_width=fw,
            frame_height=fh,
            valid_sensor_ids=valid_ids,
            sensor_positions_px=pos_out,
            hull_vertices_px=[],
            amplitude_grid=nan_grid.copy(),
            real_grid=nan_grid.copy(),
            imag_grid=nan_grid.copy(),
            lono_rel_error=None,
            reasons=[f"Sensor triangulation failed (collinear/degenerate geometry): {exc}"],
        )

    if _is_sliver_hull(pts, hull):
        return VibeFieldResult(
            status="COLLINEAR_1D_SUPPORT",
            frequency_hz=float(ods.frequency_hz),
            grid_width=gw,
            grid_height=gh,
            frame_width=fw,
            frame_height=fh,
            valid_sensor_ids=valid_ids,
            sensor_positions_px=pos_out,
            hull_vertices_px=[(float(pts[v, 0]), float(pts[v, 1])) for v in hull.vertices],
            amplitude_grid=nan_grid.copy(),
            real_grid=nan_grid.copy(),
            imag_grid=nan_grid.copy(),
            lono_rel_error=None,
            reasons=[
                "Convex hull has degenerate/sliver 2D aspect ratio (< 2% area/span^2); render 1D deflection curve instead."
            ],
        )

    hull_vertices = [(float(pts[v, 0]), float(pts[v, 1])) for v in hull.vertices]
    xs = np.linspace(0.0, float(fw - 1), gw, dtype=np.float64)
    ys = np.linspace(0.0, float(fh - 1), gh, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    inside_mask = tri.find_simplex(grid_pts) >= 0

    re_flat, im_flat = _interpolate_complex_surface(tri, z_vals, grid_pts, inside_mask, interpolation_method)
    real_grid = re_flat.reshape(gh, gw)
    imag_grid = im_flat.reshape(gh, gw)
    amp_grid = np.hypot(real_grid, imag_grid)

    lono_err, lono_method, lono_n = _compute_lono_error(pts, z_vals, interpolation_method)

    diff_mag_grid: np.ndarray | None = None
    amp_delta_grid: np.ndarray | None = None
    if baseline_ods is not None:
        base_map = {
            sid: (float(amp), float(phi))
            for sid, amp, phi, ok in zip(
                baseline_ods.sensor_ids,
                baseline_ods.amplitudes,
                baseline_ods.phases_deg,
                baseline_ods.valid_mask,
            )
            if ok
        }
        shared_pts: list[tuple[float, float]] = []
        shared_cur_z: list[complex] = []
        shared_base_z: list[complex] = []
        for sid, pt, zc in zip(valid_ids, pts_list, z_list):
            if sid in base_map:
                ba, bp = base_map[sid]
                brad = math.radians(bp)
                shared_pts.append(pt)
                shared_cur_z.append(zc)
                shared_base_z.append(ba * complex(math.cos(brad), math.sin(brad)))

        if len(shared_pts) >= 3 and _points_span_2d(np.asarray(shared_pts, dtype=np.float64)):
            try:
                s_pts = np.asarray(shared_pts, dtype=np.float64)
                tri_b = Delaunay(s_pts)
                inside_b = tri_b.find_simplex(grid_pts) >= 0
                b_re, b_im = _interpolate_complex_surface(
                    tri_b,
                    np.asarray(shared_base_z, dtype=np.complex128),
                    grid_pts,
                    inside_b,
                    interpolation_method,
                )
                c_re, c_im = _interpolate_complex_surface(
                    tri_b,
                    np.asarray(shared_cur_z, dtype=np.complex128),
                    grid_pts,
                    inside_b,
                    interpolation_method,
                )
                b_re_g = b_re.reshape(gh, gw)
                b_im_g = b_im.reshape(gh, gw)
                c_re_g = c_re.reshape(gh, gw)
                c_im_g = c_im.reshape(gh, gw)
                diff_mag_grid = np.hypot(c_re_g - b_re_g, c_im_g - b_im_g)
                amp_delta_grid = np.hypot(c_re_g, c_im_g) - np.hypot(b_re_g, b_im_g)
            except QhullError:
                pass

    return VibeFieldResult(
        status="OK",
        frequency_hz=float(ods.frequency_hz),
        grid_width=gw,
        grid_height=gh,
        frame_width=fw,
        frame_height=fh,
        valid_sensor_ids=valid_ids,
        sensor_positions_px=pos_out,
        hull_vertices_px=hull_vertices,
        amplitude_grid=amp_grid,
        real_grid=real_grid,
        imag_grid=imag_grid,
        lono_rel_error=lono_err,
        lono_method=lono_method,
        lono_evaluated_count=lono_n,
        baseline_diff_mag_grid=diff_mag_grid,
        baseline_amp_delta_grid=amp_delta_grid,
        reasons=[],
    )
