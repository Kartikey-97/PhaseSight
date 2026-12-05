"""Fixed-reference optical DIC trackers for PhaseSight V2 virtual sensors.

Every tracker correlates incoming frames exclusively against a fixed reference
template T0 extracted at initialization (never frame-to-frame chaining), ensuring
zero cumulative drift across long acquisitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import cv2
import numpy as np
from scipy import ndimage as ndi

from phasesight.tracker import (
    _KeyframeChannelState,
    _estimate_upsampled_zncc,
    _normalise_patch,
    _prepare_zncc_reference,
    to_gray_float,
)
from phasesight.virtual_sensors.selector import (
    DEFAULT_MAX_CORE_SIZE,
    UNOBSERVABLE_APERTURE,
    select_best_texture_core,
)


@dataclass(frozen=True)
class DICTrackSample:
    """Single-frame tracking result for one independent virtual sensor."""

    dx_px: float
    dy_px: float
    zncc: float
    valid: bool
    iterations: int = 0
    converged: bool = True
    scalar_disp_px: float | None = None
    unobservable_axis_reason: str | None = None
    rejection_reason: str | None = None


class VirtualSensorTracker(Protocol):
    """Protocol implemented by all per-sensor fixed-reference trackers."""

    bbox_xywh: tuple[int, int, int, int]

    def track(self, frame_gray: np.ndarray) -> DICTrackSample:
        """Estimate displacement relative to fixed T0 in frame_gray."""


def _ensure_gray_f32(frame: np.ndarray) -> np.ndarray:
    """Return a 2D contiguous float32 image without copying if already suitable."""
    if (
        isinstance(frame, np.ndarray)
        and frame.ndim == 2
        and frame.dtype == np.float32
        and frame.flags.c_contiguous
    ):
        return frame
    return to_gray_float(frame)


def _validate_bbox(
    frame_shape: tuple[int, ...], bbox_xywh: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
    x0, y0, w, h = (int(v) for v in bbox_xywh)
    if w < 5 or h < 5:
        raise ValueError(f"Subset bbox must be at least 5x5 pixels, got {w}x{h}")
    if x0 < 0 or y0 < 0 or x0 + w > w_img or y0 + h > h_img:
        raise ValueError(f"Subset bbox {(x0, y0, w, h)} lies outside frame {w_img}x{h_img}")
    return x0, y0, w, h


def _extract_sub_block(
    gray_f32: np.ndarray, x_start: int, y_start: int, width: int, height: int
) -> np.ndarray:
    """Extract a contiguous float32 sub-block with edge-replication outside frame borders."""
    h_img, w_img = gray_f32.shape[:2]
    if x_start >= 0 and y_start >= 0 and x_start + width <= w_img and y_start + height <= h_img:
        return np.ascontiguousarray(gray_f32[y_start : y_start + height, x_start : x_start + width])
    yy = np.clip(np.arange(y_start, y_start + height), 0, h_img - 1)
    xx = np.clip(np.arange(x_start, x_start + width), 0, w_img - 1)
    return np.ascontiguousarray(gray_f32[np.ix_(yy, xx)])


def _bspline3_weights(t: float) -> tuple[float, float, float, float]:
    """Return separable cubic B-spline weights for fractional offset t in [0, 1)."""
    omt = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    return (
        (omt * omt * omt) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )


def _zncc_from_flat(patch_flat: np.ndarray, ref_flat: np.ndarray) -> tuple[np.ndarray, float]:
    """Zero-mean unit-variance normalize patch_flat and compute ZNCC vs ref_flat."""
    mean_w = float(np.mean(patch_flat))
    centered = patch_flat - mean_w
    var_w = float(np.mean(centered * centered))
    if var_w <= 1e-12:
        return centered, 0.0
    norm_w = centered / math.sqrt(var_w)
    rho = float(np.mean(norm_w * ref_flat))
    return norm_w, float(max(-1.0, min(1.0, rho)))


def _failed_sample(
    rho: float,
    *,
    iterations: int,
    converged: bool,
    reason: str,
    unobservable_axis_reason: str | None = None,
) -> DICTrackSample:
    return DICTrackSample(
        dx_px=float("nan"),
        dy_px=float("nan"),
        zncc=float(max(-1.0, min(1.0, rho))) if math.isfinite(rho) else 0.0,
        valid=False,
        iterations=iterations,
        converged=converged,
        scalar_disp_px=float("nan") if unobservable_axis_reason else None,
        unobservable_axis_reason=unobservable_axis_reason,
        rejection_reason=reason,
    )


class _BSplineSubsetEvaluator:
    """Fast separable cubic B-spline evaluator without 5-bit fixed-point LUT quantization."""

    def __init__(
        self,
        gray_f32: np.ndarray,
        bbox_xywh: tuple[int, int, int, int],
        *,
        pad: int = 8,
    ) -> None:
        self.bbox_xywh = bbox_xywh
        self.frame_shape = (int(gray_f32.shape[0]), int(gray_f32.shape[1]))
        self.pad = max(6, int(pad))
        self.margin_guard = float(self.pad - 2)

        x0, y0, w, h = bbox_xywh
        t0 = np.ascontiguousarray(gray_f32[y0 : y0 + h, x0 : x0 + w])
        t_centered = t0 - float(np.mean(t0))
        t_std = float(np.sqrt(np.mean(t_centered * t_centered)))
        if t_std <= 1e-6:
            raise ValueError(f"Reference template at {bbox_xywh} has near-zero variance")

        self.t0 = t0
        self.t_std = t_std
        self.t_flat = np.ascontiguousarray((t_centered / t_std).reshape(-1), dtype=np.float32)

        # Analytical cubic B-spline derivatives on T0 at grid nodes (exact: 0.5*(c[+1]-c[-1]))
        sub0 = _extract_sub_block(
            gray_f32, x0 - self.pad, y0 - self.pad, w + 2 * self.pad, h + 2 * self.pad
        )
        c0 = ndi.spline_filter(sub0, order=3, mode="nearest", output=np.float32)
        p = self.pad
        self.tx = np.ascontiguousarray(
            0.5 * (c0[p : p + h, p + 1 : p + w + 1] - c0[p : p + h, p - 1 : p + w - 1])
        )
        self.ty = np.ascontiguousarray(
            0.5 * (c0[p + 1 : p + h + 1, p : p + w] - c0[p - 1 : p + h - 1, p : p + w])
        )

        self._buf = np.empty((h, w), dtype=np.float32)
        self._coeffs: np.ndarray | None = None
        self._center_dx = 0
        self._center_dy = 0

    def prepare_frame(self, gray_f32: np.ndarray, center_dx: int = 0, center_dy: int = 0) -> None:
        """Compute cubic B-spline coefficients once around (center_dx, center_dy) for a frame."""
        x0, y0, w, h = self.bbox_xywh
        p = self.pad
        sub = _extract_sub_block(
            gray_f32,
            x0 + center_dx - p,
            y0 + center_dy - p,
            w + 2 * p,
            h + 2 * p,
        )
        self._coeffs = ndi.spline_filter(sub, order=3, mode="nearest", output=np.float32)
        self._center_dx = int(center_dx)
        self._center_dy = int(center_dy)

    def sample_prepared(self, gray_f32: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, float]:
        """Evaluate normalized warped patch and ZNCC at (dx, dy) via separable B-spline."""
        rel_x = dx - self._center_dx
        rel_y = dy - self._center_dy
        if (
            self._coeffs is None
            or abs(rel_x) > self.margin_guard
            or abs(rel_y) > self.margin_guard
        ):
            self.prepare_frame(gray_f32, int(round(dx)), int(round(dy)))
            rel_x = dx - self._center_dx
            rel_y = dy - self._center_dy

        assert self._coeffs is not None
        _, _, w, h = self.bbox_xywh
        ix = math.floor(rel_x)
        iy = math.floor(rel_y)
        fx = rel_x - ix
        fy = rel_y - iy

        wy0, wy1, wy2, wy3 = _bspline3_weights(fy)
        wx0, wx1, wx2, wx3 = _bspline3_weights(fx)

        ys = self.pad + iy - 1
        xs = self.pad + ix - 1
        c = self._coeffs
        rb = (
            wy0 * c[ys : ys + h, xs : xs + w + 3]
            + wy1 * c[ys + 1 : ys + 1 + h, xs : xs + w + 3]
            + wy2 * c[ys + 2 : ys + 2 + h, xs : xs + w + 3]
            + wy3 * c[ys + 3 : ys + 3 + h, xs : xs + w + 3]
        )
        np.copyto(
            self._buf,
            wx0 * rb[:, 0:w]
            + wx1 * rb[:, 1 : w + 1]
            + wx2 * rb[:, 2 : w + 2]
            + wx3 * rb[:, 3 : w + 3],
        )
        return _zncc_from_flat(self._buf.reshape(-1), self.t_flat)

    def sample_once(self, gray_f32: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, float]:
        """Single-evaluation ZNCC helper for non-iterative trackers."""
        self.prepare_frame(gray_f32, int(round(dx)), int(round(dy)))
        return self.sample_prepared(gray_f32, dx, dy)


class ICGNDICTracker:
    """Fixed-reference Inverse-Compositional Gauss-Newton (IC-GN) 2D translation DIC tracker."""

    def __init__(
        self,
        first_frame_gray: np.ndarray,
        bbox_xywh: tuple[int, int, int, int],
        *,
        min_zncc: float = 0.75,
        max_iters: int = 25,
        convergence_tol_px: float = 1e-4,
        coarse_search_radius_px: int = 16,
        coarse_trigger_zncc: float = 0.80,
        max_core_size: int | None = DEFAULT_MAX_CORE_SIZE,
    ) -> None:
        gray = _ensure_gray_f32(first_frame_gray)
        bbox = _validate_bbox(gray.shape, bbox_xywh)
        if max_core_size is not None:
            bbox = select_best_texture_core(gray, bbox, max_core_size=int(max_core_size))
        _, _, w, h = bbox
        self.bbox_xywh = bbox
        self.frame_shape = (int(gray.shape[0]), int(gray.shape[1]))
        self.min_zncc = float(min_zncc)
        self.max_iters = max(1, int(max_iters))
        self.convergence_tol_px = float(convergence_tol_px)
        self.coarse_search_radius_px = max(0, int(coarse_search_radius_px))
        self.coarse_trigger_zncc = float(coarse_trigger_zncc)

        self._eval = _BSplineSubsetEvaluator(gray, bbox, pad=8)
        self._gx = np.ascontiguousarray((self._eval.tx / self._eval.t_std).reshape(-1), dtype=np.float32)
        self._gy = np.ascontiguousarray((self._eval.ty / self._eval.t_std).reshape(-1), dtype=np.float32)

        h_xx = float(np.dot(self._gx, self._gx))
        h_xy = float(np.dot(self._gx, self._gy))
        h_yy = float(np.dot(self._gy, self._gy))
        hessian = np.array([[h_xx, h_xy], [h_xy, h_yy]], dtype=np.float64)
        det = float(np.linalg.det(hessian))
        if abs(det) <= 1e-9:
            raise ValueError(f"Singular 2x2 Gauss-Newton Hessian at {self.bbox_xywh}")
        self._h_inv = np.linalg.inv(hessian)
        self._max_disp = float(max(self.coarse_search_radius_px + 4, max(w, h) // 2))

    def _coarse_init(self, gray: np.ndarray) -> tuple[float, float, float]:
        x0, y0, w, h = self.bbox_xywh
        cur0 = gray[y0 : y0 + h, x0 : x0 + w].reshape(-1)
        _, rho0 = _zncc_from_flat(cur0, self._eval.t_flat)
        if rho0 >= self.coarse_trigger_zncc or self.coarse_search_radius_px <= 0:
            return 0.0, 0.0, rho0

        h_img, w_img = gray.shape[:2]
        r = self.coarse_search_radius_px
        sx0, sy0 = max(0, x0 - r), max(0, y0 - r)
        sx1, sy1 = min(w_img, x0 + w + r), min(h_img, y0 + h + r)
        search_patch = gray[sy0:sy1, sx0:sx1]
        if search_patch.shape[0] < h or search_patch.shape[1] < w:
            return 0.0, 0.0, rho0

        corr_map = cv2.matchTemplate(search_patch, self._eval.t0, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(corr_map)
        return float(sx0 + max_loc[0] - x0), float(sy0 + max_loc[1] - y0), float(max_val)

    def track(self, frame_gray: np.ndarray) -> DICTrackSample:
        """Correlate frame_gray against fixed T0 via IC-GN translation updates."""
        gray = _ensure_gray_f32(frame_gray)
        if gray.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {gray.shape[:2]} does not match initialized {self.frame_shape}")

        px, py, coarse_rho = self._coarse_init(gray)
        if coarse_rho < 0.35 and self.coarse_search_radius_px > 0:
            return _failed_sample(
                coarse_rho,
                iterations=0,
                converged=False,
                reason=f"coarse_zncc_below_floor ({coarse_rho:.3f} < 0.350)",
            )

        self._eval.prepare_frame(gray, int(round(px)), int(round(py)))
        tol_sq = self.convergence_tol_px * self.convergence_tol_px
        converged = False
        iters = 0
        rho = coarse_rho

        for it in range(1, self.max_iters + 1):
            iters = it
            w_norm, rho = self._eval.sample_prepared(gray, px, py)
            if rho <= 0.0 and it == 1:
                break
            diff = w_norm - self._eval.t_flat
            g0 = float(np.dot(self._gx, diff))
            g1 = float(np.dot(self._gy, diff))
            dp0 = float(self._h_inv[0, 0] * g0 + self._h_inv[0, 1] * g1)
            dp1 = float(self._h_inv[1, 0] * g0 + self._h_inv[1, 1] * g1)
            px -= dp0
            py -= dp1

            if not (math.isfinite(px) and math.isfinite(py)):
                return _failed_sample(
                    0.0, iterations=iters, converged=False, reason="non_finite_icgn_update"
                )
            if abs(px) > self._max_disp or abs(py) > self._max_disp:
                return _failed_sample(
                    rho, iterations=iters, converged=False, reason="icgn_displacement_diverged"
                )
            if dp0 * dp0 + dp1 * dp1 < tol_sq:
                converged = True
                break

        if not converged:
            _, rho = self._eval.sample_prepared(gray, px, py)
            return _failed_sample(
                rho,
                iterations=iters,
                converged=False,
                reason=f"icgn_non_convergent (iters={iters}, zncc={rho:.3f})",
            )

        if rho < self.min_zncc:
            return _failed_sample(
                rho,
                iterations=iters,
                converged=True,
                reason=f"low_zncc ({rho:.3f} < {self.min_zncc:.3f})",
            )

        return DICTrackSample(
            dx_px=float(px),
            dy_px=float(py),
            zncc=float(rho),
            valid=True,
            iterations=iters,
            converged=True,
        )


class Directional1DDICTracker:
    """Fixed-reference Directional 1D DIC tracker constrained to unit axis e1."""

    def __init__(
        self,
        first_frame_gray: np.ndarray,
        bbox_xywh: tuple[int, int, int, int],
        axis_unit: tuple[float, float],
        *,
        min_zncc: float = 0.75,
        max_iters: int = 25,
        convergence_tol_px: float = 1e-4,
        coarse_search_radius_px: int = 16,
        coarse_trigger_zncc: float = 0.80,
        max_core_size: int | None = DEFAULT_MAX_CORE_SIZE,
    ) -> None:
        gray = _ensure_gray_f32(first_frame_gray)
        bbox = _validate_bbox(gray.shape, bbox_xywh)
        if max_core_size is not None:
            bbox = select_best_texture_core(gray, bbox, max_core_size=int(max_core_size))
        _, _, w, h = bbox
        ax, ay = float(axis_unit[0]), float(axis_unit[1])
        norm = math.hypot(ax, ay)
        if norm <= 1e-9 or not (math.isfinite(ax) and math.isfinite(ay)):
            raise ValueError(f"axis_unit must be a finite non-zero 2D vector, got {axis_unit!r}")

        self.axis_unit = (ax / norm, ay / norm)
        self.bbox_xywh = bbox
        self.frame_shape = (int(gray.shape[0]), int(gray.shape[1]))
        self.min_zncc = float(min_zncc)
        self.max_iters = max(1, int(max_iters))
        self.convergence_tol_px = float(convergence_tol_px)
        self.coarse_search_radius_px = max(0, int(coarse_search_radius_px))
        self.coarse_trigger_zncc = float(coarse_trigger_zncc)

        self._eval = _BSplineSubsetEvaluator(gray, bbox, pad=8)
        g1 = (self._eval.tx * self.axis_unit[0] + self._eval.ty * self.axis_unit[1]) / self._eval.t_std
        self._g1 = np.ascontiguousarray(g1.reshape(-1), dtype=np.float32)
        h_1d = float(np.dot(self._g1, self._g1))
        if h_1d <= 1e-9:
            raise ValueError(f"Zero directional gradient energy along {self.axis_unit} at {bbox}")
        self._h1_inv = 1.0 / h_1d
        self._max_disp = float(max(self.coarse_search_radius_px + 4, max(w, h) // 2))

    def _coarse_init_1d(self, gray: np.ndarray) -> tuple[float, float]:
        self._eval.prepare_frame(gray, 0, 0)
        _, rho0 = self._eval.sample_prepared(gray, 0.0, 0.0)
        if rho0 >= self.coarse_trigger_zncc or self.coarse_search_radius_px <= 0:
            return 0.0, rho0

        best_s = 0.0
        best_rho = rho0
        ux, uy = self.axis_unit
        for step in range(-self.coarse_search_radius_px, self.coarse_search_radius_px + 1):
            if step == 0:
                continue
            _, rho_cand = self._eval.sample_once(gray, float(step) * ux, float(step) * uy)
            if rho_cand > best_rho:
                best_rho = rho_cand
                best_s = float(step)
        return best_s, best_rho

    def track(self, frame_gray: np.ndarray) -> DICTrackSample:
        """Estimate displacement strictly along unit gradient eigenvector e1."""
        gray = _ensure_gray_f32(frame_gray)
        if gray.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {gray.shape[:2]} does not match initialized {self.frame_shape}")

        s, coarse_rho = self._coarse_init_1d(gray)
        if coarse_rho < 0.35 and self.coarse_search_radius_px > 0:
            return _failed_sample(
                coarse_rho,
                iterations=0,
                converged=False,
                reason=f"coarse_zncc_below_floor ({coarse_rho:.3f} < 0.350)",
                unobservable_axis_reason=UNOBSERVABLE_APERTURE,
            )

        ux, uy = self.axis_unit
        self._eval.prepare_frame(gray, int(round(s * ux)), int(round(s * uy)))
        converged = False
        iters = 0
        rho = coarse_rho
        for it in range(1, self.max_iters + 1):
            iters = it
            w_norm, rho = self._eval.sample_prepared(gray, s * ux, s * uy)
            ds = float(self._h1_inv * float(np.dot(self._g1, w_norm - self._eval.t_flat)))
            s -= ds
            if not math.isfinite(s) or abs(s) > self._max_disp:
                return _failed_sample(
                    rho,
                    iterations=iters,
                    converged=False,
                    reason="directional_1d_diverged",
                    unobservable_axis_reason=UNOBSERVABLE_APERTURE,
                )
            if abs(ds) < self.convergence_tol_px:
                converged = True
                break

        if not converged:
            _, rho = self._eval.sample_prepared(gray, s * ux, s * uy)
            return _failed_sample(
                rho,
                iterations=iters,
                converged=False,
                reason=f"directional_1d_non_convergent (iters={iters}, zncc={rho:.3f})",
                unobservable_axis_reason=UNOBSERVABLE_APERTURE,
            )

        if rho < self.min_zncc:
            return _failed_sample(
                rho,
                iterations=iters,
                converged=True,
                reason=f"low_zncc ({rho:.3f} < {self.min_zncc:.3f})",
                unobservable_axis_reason=UNOBSERVABLE_APERTURE,
            )

        return DICTrackSample(
            dx_px=float(s * ux),
            dy_px=float(s * uy),
            zncc=float(rho),
            valid=True,
            iterations=iters,
            converged=True,
            scalar_disp_px=float(s),
            unobservable_axis_reason=UNOBSERVABLE_APERTURE,
        )


class UpsampledZNCCTemplateTracker:
    """Fixed-reference Guizar-Sicairos DFT upsampled ZNCC delegating to phasesight/tracker.py."""

    def __init__(
        self,
        first_frame_gray: np.ndarray,
        bbox_xywh: tuple[int, int, int, int],
        *,
        upsample_factor: int = 100,
        min_zncc: float = 0.75,
    ) -> None:
        gray = _ensure_gray_f32(first_frame_gray)
        bbox = _validate_bbox(gray.shape, bbox_xywh)
        x0, y0, w, h = bbox
        self.bbox_xywh = bbox
        self.frame_shape = (int(gray.shape[0]), int(gray.shape[1]))
        self.upsample_factor = max(10, int(upsample_factor))
        self.min_zncc = float(min_zncc)

        self._eval = _BSplineSubsetEvaluator(gray, bbox, pad=8)
        ref_crop = np.ascontiguousarray(gray[y0 : y0 + h, x0 : x0 + w])
        ref_norm = _normalise_patch(ref_crop)
        self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        self._channel = _KeyframeChannelState(ref=ref_crop, ref_norm=ref_norm)
        _prepare_zncc_reference(self._channel, self._window)

    def track(self, frame_gray: np.ndarray) -> DICTrackSample:
        """Estimate shift via tracker.py Guizar-Sicairos ZNCC and verify warped ZNCC."""
        gray = _ensure_gray_f32(frame_gray)
        if gray.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {gray.shape[:2]} does not match initialized {self.frame_shape}")

        x0, y0, w, h = self.bbox_xywh
        cur_crop = np.ascontiguousarray(gray[y0 : y0 + h, x0 : x0 + w])
        cur_norm = _normalise_patch(cur_crop)
        dx, dy, _ = _estimate_upsampled_zncc(
            self._channel, cur_norm, self._window, self.upsample_factor
        )
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return _failed_sample(0.0, iterations=1, converged=False, reason="upsampled_zncc_non_finite")

        _, rho = self._eval.sample_once(gray, dx, dy)
        if rho < self.min_zncc:
            return _failed_sample(
                rho,
                iterations=1,
                converged=True,
                reason=f"low_zncc ({rho:.3f} < {self.min_zncc:.3f})",
            )

        return DICTrackSample(
            dx_px=float(dx),
            dy_px=float(dy),
            zncc=float(rho),
            valid=True,
            iterations=1,
            converged=True,
        )


class PyrLKTemplateTracker:
    """Fixed-reference pyramidal Lucas-Kanade tracker using local padded reference crops."""

    def __init__(
        self,
        first_frame_gray: np.ndarray,
        bbox_xywh: tuple[int, int, int, int],
        *,
        pad_px: int = 24,
        min_zncc: float = 0.75,
    ) -> None:
        gray = _ensure_gray_f32(first_frame_gray)
        bbox = _validate_bbox(gray.shape, bbox_xywh)
        x0, y0, w, h = bbox
        self.bbox_xywh = bbox
        self.frame_shape = (int(gray.shape[0]), int(gray.shape[1]))
        self.min_zncc = float(min_zncc)
        self._eval = _BSplineSubsetEvaluator(gray, bbox, pad=8)

        h_img, w_img = self.frame_shape
        self._sx0 = max(0, x0 - int(pad_px))
        self._sy0 = max(0, y0 - int(pad_px))
        self._sx1 = min(w_img, x0 + w + int(pad_px))
        self._sy1 = min(h_img, y0 + h + int(pad_px))

        ref_sub_f32 = gray[self._sy0 : self._sy1, self._sx0 : self._sx1]
        self._ref_sub_u8 = np.ascontiguousarray(np.clip(ref_sub_f32, 0.0, 255.0).astype(np.uint8))

        ox = float(x0 - self._sx0)
        oy = float(y0 - self._sy0)
        xs = np.linspace(ox + w * 0.25, ox + w * 0.75, 3, dtype=np.float32)
        ys = np.linspace(oy + h * 0.25, oy + h * 0.75, 3, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        self._pts0 = np.ascontiguousarray(
            np.stack([gx.ravel(), gy.ravel()], axis=-1).reshape(-1, 1, 2), dtype=np.float32
        )
        self._win_size = (max(11, min(w, 31) | 1), max(11, min(h, 31) | 1))
        self._lk_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            1e-4,
        )

    def track(self, frame_gray: np.ndarray) -> DICTrackSample:
        """Track reference grid points against fixed reference crop via PyrLK."""
        gray = _ensure_gray_f32(frame_gray)
        if gray.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {gray.shape[:2]} does not match initialized {self.frame_shape}")

        cur_sub_f32 = gray[self._sy0 : self._sy1, self._sx0 : self._sx1]
        cur_sub_u8 = np.ascontiguousarray(np.clip(cur_sub_f32, 0.0, 255.0).astype(np.uint8))

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            self._ref_sub_u8,
            cur_sub_u8,
            self._pts0,
            None,
            winSize=self._win_size,
            maxLevel=2,
            criteria=self._lk_criteria,
        )
        if pts1 is None or status is None:
            return _failed_sample(0.0, iterations=0, converged=False, reason="pyrlk_failed")

        ok_mask = status.reshape(-1) == 1
        if not np.any(ok_mask):
            return _failed_sample(0.0, iterations=0, converged=False, reason="pyrlk_no_valid_points")

        disp = pts1.reshape(-1, 2)[ok_mask] - self._pts0.reshape(-1, 2)[ok_mask]
        dx = float(np.median(disp[:, 0]))
        dy = float(np.median(disp[:, 1]))
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return _failed_sample(0.0, iterations=0, converged=False, reason="pyrlk_non_finite")

        _, rho = self._eval.sample_once(gray, dx, dy)
        if rho < self.min_zncc:
            return _failed_sample(
                rho,
                iterations=1,
                converged=True,
                reason=f"low_zncc ({rho:.3f} < {self.min_zncc:.3f})",
            )

        return DICTrackSample(
            dx_px=dx,
            dy_px=dy,
            zncc=float(rho),
            valid=True,
            iterations=1,
            converged=True,
        )
