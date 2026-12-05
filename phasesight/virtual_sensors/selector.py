"""Structure-tensor pre-placement texture gate for PhaseSight V2 virtual sensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from phasesight.tracker import to_gray_float
from phasesight.virtual_sensors.models import VirtualSensorSpec


TEXTURE_ICGN_2D = "ICGN_2D"
TEXTURE_DIRECTIONAL_1D = "DIRECTIONAL_1D"
TEXTURE_REJECTED_LOW_TEXTURE = "REJECTED_LOW_TEXTURE"
TEXTURE_REJECTED_SATURATED = "REJECTED_SATURATED"
UNOBSERVABLE_APERTURE = "UNOBSERVABLE_APERTURE"

TextureClassification = Literal[
    "ICGN_2D",
    "DIRECTIONAL_1D",
    "REJECTED_LOW_TEXTURE",
    "REJECTED_SATURATED",
]

# Default per-interior-pixel gradient energy floor (~RMS gradient >= 1.58 px^-1 in 0..255 scale),
# rejecting flat patches and pure Gaussian sensor noise (sigma_I <= 2.5) across subset sizes.
_DEFAULT_MIN_MEAN_GRADIENT_ENERGY = 2.5
_DEFAULT_MIN_TOTAL_TAU = 2000.0
DEFAULT_MAX_CORE_SIZE = 49
DEFAULT_OVERSIZED_DIM_THRESH = 64
_CORE_CAP_ALGOS = frozenset({"AUTO", "ICGN_2D", "DIRECTIONAL_1D"})


@dataclass(frozen=True)
class TextureScore:
    """Structure-tensor eigenvalues, anisotropy, and tracking regime classification."""

    classification: TextureClassification
    dof_mode: Literal["2D_FULL", "1D_DIRECTIONAL", "REJECTED"]
    lambda_1: float
    lambda_2: float
    kappa: float
    sssig: float
    saturation_fraction: float
    e1: tuple[float, float] | None
    e2: tuple[float, float] | None
    unobservable_axis_reason: str | None
    tau_1d: float
    tau_2d: float

    def to_dict(self) -> dict[str, Any]:
        """Convert texture score to a JSON-safe dictionary."""
        return {
            "classification": self.classification,
            "dof_mode": self.dof_mode,
            "lambda_1": self.lambda_1,
            "lambda_2": self.lambda_2,
            "kappa": self.kappa,
            "sssig": self.sssig,
            "saturation_fraction": self.saturation_fraction,
            "e1": list(self.e1) if self.e1 is not None else None,
            "e2": list(self.e2) if self.e2 is not None else None,
            "unobservable_axis_reason": self.unobservable_axis_reason,
            "tau_1d": self.tau_1d,
            "tau_2d": self.tau_2d,
        }


def _orient_unit_vector(vx: float, vy: float) -> tuple[float, float]:
    """Normalize (vx, vy) deterministically into the positive-x half-plane."""
    norm = math.hypot(vx, vy)
    if norm <= 1e-12:
        return (1.0, 0.0)
    ux = vx / norm
    uy = vy / norm
    if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0.0):
        ux = -ux
        uy = -uy
    return (float(ux), float(uy))


def score_patch_texture(
    patch_gray: np.ndarray,
    *,
    tau_2d: float | None = None,
    tau_1d: float | None = None,
    max_kappa: float = 10.0,
    max_saturated_fraction: float = 0.10,
) -> TextureScore:
    """Evaluate 2x2 structure tensor eigenvalues and classify patch trackability.

    Parameters
    ----------
    patch_gray : np.ndarray
        2D grayscale (or 3D BGR/BGRA) patch on the standard [0, 255] intensity scale.
    tau_2d : float | None
        Minimum minor eigenvalue lambda_2 for full 2D DIC. Defaults to an area-aware floor
        rejecting pure sigma_I <= 2.5 sensor noise across subset sizes.
    tau_1d : float | None
        Minimum major eigenvalue lambda_1 for directional 1D DIC.
    max_kappa : float
        Maximum allowed structure-tensor condition number lambda_1 / (lambda_2 + 1e-9)
        for isotropic 2D tracking (default 10.0).
    max_saturated_fraction : float
        Maximum allowed fraction of pixels <= 2 or >= 253 (default 0.10).
    """
    gray = to_gray_float(patch_gray)
    h, w = gray.shape[:2]
    if h < 5 or w < 5:
        raise ValueError(f"Patch must be at least 5x5 pixels for gradient scoring, got {w}x{h}")

    sat_fraction = float(np.mean((gray <= 2.0) | (gray >= 253.0)))

    # Normalized Scharr derivatives (unit intensity-per-pixel scale) over interior pixels
    ix_full = cv2.Scharr(gray, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    iy_full = cv2.Scharr(gray, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    ix = ix_full[1:-1, 1:-1]
    iy = iy_full[1:-1, 1:-1]

    n_interior = int(ix.size)
    default_tau = max(_DEFAULT_MIN_TOTAL_TAU, _DEFAULT_MIN_MEAN_GRADIENT_ENERGY * float(n_interior))
    eff_tau_2d = float(tau_2d) if tau_2d is not None else default_tau
    eff_tau_1d = float(tau_1d) if tau_1d is not None else default_tau

    m_xx = float(np.sum(ix * ix, dtype=np.float64))
    m_xy = float(np.sum(ix * iy, dtype=np.float64))
    m_yy = float(np.sum(iy * iy, dtype=np.float64))
    tensor = np.array([[m_xx, m_xy], [m_xy, m_yy]], dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(tensor)
    lambda_2 = max(0.0, float(eigvals[0]))
    lambda_1 = max(0.0, float(eigvals[1]))
    sssig = lambda_1 + lambda_2
    kappa = lambda_1 / (lambda_2 + 1e-9)

    e1 = _orient_unit_vector(float(eigvecs[0, 1]), float(eigvecs[1, 1]))
    e2 = (-e1[1], e1[0])

    if sat_fraction > max_saturated_fraction:
        return TextureScore(
            classification=TEXTURE_REJECTED_SATURATED,
            dof_mode="REJECTED",
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            kappa=kappa,
            sssig=sssig,
            saturation_fraction=sat_fraction,
            e1=None,
            e2=None,
            unobservable_axis_reason=None,
            tau_1d=eff_tau_1d,
            tau_2d=eff_tau_2d,
        )

    if lambda_2 >= eff_tau_2d and kappa <= max_kappa:
        return TextureScore(
            classification=TEXTURE_ICGN_2D,
            dof_mode="2D_FULL",
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            kappa=kappa,
            sssig=sssig,
            saturation_fraction=sat_fraction,
            e1=e1,
            e2=e2,
            unobservable_axis_reason=None,
            tau_1d=eff_tau_1d,
            tau_2d=eff_tau_2d,
        )

    if lambda_1 >= eff_tau_1d and (lambda_2 < eff_tau_2d or kappa > max_kappa):
        return TextureScore(
            classification=TEXTURE_DIRECTIONAL_1D,
            dof_mode="1D_DIRECTIONAL",
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            kappa=kappa,
            sssig=sssig,
            saturation_fraction=sat_fraction,
            e1=e1,
            e2=e2,
            unobservable_axis_reason=UNOBSERVABLE_APERTURE,
            tau_1d=eff_tau_1d,
            tau_2d=eff_tau_2d,
        )

    return TextureScore(
        classification=TEXTURE_REJECTED_LOW_TEXTURE,
        dof_mode="REJECTED",
        lambda_1=lambda_1,
        lambda_2=lambda_2,
        kappa=kappa,
        sssig=sssig,
        saturation_fraction=sat_fraction,
        e1=None,
        e2=None,
        unobservable_axis_reason=None,
        tau_1d=eff_tau_1d,
        tau_2d=eff_tau_2d,
    )


def _centered_bbox(
    center_xy: tuple[float, float],
    size: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """Create an in-bounds square bbox centered near center_xy, or None if impossible."""
    if size > frame_w or size > frame_h or size < 5:
        return None
    cx, cy = center_xy
    x0 = int(round(cx - size / 2.0))
    y0 = int(round(cy - size / 2.0))
    x0 = max(0, min(frame_w - size, x0))
    y0 = max(0, min(frame_h - size, y0))
    return (x0, y0, size, size)


def select_best_texture_core(
    frame_gray: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    *,
    max_core_size: int = DEFAULT_MAX_CORE_SIZE,
    oversized_dim_thresh: int = DEFAULT_OVERSIZED_DIM_THRESH,
    max_saturated_fraction: float = 0.10,
) -> tuple[int, int, int, int]:
    """Select the highest-SSSIG interior core inside an oversized ROI (w or h > thresh)."""
    x, y, bw, bh = (int(v) for v in bbox_xywh)
    if bw <= int(oversized_dim_thresh) and bh <= int(oversized_dim_thresh):
        return (x, y, bw, bh)

    gray = to_gray_float(frame_gray)
    h_img, w_img = gray.shape[:2]
    if x < 0 or y < 0 or x + bw > w_img or y + bh > h_img:
        raise ValueError(f"bbox {(x, y, bw, bh)} lies outside frame dimensions {w_img}x{h_img}")

    core_limit = max(15, int(max_core_size))
    core_w = min(bw, core_limit)
    core_h = min(bh, core_limit)
    if core_w == bw and core_h == bh:
        return (x, y, bw, bh)

    patch = np.ascontiguousarray(gray[y : y + bh, x : x + bw], dtype=np.float32)
    ix = cv2.Scharr(patch, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    iy = cv2.Scharr(patch, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    g2 = ix * ix + iy * iy
    sat = ((patch <= 2.0) | (patch >= 253.0)).astype(np.float32)

    int_g2 = cv2.integral(g2)
    win_sssig = (
        int_g2[core_h:, core_w:]
        - int_g2[:-core_h, core_w:]
        - int_g2[core_h:, :-core_w]
        + int_g2[:-core_h, :-core_w]
    )
    int_sat = cv2.integral(sat)
    win_sat = (
        int_sat[core_h:, core_w:]
        - int_sat[:-core_h, core_w:]
        - int_sat[core_h:, :-core_w]
        + int_sat[:-core_h, :-core_w]
    )
    valid_sat = win_sat <= (float(max_saturated_fraction) * float(core_w * core_h))
    scored = np.where(valid_sat, win_sssig, -np.inf) if np.any(valid_sat) else win_sssig
    best_ly, best_lx = np.unravel_index(int(np.argmax(scored)), scored.shape)
    return (x + int(best_lx), y + int(best_ly), int(core_w), int(core_h))


def resolve_sensor_subset(
    frame_gray: np.ndarray,
    spec: VirtualSensorSpec,
    *,
    other_centers: Sequence[tuple[float, float]] = (),
    auto_expand_subset: bool = True,
    candidate_sizes: Sequence[int] = (41, 61),
    max_core_size: int | None = DEFAULT_MAX_CORE_SIZE,
    oversized_dim_thresh: int = DEFAULT_OVERSIZED_DIM_THRESH,
    tau_2d: float | None = None,
    tau_1d: float | None = None,
) -> tuple[tuple[int, int, int, int], TextureScore]:
    """Evaluate a sensor ROI, cap oversized DIC cores, and auto-expand low-texture subsets."""
    h_img, w_img = frame_gray.shape[:2]
    x, y, bw, bh = spec.bbox_xywh
    if x < 0 or y < 0 or x + bw > w_img or y + bh > h_img:
        raise ValueError(
            f"Sensor '{spec.sensor_id}' bbox {spec.bbox_xywh} lies outside frame dimensions {w_img}x{h_img}"
        )

    eff_bbox = spec.bbox_xywh
    if max_core_size is not None and spec.tracker_algo in _CORE_CAP_ALGOS:
        eff_bbox = select_best_texture_core(
            frame_gray,
            spec.bbox_xywh,
            max_core_size=int(max_core_size),
            oversized_dim_thresh=int(oversized_dim_thresh),
        )

    ex, ey, ebw, ebh = eff_bbox
    base_patch = frame_gray[ey : ey + ebh, ex : ex + ebw]
    base_score = score_patch_texture(base_patch, tau_2d=tau_2d, tau_1d=tau_1d)
    if not auto_expand_subset or base_score.classification != TEXTURE_REJECTED_LOW_TEXTURE:
        return eff_bbox, base_score

    # Cap expanded subset size at < 0.25 * nearest inter-sensor distance when multiple sensors exist
    max_allowed = min(w_img, h_img)
    if other_centers:
        cx, cy = spec.ref_center_px
        min_spacing = min(math.hypot(cx - ox, cy - oy) for ox, oy in other_centers)
        max_allowed = min(max_allowed, int(math.floor(0.25 * min_spacing)))

    current_max_dim = max(ebw, ebh)
    for cand_size in candidate_sizes:
        if cand_size <= current_max_dim or cand_size > max_allowed:
            continue
        cand_box = _centered_bbox(spec.ref_center_px, int(cand_size), w_img, h_img)
        if cand_box is None:
            continue
        cx0, cy0, cw, ch = cand_box
        cand_score = score_patch_texture(
            frame_gray[cy0 : cy0 + ch, cx0 : cx0 + cw],
            tau_2d=tau_2d,
            tau_1d=tau_1d,
        )
        if cand_score.classification in (TEXTURE_ICGN_2D, TEXTURE_DIRECTIONAL_1D):
            return cand_box, cand_score

    return eff_bbox, base_score
