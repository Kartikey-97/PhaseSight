"""Empirical GUM uncertainty coverage verification (E_n, PICP, OLS calibration)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CoverageReport:
    """Empirical coverage audit comparing optical estimates and U_95 against reference."""

    n_trials: int
    en_values: list[float]
    en_pass_fraction: float
    picp: float
    ols_slope: float
    ols_intercept: float
    ols_r2: float
    picp_in_range: bool
    slope_in_range: bool
    en_gate_passed: bool
    sample_size_sufficient: bool
    passed: bool
    recommended_uncertainty_state: Literal[
        "EMPIRICALLY_VALIDATED",
        "MODEL_ESTIMATED_UNVALIDATED",
        "INSUFFICIENT_EVIDENCE",
    ]
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trials": self.n_trials,
            "en_values": list(self.en_values),
            "en_pass_fraction": self.en_pass_fraction,
            "picp": self.picp,
            "ols_slope": self.ols_slope,
            "ols_intercept": self.ols_intercept,
            "ols_r2": self.ols_r2,
            "picp_in_range": self.picp_in_range,
            "slope_in_range": self.slope_in_range,
            "en_gate_passed": self.en_gate_passed,
            "sample_size_sufficient": self.sample_size_sufficient,
            "passed": self.passed,
            "recommended_uncertainty_state": self.recommended_uncertainty_state,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CoverageReport:
        return cls(
            n_trials=int(data["n_trials"]),
            en_values=[float(v) for v in data["en_values"]],
            en_pass_fraction=float(data["en_pass_fraction"]),
            picp=float(data["picp"]),
            ols_slope=float(data["ols_slope"]),
            ols_intercept=float(data["ols_intercept"]),
            ols_r2=float(data["ols_r2"]),
            picp_in_range=bool(data["picp_in_range"]),
            slope_in_range=bool(data["slope_in_range"]),
            en_gate_passed=bool(data["en_gate_passed"]),
            sample_size_sufficient=bool(data["sample_size_sufficient"]),
            passed=bool(data["passed"]),
            recommended_uncertainty_state=data["recommended_uncertainty_state"],  # type: ignore[arg-type]
            reasons=[str(r) for r in data.get("reasons", [])],
        )


def compute_coverage_report(
    y_opt: Sequence[float] | np.ndarray,
    y_ref: Sequence[float] | np.ndarray,
    u95_opt: Sequence[float] | np.ndarray,
    u95_ref: Sequence[float] | np.ndarray | None = None,
    *,
    min_trials: int = 30,
) -> CoverageReport:
    """Compute E_n, empirical 95% PICP, OLS regression, and Blueprint §8.3 pass/fail."""
    opt = np.asarray(y_opt, dtype=np.float64).reshape(-1)
    ref = np.asarray(y_ref, dtype=np.float64).reshape(-1)
    u_opt = np.asarray(u95_opt, dtype=np.float64).reshape(-1)

    n = len(opt)
    if n < 2 or len(ref) != n or len(u_opt) != n:
        raise ValueError(
            f"y_opt, y_ref, and u95_opt must have equal length >= 2 (got {len(opt)}, {len(ref)}, {len(u_opt)})"
        )
    if u95_ref is None:
        u_ref = np.zeros(n, dtype=np.float64)
    else:
        u_ref = np.asarray(u95_ref, dtype=np.float64).reshape(-1)
        if len(u_ref) != n:
            raise ValueError(f"u95_ref length {len(u_ref)} must match y_opt length {n}")

    if not (
        np.all(np.isfinite(opt))
        and np.all(np.isfinite(ref))
        and np.all(np.isfinite(u_opt))
        and np.all(np.isfinite(u_ref))
    ):
        raise ValueError("All inputs to compute_coverage_report must be finite")
    if np.any(u_opt <= 0.0) or np.any(u_ref < 0.0):
        raise ValueError("u95_opt must be > 0 and u95_ref must be >= 0")

    abs_err = np.abs(opt - ref)
    comb_u95 = np.sqrt(u_opt * u_opt + u_ref * u_ref)
    en_arr = abs_err / comb_u95

    en_pass_fraction = float(np.mean(en_arr <= 1.0))
    picp = float(np.mean(abs_err <= u_opt))

    ref_std = float(np.std(ref))
    if ref_std > 1e-12:
        slope_val, intercept_val = np.polyfit(ref, opt, 1)
        slope = float(slope_val)
        intercept = float(intercept_val)
        pred = slope * ref + intercept
        ss_res = float(np.sum((opt - pred) ** 2))
        ss_tot = float(np.sum((opt - np.mean(opt)) ** 2))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-30)) if ss_tot > 1e-30 else 1.0
    else:
        slope = 1.0 if abs(float(np.mean(opt - ref))) <= float(np.mean(u_opt)) else 0.0
        intercept = float(np.mean(opt - ref))
        r2 = 0.0

    picp_ok = 0.90 <= picp <= 0.98
    slope_ok = 0.95 <= slope <= 1.05
    en_ok = en_pass_fraction >= 0.90
    sample_ok = n >= int(min_trials)
    passed = bool(picp_ok and slope_ok and en_ok and sample_ok)

    reasons: list[str] = []
    if not sample_ok:
        reasons.append(f"Trial count {n} < required minimum {min_trials} for empirical validation.")
    if not picp_ok:
        reasons.append(f"Empirical 95% PICP={picp:.3f} outside [0.90, 0.98].")
    if not slope_ok:
        reasons.append(f"OLS calibration slope={slope:.3f} outside [0.95, 1.05].")
    if not en_ok:
        reasons.append(f"E_n <= 1.0 fraction={en_pass_fraction:.3f} below 0.90 threshold.")

    if passed:
        rec_state: Literal[
            "EMPIRICALLY_VALIDATED",
            "MODEL_ESTIMATED_UNVALIDATED",
            "INSUFFICIENT_EVIDENCE",
        ] = "EMPIRICALLY_VALIDATED"
    elif not sample_ok:
        rec_state = "INSUFFICIENT_EVIDENCE"
    else:
        rec_state = "MODEL_ESTIMATED_UNVALIDATED"

    return CoverageReport(
        n_trials=n,
        en_values=[float(v) for v in en_arr],
        en_pass_fraction=en_pass_fraction,
        picp=picp,
        ols_slope=slope,
        ols_intercept=intercept,
        ols_r2=float(np.clip(r2, 0.0, 1.0)) if math.isfinite(r2) else 0.0,
        picp_in_range=picp_ok,
        slope_in_range=slope_ok,
        en_gate_passed=en_ok,
        sample_size_sufficient=sample_ok,
        passed=passed,
        recommended_uncertainty_state=rec_state,
        reasons=reasons,
    )
