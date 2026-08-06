"""Temporal exclusion mask for stuck / hot / low-variance pixels."""

from __future__ import annotations

from typing import Any

import numpy as np


def temporal_stats(calibration_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel mean and std over calibration stack (N, H, W)."""
    frames = calibration_frames.astype(np.float64)
    mu = frames.mean(axis=0)
    sigma = frames.std(axis=0, ddof=1) if frames.shape[0] > 1 else np.zeros_like(mu)
    return mu, sigma


def mad(values: np.ndarray) -> float:
    """Median absolute deviation (scaled consistency with median)."""
    med = np.median(values)
    return float(np.median(np.abs(values - med)))


def build_exclusion_mask(
    calibration_frames: np.ndarray,
    *,
    max_adu: int | float,
    stuck_tolerance: float = 0.5,
    hot_k: float = 5.0,
    sigma_min: float = 0.5,
    min_adu: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build boolean mask True = valid (keep), False = exclude.

    A pixel is excluded if any of:
      - stuck low:  mu <= min_adu + stuck_tolerance
      - stuck high: mu >= max_adu - stuck_tolerance
      - hot:        mu > median(mu) + hot_k * MAD(mu)
      - low sigma:  sigma < sigma_min
    """
    if calibration_frames.ndim != 3:
        raise ValueError("calibration_frames must be (N, H, W)")
    if calibration_frames.shape[0] < 2:
        raise ValueError("Need at least 2 calibration frames for temporal mask")

    mu, sigma = temporal_stats(calibration_frames)
    flat_mu = mu.ravel()
    mu_med = float(np.median(flat_mu))
    mu_mad = mad(flat_mu)
    # Avoid zero MAD (all equal) — fall back to a tiny epsilon
    scale = mu_mad if mu_mad > 0 else 1e-9

    stuck_low = mu <= (min_adu + stuck_tolerance)
    stuck_high = mu >= (float(max_adu) - stuck_tolerance)
    hot = mu > (mu_med + hot_k * scale)
    low_var = sigma < sigma_min

    invalid = stuck_low | stuck_high | hot | low_var
    valid = ~invalid

    n_total = valid.size
    n_invalid = int(invalid.sum())
    info: dict[str, Any] = {
        "mu": mu,
        "sigma": sigma,
        "valid_mask": valid,
        "n_total": n_total,
        "n_invalid": n_invalid,
        "n_valid": n_total - n_invalid,
        "pct_masked": 100.0 * n_invalid / n_total,
        "n_stuck_low": int(stuck_low.sum()),
        "n_stuck_high": int(stuck_high.sum()),
        "n_hot": int(hot.sum()),
        "n_low_var": int(low_var.sum()),
        "mu_median": mu_med,
        "mu_mad": mu_mad,
        "hot_threshold": mu_med + hot_k * scale,
        "sigma_min": sigma_min,
        "max_adu": float(max_adu),
    }
    return valid, info


def build_mask_from_config(
    calibration_frames: np.ndarray,
    cfg: dict[str, Any],
    *,
    max_adu: int | float,
) -> tuple[np.ndarray, dict[str, Any]]:
    m = cfg.get("mask", {})
    return build_exclusion_mask(
        calibration_frames,
        max_adu=max_adu,
        stuck_tolerance=float(m.get("stuck_tolerance", 0.5)),
        hot_k=float(m.get("hot_k", 5.0)),
        sigma_min=float(m.get("sigma_min", 0.5)),
    )
