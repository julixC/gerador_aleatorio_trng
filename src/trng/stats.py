"""Shannon entropy, Z-test / TOST, and Welch quadrant tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def shannon_entropy_bits(bits: np.ndarray) -> dict[str, Any]:
    """Binary Shannon entropy H in bits/bit; p = P(bit=1)."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n = bits.size
    if n == 0:
        return {"H": float("nan"), "p": float("nan"), "n": 0, "n_ones": 0}
    n_ones = int(bits.sum())
    p = n_ones / n
    if p <= 0.0 or p >= 1.0:
        H = 0.0
    else:
        H = float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))
    return {"H": H, "p": float(p), "n": n, "n_ones": n_ones}


def proportion_ci(
    p_hat: float,
    n: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """
    Wald CI for a binomial proportion.
    Returns (ci_low, ci_high, se).
    """
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se = float(np.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / n))
    return p_hat - z * se, p_hat + z * se, se


def z_test_fairness(
    bits: np.ndarray,
    *,
    alpha: float = 0.05,
    z_critical: float = 1.96,
) -> dict[str, Any]:
    """
    Two-sided Z-test for H0: p = 0.5, plus Wald CI for p_hat.

    Accept H0 if |z| < z_critical (default 1.96 for alpha=5%).
    Effect size reported as |p_hat - 0.5|.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n = bits.size
    if n == 0:
        return {
            "z": float("nan"),
            "p_value": float("nan"),
            "p_hat": float("nan"),
            "effect_abs": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se_hat": float("nan"),
            "n": 0,
            "reject_H0": False,
            "accept_fair": False,
            "alpha": alpha,
            "z_critical": z_critical,
        }
    p_hat = float(bits.mean())
    se_h0 = np.sqrt(0.5 * 0.5 / n)
    z = (p_hat - 0.5) / se_h0
    p_value = float(2.0 * stats.norm.sf(abs(z)))
    reject = abs(z) >= z_critical
    ci_low, ci_high, se_hat = proportion_ci(p_hat, n, alpha=alpha)
    return {
        "z": float(z),
        "p_value": p_value,
        "p_hat": p_hat,
        "effect_abs": float(abs(p_hat - 0.5)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se_hat": float(se_hat),
        "n": n,
        "reject_H0": bool(reject),
        "accept_fair": bool(not reject),
        "alpha": alpha,
        "z_critical": z_critical,
    }


def tost_fairness(
    bits: np.ndarray,
    *,
    delta: float = 0.001,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Two One-Sided Tests (TOST) for practical fairness.

    Equivalence region: (0.5 - delta, 0.5 + delta).
    Declare equivalent if both one-sided tests reject at level alpha:
      H0_L: p <= 0.5 - delta   vs  H1_L: p > 0.5 - delta
      H0_U: p >= 0.5 + delta   vs  H1_U: p < 0.5 + delta
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n = bits.size
    if delta <= 0 or delta >= 0.5:
        raise ValueError("tost_delta must be in (0, 0.5)")
    if n == 0:
        return {
            "delta": delta,
            "alpha": alpha,
            "p_hat": float("nan"),
            "z_lower": float("nan"),
            "z_upper": float("nan"),
            "p_lower": float("nan"),
            "p_upper": float("nan"),
            "equivalent": False,
            "n": 0,
            "low_bound": 0.5 - delta,
            "high_bound": 0.5 + delta,
        }

    p_hat = float(bits.mean())
    se = float(np.sqrt(max(p_hat * (1.0 - p_hat), 1e-16) / n))
    low = 0.5 - delta
    high = 0.5 + delta
    z_lower = (p_hat - low) / se
    z_upper = (p_hat - high) / se
    p_lower = float(stats.norm.sf(z_lower))  # P(Z > z_lower) under N(0,1) for lower bound test
    # For H1: p < high, we need left-tail: Phi(z_upper)
    p_upper = float(stats.norm.cdf(z_upper))
    equivalent = (p_lower < alpha) and (p_upper < alpha)

    return {
        "delta": float(delta),
        "alpha": float(alpha),
        "p_hat": p_hat,
        "z_lower": float(z_lower),
        "z_upper": float(z_upper),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "equivalent": bool(equivalent),
        "n": n,
        "low_bound": float(low),
        "high_bound": float(high),
    }


def cohens_d(xa: np.ndarray, xb: np.ndarray) -> float:
    """Pooled-SD Cohen's d for two independent samples."""
    na, nb = xa.size, xb.size
    if na < 2 or nb < 2:
        return float("nan")
    va = float(np.var(xa, ddof=1))
    vb = float(np.var(xb, ddof=1))
    pooled = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if pooled <= 0:
        return float("nan")
    return float((np.mean(xa) - np.mean(xb)) / np.sqrt(pooled))


def split_quadrants(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Split 2D array into NW, NE, SW, SE (rows x cols midpoints)."""
    if arr.ndim != 2:
        raise ValueError("arr must be 2D")
    h, w = arr.shape
    mh, mw = h // 2, w // 2
    return {
        "NW": arr[:mh, :mw],
        "NE": arr[:mh, mw:],
        "SW": arr[mh:, :mw],
        "SE": arr[mh:, mw:],
    }


def welch_quadrant_tests(
    values_2d: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Welch t-tests between quadrant pairs on flattened valid values.

    Also reports mean_diff and Cohen's d (effect sizes).
    """
    if pairs is None:
        pairs = [("NW", "NE"), ("NW", "SW"), ("NW", "SE"), ("NE", "SW"), ("NE", "SE"), ("SW", "SE")]

    data = values_2d.astype(np.float64).copy()
    if valid_mask is not None:
        data = np.where(valid_mask, data, np.nan)

    quads = split_quadrants(data)
    results = []
    for a, b in pairs:
        xa = quads[a].ravel()
        xb = quads[b].ravel()
        xa = xa[np.isfinite(xa)]
        xb = xb[np.isfinite(xb)]
        if xa.size < 2 or xb.size < 2:
            entry = {
                "pair": f"{a}-vs-{b}",
                "a": a,
                "b": b,
                "mean_a": float("nan"),
                "mean_b": float("nan"),
                "mean_diff": float("nan"),
                "cohens_d": float("nan"),
                "t": float("nan"),
                "p_value": float("nan"),
                "n_a": int(xa.size),
                "n_b": int(xb.size),
            }
        else:
            t_res = stats.ttest_ind(xa, xb, equal_var=False, nan_policy="omit")
            mean_a = float(np.mean(xa))
            mean_b = float(np.mean(xb))
            entry = {
                "pair": f"{a}-vs-{b}",
                "a": a,
                "b": b,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_diff": mean_a - mean_b,
                "cohens_d": cohens_d(xa, xb),
                "t": float(t_res.statistic),
                "p_value": float(t_res.pvalue),
                "n_a": int(xa.size),
                "n_b": int(xb.size),
            }
        results.append(entry)

    return {"quadrant_means": {k: float(np.nanmean(v)) for k, v in quads.items()}, "tests": results}


def summarize_pipeline_stats(
    conditioned_bits: np.ndarray,
    generation_frames: np.ndarray,
    valid_mask: np.ndarray,
    bit_rate_map: np.ndarray,
    temporal_mu: np.ndarray,
    *,
    alpha: float = 0.05,
    z_critical: float = 1.96,
    tost_delta: float = 0.001,
) -> dict[str, Any]:
    """Bundle entropy, Z-test, TOST, and Welch tests (raw + detrended)."""
    ent = shannon_entropy_bits(conditioned_bits)
    zres = z_test_fairness(conditioned_bits, alpha=alpha, z_critical=z_critical)
    tost = tost_fairness(conditioned_bits, delta=tost_delta, alpha=alpha)

    gen_mu = generation_frames.astype(np.float64).mean(axis=0)
    # Remove fixed-pattern / calibration mean map (spatial detrend)
    gen_mu_detrended = gen_mu - temporal_mu.astype(np.float64)

    welch_intensity = welch_quadrant_tests(gen_mu, valid_mask)
    welch_intensity_detrended = welch_quadrant_tests(gen_mu_detrended, valid_mask)
    welch_bits = welch_quadrant_tests(bit_rate_map, valid_mask)
    welch_cal_mu = welch_quadrant_tests(temporal_mu, valid_mask)

    return {
        "entropy": ent,
        "z_test": zres,
        "tost": tost,
        "welch_intensity": welch_intensity,
        "welch_intensity_detrended": welch_intensity_detrended,
        "welch_bit_rate": welch_bits,
        "welch_calibration_mu": welch_cal_mu,
        "generation_mean": gen_mu,
        "generation_mean_detrended": gen_mu_detrended,
    }
