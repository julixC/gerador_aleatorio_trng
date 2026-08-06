"""Per-frame / block fairness analysis, independence tests, bit packing."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from trng.bits import von_neumann
from trng.stats import shannon_entropy_bits, tost_fairness, z_test_fairness


def analyze_bit_sequence(
    bits: np.ndarray,
    *,
    alpha: float = 0.05,
    z_critical: float = 1.96,
    tost_delta: float = 0.001,
) -> dict[str, Any]:
    """Entropy + Z + TOST for one bit sequence."""
    ent = shannon_entropy_bits(bits)
    zres = z_test_fairness(bits, alpha=alpha, z_critical=z_critical)
    tost = tost_fairness(bits, delta=tost_delta, alpha=alpha)
    return {"entropy": ent, "z_test": zres, "tost": tost}


def per_frame_conditioned_analysis(
    frame_raw_chunks: list[np.ndarray],
    *,
    alpha: float = 0.05,
    z_critical: float = 1.96,
    tost_delta: float = 0.001,
) -> dict[str, Any]:
    """
    Apply Von Neumann per frame, then fairness metrics per frame.

    Closes the Z discourse: with n ≈ bits-per-frame (not tens of millions),
    the classical Z often stops rejecting H0 even when the global stream does.
    """
    rows: list[dict[str, Any]] = []
    conditioned_chunks: list[np.ndarray] = []

    for i, raw in enumerate(frame_raw_chunks):
        cond, vn = von_neumann(raw)
        conditioned_chunks.append(cond)
        metrics = analyze_bit_sequence(
            cond, alpha=alpha, z_critical=z_critical, tost_delta=tost_delta
        )
        rows.append(
            {
                "frame": i,
                "n_raw": int(raw.size),
                "n_conditioned": int(cond.size),
                "vn_yield": vn["yield"],
                "p": metrics["entropy"]["p"],
                "H": metrics["entropy"]["H"],
                "z": metrics["z_test"]["z"],
                "z_p_value": metrics["z_test"]["p_value"],
                "accept_fair_H0": metrics["z_test"]["accept_fair"],
                "tost_equivalent": metrics["tost"]["equivalent"],
                "effect_abs": metrics["z_test"]["effect_abs"],
            }
        )

    accept_rate = float(np.mean([r["accept_fair_H0"] for r in rows])) if rows else float("nan")
    tost_rate = float(np.mean([r["tost_equivalent"] for r in rows])) if rows else float("nan")
    return {
        "frames": rows,
        "n_frames": len(rows),
        "frac_accept_z_H0": accept_rate,
        "frac_tost_equivalent": tost_rate,
        "mean_p": float(np.mean([r["p"] for r in rows])) if rows else float("nan"),
        "std_p": float(np.std([r["p"] for r in rows], ddof=1)) if len(rows) > 1 else float("nan"),
        "conditioned_chunks": conditioned_chunks,
    }


def block_fairness_analysis(
    bits: np.ndarray,
    block_size: int,
    *,
    alpha: float = 0.05,
    z_critical: float = 1.96,
    tost_delta: float = 0.001,
) -> dict[str, Any]:
    """Split conditioned stream into fixed-size blocks; Z/TOST per block."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if block_size < 100:
        raise ValueError("block_size must be >= 100")
    n_blocks = bits.size // block_size
    rows: list[dict[str, Any]] = []
    for i in range(n_blocks):
        chunk = bits[i * block_size : (i + 1) * block_size]
        metrics = analyze_bit_sequence(
            chunk, alpha=alpha, z_critical=z_critical, tost_delta=tost_delta
        )
        rows.append(
            {
                "block": i,
                "n": block_size,
                "p": metrics["entropy"]["p"],
                "H": metrics["entropy"]["H"],
                "z": metrics["z_test"]["z"],
                "z_p_value": metrics["z_test"]["p_value"],
                "accept_fair_H0": metrics["z_test"]["accept_fair"],
                "tost_equivalent": metrics["tost"]["equivalent"],
                "effect_abs": metrics["z_test"]["effect_abs"],
            }
        )
    accept_rate = float(np.mean([r["accept_fair_H0"] for r in rows])) if rows else float("nan")
    tost_rate = float(np.mean([r["tost_equivalent"] for r in rows])) if rows else float("nan")
    return {
        "blocks": rows,
        "block_size": block_size,
        "n_blocks": n_blocks,
        "n_unused_tail": int(bits.size - n_blocks * block_size),
        "frac_accept_z_H0": accept_rate,
        "frac_tost_equivalent": tost_rate,
    }


def autocorrelation_lag(
    bits: np.ndarray,
    lag: int = 1,
    *,
    max_samples: int | None = 2_000_000,
) -> dict[str, Any]:
    """
    Pearson correlation between bits[t] and bits[t+lag].

    Under ideal independent fair bits, E[corr] ≈ 0.
    """
    bits = np.asarray(bits, dtype=np.float64).ravel()
    if bits.size <= lag:
        return {"lag": lag, "r": float("nan"), "n_pairs": 0, "p_value": float("nan")}
    if max_samples is not None and bits.size > max_samples:
        # Contiguous prefix keeps temporal structure; avoid random subsample bias in lag
        bits = bits[:max_samples]
    x = bits[:-lag]
    y = bits[lag:]
    if x.std() == 0 or y.std() == 0:
        r = 0.0
        p = 1.0
    else:
        r, p = stats.pearsonr(x, y)
    return {
        "lag": int(lag),
        "r": float(r),
        "n_pairs": int(x.size),
        "p_value": float(p),
    }


def runs_test(
    bits: np.ndarray,
    *,
    max_samples: int | None = 2_000_000,
) -> dict[str, Any]:
    """
    Wald–Wolfowitz runs test for binary sequences.

    H0: bits are independent (exchangeable) with fixed p.
    Two-sided normal approximation.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if max_samples is not None and bits.size > max_samples:
        bits = bits[:max_samples]
    n = bits.size
    if n < 3:
        return {
            "n": n,
            "n_runs": 0,
            "n0": 0,
            "n1": 0,
            "z": float("nan"),
            "p_value": float("nan"),
            "reject_independence_H0": False,
        }
    n1 = int(bits.sum())
    n0 = n - n1
    # Number of runs
    changes = np.diff(bits.astype(np.int8)) != 0
    n_runs = int(changes.sum()) + 1

    if n0 == 0 or n1 == 0:
        return {
            "n": n,
            "n_runs": n_runs,
            "n0": n0,
            "n1": n1,
            "z": float("nan"),
            "p_value": float("nan"),
            "reject_independence_H0": True,
        }

    mu = (2.0 * n0 * n1) / n + 1.0
    var = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n * n * (n - 1.0))
    if var <= 0:
        z = float("nan")
        p_value = float("nan")
        reject = False
    else:
        z = (n_runs - mu) / np.sqrt(var)
        p_value = float(2.0 * stats.norm.sf(abs(z)))
        reject = bool(p_value < 0.05)

    return {
        "n": n,
        "n_runs": n_runs,
        "n0": n0,
        "n1": n1,
        "expected_runs": float(mu),
        "z": float(z),
        "p_value": p_value,
        "reject_independence_H0": reject,
    }


def spatial_neighbor_correlation(
    bit_rate_map: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Correlation of bit-rate between horizontal / vertical neighbors.

    Links independence section to the spatial structure already seen in Welch.
    """
    m = bit_rate_map.astype(np.float64).copy()
    m = np.where(valid_mask, m, np.nan)

    def _pair_corr(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 3:
            return {"r": float("nan"), "n_pairs": 0, "p_value": float("nan")}
        r, p = stats.pearsonr(a[mask], b[mask])
        return {"r": float(r), "n_pairs": int(mask.sum()), "p_value": float(p)}

    horiz = _pair_corr(m[:, :-1], m[:, 1:])
    vert = _pair_corr(m[:-1, :], m[1:, :])
    return {"horizontal": horiz, "vertical": vert}


def independence_battery(
    conditioned_bits: np.ndarray,
    bit_rate_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    max_samples: int = 2_000_000,
    lags: tuple[int, ...] = (1, 2, 8, 64),
) -> dict[str, Any]:
    """Bundle autocorr, runs test, and spatial neighbor correlations."""
    ac = {f"lag_{lag}": autocorrelation_lag(conditioned_bits, lag, max_samples=max_samples) for lag in lags}
    return {
        "autocorrelation": ac,
        "runs_test": runs_test(conditioned_bits, max_samples=max_samples),
        "spatial_bit_rate": spatial_neighbor_correlation(bit_rate_map, valid_mask),
        "max_samples": max_samples,
    }


def pack_bits_to_integers(
    bits: np.ndarray,
    width: int = 32,
) -> np.ndarray:
    """Pack bits (MSB first within each word) into uint32 or uint64 integers."""
    if width not in (8, 16, 32, 64):
        raise ValueError("width must be 8, 16, 32, or 64")
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n_words = bits.size // width
    if n_words == 0:
        dtype = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[width]
        return np.array([], dtype=dtype)
    trimmed = bits[: n_words * width].reshape(n_words, width)
    powers = (1 << np.arange(width - 1, -1, -1, dtype=np.uint64))
    values = (trimmed.astype(np.uint64) * powers).sum(axis=1)
    dtype = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[width]
    return values.astype(dtype)


def generator_product(
    conditioned_bits: np.ndarray,
    *,
    widths: tuple[int, ...] = (32, 64),
    sample_preview: int = 20,
) -> dict[str, Any]:
    """
    Application layer: turn the bit stream into usable random integers.

    Does not replace bit-level validation; demonstrates the TRNG as a product.
    """
    out: dict[str, Any] = {"widths": {}, "sample_preview": {}}
    for w in widths:
        ints = pack_bits_to_integers(conditioned_bits, width=w)
        max_val = (1 << w) - 1
        # Uniformity χ² on 256 bins of the high bits / normalized values
        if ints.size >= 256:
            # Use upper 8 bits of each word for a quick uniformity check
            if w >= 8:
                high = (ints.astype(np.uint64) >> (w - 8)).astype(np.uint8)
            else:
                high = ints.astype(np.uint8)
            counts = np.bincount(high, minlength=256)
            expected = ints.size / 256.0
            chi2 = float(((counts - expected) ** 2 / expected).sum())
            p_chi2 = float(stats.chi2.sf(chi2, 255))
        else:
            chi2, p_chi2 = float("nan"), float("nan")

        out["widths"][str(w)] = {
            "n_integers": int(ints.size),
            "bits_used": int(ints.size * w),
            "bits_discarded_tail": int(conditioned_bits.size % w),
            "mean_normalized": float(ints.astype(np.float64).mean() / max_val) if ints.size else float("nan"),
            "chi2_high8": chi2,
            "chi2_high8_p_value": p_chi2,
            "integers": ints,
        }
        preview = ints[:sample_preview]
        out["sample_preview"][str(w)] = [int(x) for x in preview]
    return out
