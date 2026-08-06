"""Median binarization (discard ties) and Von Neumann extractor."""

from __future__ import annotations

from typing import Any

import numpy as np


def binarize_frame(
    frame: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Binarize one frame using median of valid pixels.

    > median -> 1, < median -> 0, == median discarded.
    Returns 1D uint8 bit array (only decided bits) in row-major order of valid,
    non-tied pixels.
    """
    if frame.shape != valid_mask.shape:
        raise ValueError("frame and valid_mask shape mismatch")

    vals = frame[valid_mask].astype(np.float64)
    if vals.size == 0:
        raise ValueError("No valid pixels in frame")

    med = float(np.median(vals))
    # Positions in full frame that are valid
    coords = np.argwhere(valid_mask)
    pixel_vals = frame[valid_mask].astype(np.float64)

    gt = pixel_vals > med
    lt = pixel_vals < med
    keep = gt | lt
    bits = np.zeros(int(keep.sum()), dtype=np.uint8)
    bits[gt[keep]] = 1
    # lt[keep] already 0

    info = {
        "median": med,
        "n_valid": int(vals.size),
        "n_ties": int((~keep).sum()),
        "n_bits": int(bits.size),
        "n_ones_raw": int(bits.sum()),
        "coords_used": coords[keep],
    }
    return bits, info


def extract_raw_bits(
    generation_frames: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flatten binarized bits from all generation frames (ties discarded)."""
    chunks: list[np.ndarray] = []
    n_ties = 0
    medians: list[float] = []

    h, w = valid_mask.shape
    # Aggregate count of 1s and decisions per pixel across frames
    ones_count = np.zeros((h, w), dtype=np.int64)
    decision_count = np.zeros((h, w), dtype=np.int64)

    for i in range(generation_frames.shape[0]):
        bits, info = binarize_frame(generation_frames[i], valid_mask)
        chunks.append(bits)
        n_ties += info["n_ties"]
        medians.append(info["median"])

        coords = info["coords_used"]
        if coords.size:
            ys, xs = coords[:, 0], coords[:, 1]
            decision_count[ys, xs] += 1
            ones_count[ys, xs] += bits.astype(np.int64)

    raw_bits = np.concatenate(chunks) if chunks else np.array([], dtype=np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        bit_rate_map = np.full((h, w), np.nan, dtype=np.float64)
        ok = decision_count > 0
        bit_rate_map[ok] = ones_count[ok] / decision_count[ok]

    meta = {
        "n_frames": int(generation_frames.shape[0]),
        "n_raw_bits": int(raw_bits.size),
        "n_ties_total": n_ties,
        "medians": medians,
        "p_raw": float(raw_bits.mean()) if raw_bits.size else float("nan"),
        "bit_rate_map": bit_rate_map,
        "decision_count": decision_count,
        "ones_count": ones_count,
        "frame_chunks": chunks,
    }
    return raw_bits, meta


def von_neumann(bits: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Non-overlapping Von Neumann extractor:
      01 -> 0, 10 -> 1, 00/11 discarded.
    """
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    n = bits.size - (bits.size % 2)
    pairs = bits[:n].reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    keep = a != b
    out = b[keep].astype(np.uint8)  # 01 -> 0, 10 -> 1

    meta = {
        "n_input": int(bits.size),
        "n_pairs": int(pairs.shape[0]),
        "n_kept": int(out.size),
        "n_discarded_pairs": int((~keep).sum()),
        "yield": float(out.size / pairs.shape[0]) if pairs.shape[0] else 0.0,
        "p_conditioned": float(out.mean()) if out.size else float("nan"),
    }
    return out, meta
