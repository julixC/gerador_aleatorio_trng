"""Synthetic dark-frame generator (noise + dead/hot pixels + optional leak)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def generate_dark_frames(
    n_frames: int,
    height: int,
    width: int,
    *,
    bit_depth: int = 12,
    noise_mean: float = 64.0,
    noise_std: float = 8.0,
    n_dead: int = 40,
    n_hot: int = 60,
    hot_mean: float = 800.0,
    hot_std: float = 20.0,
    leak_amplitude: float = 4.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Generate a stack of synthetic dark frames shaped (N, H, W), uint16.

    Returns
    -------
    frames : ndarray uint16
    meta : dict with max_adu, dead/hot coordinates, seed, etc.
    """
    if bit_depth < 8 or bit_depth > 16:
        raise ValueError("bit_depth must be in [8, 16]")
    max_adu = (1 << bit_depth) - 1
    rng = np.random.default_rng(seed)

    noise = rng.normal(noise_mean, noise_std, size=(n_frames, height, width))

    if leak_amplitude:
        ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
        xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
        leak = leak_amplitude * (ys + xs) / 2.0
        noise = noise + leak[None, :, :]

    n_pix = height * width
    flat_idx = rng.choice(n_pix, size=min(n_dead + n_hot, n_pix), replace=False)
    dead_idx = flat_idx[:n_dead] if n_dead else np.array([], dtype=int)
    hot_idx = flat_idx[n_dead : n_dead + n_hot] if n_hot else np.array([], dtype=int)

    dead_yx = np.unravel_index(dead_idx, (height, width)) if len(dead_idx) else None
    hot_yx = np.unravel_index(hot_idx, (height, width)) if len(hot_idx) else None

    if dead_yx is not None:
        noise[:, dead_yx[0], dead_yx[1]] = 0.0

    if hot_yx is not None:
        hot_noise = rng.normal(hot_mean, hot_std, size=(n_frames, len(hot_idx)))
        noise[:, hot_yx[0], hot_yx[1]] = hot_noise

    frames = np.clip(np.rint(noise), 0, max_adu).astype(np.uint16)

    meta: dict[str, Any] = {
        "source": "synthetic",
        "n_frames": n_frames,
        "height": height,
        "width": width,
        "bit_depth": bit_depth,
        "max_adu": max_adu,
        "seed": seed,
        "n_dead": int(len(dead_idx)),
        "n_hot": int(len(hot_idx)),
        "dead_coords": (
            list(zip(dead_yx[0].tolist(), dead_yx[1].tolist())) if dead_yx else []
        ),
        "hot_coords": (
            list(zip(hot_yx[0].tolist(), hot_yx[1].tolist())) if hot_yx else []
        ),
        "leak_amplitude": leak_amplitude,
    }
    return frames, meta


def generate_from_config(cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Build synthetic stack using config['synthetic'] and config['seed']."""
    s = cfg.get("synthetic", {})
    frames, meta = generate_dark_frames(
        n_frames=int(s.get("n_total", 100)),
        height=int(s.get("height", 256)),
        width=int(s.get("width", 256)),
        bit_depth=int(s.get("bit_depth", 12)),
        noise_mean=float(s.get("noise_mean", 64.0)),
        noise_std=float(s.get("noise_std", 8.0)),
        n_dead=int(s.get("n_dead", 40)),
        n_hot=int(s.get("n_hot", 60)),
        hot_mean=float(s.get("hot_mean", 800.0)),
        hot_std=float(s.get("hot_std", 20.0)),
        leak_amplitude=float(s.get("leak_amplitude", 4.0)),
        seed=int(cfg.get("seed", 42)),
    )

    if cfg.get("data", {}).get("save_synthetic"):
        out_dir = Path(cfg["data"]["synthetic_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "synthetic_stack.npy"
        np.save(path, frames)
        meta["saved_path"] = str(path)

    return frames, meta
