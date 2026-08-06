"""Load smartphone DNG / RAW frames without demosaicing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

try:
    import rawpy
except ImportError:  # pragma: no cover
    rawpy = None  # type: ignore


ChannelMode = Literal["full_bayer", "green"]


def _require_rawpy() -> None:
    if rawpy is None:
        raise ImportError(
            "rawpy is required to load DNG files. Install with: pip install rawpy"
        )


def list_raw_files(directory: str | Path) -> list[Path]:
    """List DNG/RAW files in a directory (sorted by name)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    patterns = ("*.dng", "*.DNG", "*.raw", "*.RAW")
    files: list[Path] = []
    for pat in patterns:
        files.extend(directory.glob(pat))
    # unique + sorted
    return sorted({f.resolve() for f in files}, key=lambda p: p.name.lower())


def load_dng(
    path: str | Path,
    *,
    channel: ChannelMode = "green",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load a single DNG as a 2D uint16 array (no demosaic, no auto-bright).

    channel:
      - "full_bayer": entire CFA mosaic as 2D
      - "green": subsample green photosites (even rows/cols pattern RGGB-like;
        if pattern differs, still takes (even,odd) and (odd,even) greens and
        interleaves into a dense half-resolution grid approximately)
    """
    _require_rawpy()
    path = Path(path)
    with rawpy.imread(str(path)) as raw:
        mosaic = np.asarray(raw.raw_image_visible, dtype=np.uint16).copy()
        black = int(np.mean(raw.black_level_per_channel)) if hasattr(raw, "black_level_per_channel") else 0
        white = int(raw.white_level) if hasattr(raw, "white_level") else int(mosaic.max())
        pattern = None
        try:
            pattern = raw.raw_pattern.tolist()
        except Exception:
            pattern = None

        if channel == "full_bayer":
            image = mosaic
        elif channel == "green":
            image = _extract_green(mosaic, pattern)
        else:
            raise ValueError(f"Unknown channel mode: {channel}")

        meta: dict[str, Any] = {
            "source": "dng",
            "path": str(path),
            "height": int(image.shape[0]),
            "width": int(image.shape[1]),
            "max_adu": white,
            "black_level": black,
            "channel": channel,
            "raw_pattern": pattern,
            "bit_depth": int(np.ceil(np.log2(max(white, 1)))),
        }
    return image, meta


def _extract_green(mosaic: np.ndarray, pattern: list | None) -> np.ndarray:
    """Extract green photosites into a contiguous 2D array (~H/2 x W)."""
    h, w = mosaic.shape
    # Default RGGB: G at (0,1) and (1,0)
    g_coords: list[tuple[int, int]] = []
    if pattern is not None and len(pattern) == 2 and len(pattern[0]) == 2:
        # raw_pattern values: 0=R, 1=G, 2=B, 3=G2 typically
        for i in range(2):
            for j in range(2):
                if pattern[i][j] in (1, 3):
                    g_coords.append((i, j))
    if not g_coords:
        g_coords = [(0, 1), (1, 0)]

    # Stack greens as two half-res planes then average spatially into one plane
    planes = []
    for gi, gj in g_coords:
        planes.append(mosaic[gi:h:2, gj:w:2].astype(np.float64))
    # Align shapes
    min_h = min(p.shape[0] for p in planes)
    min_w = min(p.shape[1] for p in planes)
    stacked = np.stack([p[:min_h, :min_w] for p in planes], axis=0)
    return np.rint(stacked.mean(axis=0)).astype(np.uint16)


def load_dng_stack(
    paths: list[Path] | list[str],
    *,
    channel: ChannelMode = "green",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load multiple DNGs into (N, H, W) uint16; all must share shape."""
    if not paths:
        raise ValueError("No DNG paths provided")
    images: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    for p in paths:
        img, meta = load_dng(p, channel=channel)
        images.append(img)
        metas.append(meta)

    shapes = {im.shape for im in images}
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent DNG shapes: {shapes}")

    stack = np.stack(images, axis=0)
    meta0 = metas[0]
    meta: dict[str, Any] = {
        "source": "dng_stack",
        "n_frames": stack.shape[0],
        "height": stack.shape[1],
        "width": stack.shape[2],
        "max_adu": meta0["max_adu"],
        "black_level": meta0.get("black_level", 0),
        "channel": channel,
        "paths": [str(p) for p in paths],
        "bit_depth": meta0.get("bit_depth"),
    }
    return stack, meta


def load_dng_directory(
    directory: str | Path,
    *,
    channel: ChannelMode = "green",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load all DNGs from a directory into a stack."""
    files = list_raw_files(directory)
    if not files:
        raise FileNotFoundError(f"No DNG/RAW files in {directory}")
    return load_dng_stack(files, channel=channel)
