"""Load YAML config and resolve calibration / generation split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SplitResult:
    n_calibration: int
    n_generation: int
    mode: str  # "fraction" | "explicit" | "folders"


def project_root() -> Path:
    """Repository root (parent of src/)."""
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml; paths relative to project root become absolute Path objects."""
    root = project_root()
    cfg_path = Path(path) if path else root / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data = cfg.setdefault("data", {})
    for key in (
        "single_dir",
        "calibration_dir",
        "generation_dir",
        "synthetic_dir",
    ):
        if key in data and data[key] is not None:
            p = Path(data[key])
            data[key] = p if p.is_absolute() else root / p

    out = cfg.setdefault("output", {})
    if "dir" in out and out["dir"] is not None:
        p = Path(out["dir"])
        out["dir"] = p if p.is_absolute() else root / p

    cfg["_root"] = root
    cfg["_config_path"] = cfg_path
    return cfg


def resolve_split(
    n_available: int,
    split_cfg: dict[str, Any] | None,
    *,
    folders_mode: bool = False,
    n_calibration_folder: int | None = None,
    n_generation_folder: int | None = None,
) -> SplitResult:
    """
    Resolve how many frames go to calibration vs generation.

    Priority:
      1. folders_mode — use folder counts as-is (no remix).
      2. Explicit n_calibration and n_generation in split_cfg.
      3. calibration_fraction (default 0.2); remainder is generation.

    Raises ValueError if counts exceed available frames or are invalid.
    """
    if folders_mode:
        if n_calibration_folder is None or n_generation_folder is None:
            raise ValueError(
                "folders_mode requires n_calibration_folder and n_generation_folder"
            )
        if n_calibration_folder < 1 or n_generation_folder < 1:
            raise ValueError(
                "calibration and generation folders must each contain at least 1 frame"
            )
        return SplitResult(
            n_calibration=n_calibration_folder,
            n_generation=n_generation_folder,
            mode="folders",
        )

    split_cfg = split_cfg or {}
    n_cal_ex = split_cfg.get("n_calibration")
    n_gen_ex = split_cfg.get("n_generation")

    if n_cal_ex is not None or n_gen_ex is not None:
        if n_cal_ex is None or n_gen_ex is None:
            raise ValueError(
                "Provide both split.n_calibration and split.n_generation, "
                "or use split.calibration_fraction only"
            )
        n_cal = int(n_cal_ex)
        n_gen = int(n_gen_ex)
        if n_cal < 1 or n_gen < 1:
            raise ValueError("n_calibration and n_generation must be >= 1")
        if n_cal + n_gen > n_available:
            raise ValueError(
                f"Explicit split {n_cal}+{n_gen}={n_cal + n_gen} exceeds "
                f"available frames ({n_available})"
            )
        return SplitResult(n_calibration=n_cal, n_generation=n_gen, mode="explicit")

    frac = float(split_cfg.get("calibration_fraction", 0.2))
    if not 0.0 < frac < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")

    n_cal = int(round(n_available * frac))
    n_cal = max(1, min(n_cal, n_available - 1))
    n_gen = n_available - n_cal
    if n_gen < 1:
        raise ValueError(
            f"With n_available={n_available} and fraction={frac}, "
            "generation set would be empty"
        )
    return SplitResult(n_calibration=n_cal, n_generation=n_gen, mode="fraction")


def apply_split(
    frames: Any,
    split: SplitResult,
) -> tuple[Any, Any]:
    """Split a frame stack (N, H, W) into calibration and generation stacks."""
    n = frames.shape[0]
    need = split.n_calibration + split.n_generation
    if need > n:
        raise ValueError(f"Need {need} frames, stack has {n}")
    cal = frames[: split.n_calibration]
    gen = frames[split.n_calibration : split.n_calibration + split.n_generation]
    return cal, gen
