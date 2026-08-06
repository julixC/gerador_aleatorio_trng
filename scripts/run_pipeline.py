#!/usr/bin/env python3
"""CLI entry point for the TRNG pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trng.config import load_config
from trng.pipeline import print_summary, run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CMOS dark-frame TRNG pipeline")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write outputs/ artifacts",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = run_pipeline(cfg=cfg, save_outputs=not args.no_save)
    print_summary(result)
    if not args.no_save:
        print(f"Outputs: {result.get('output_dir')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
