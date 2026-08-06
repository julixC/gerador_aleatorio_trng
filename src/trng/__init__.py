"""TRNG pipeline: entropy from CMOS dark-frame noise."""

from trng.config import load_config, resolve_split
from trng.pipeline import run_pipeline, print_summary

__all__ = ["load_config", "resolve_split", "run_pipeline", "print_summary"]
