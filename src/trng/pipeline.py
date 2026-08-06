"""End-to-end TRNG pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trng.analysis_ext import (
    block_fairness_analysis,
    generator_product,
    independence_battery,
    per_frame_conditioned_analysis,
)
from trng.bits import extract_raw_bits, von_neumann
from trng.config import apply_split, load_config, resolve_split
from trng.io_raw import load_dng_directory
from trng.mask import build_mask_from_config
from trng.plots import save_all_figures
from trng.stats import summarize_pipeline_stats
from trng.synthetic import generate_from_config


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def load_frames(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """
    Load or generate frames according to cfg['data']['mode'].

    Returns
    -------
    all_or_cal : stack used when splitting, or calibration if folders mode
    generation_or_none : generation stack if folders mode else None
    unused : always None (placeholder)
    meta : source metadata
    """
    mode = cfg.get("data", {}).get("mode", "synthetic")

    if mode == "synthetic":
        frames, meta = generate_from_config(cfg)
        return frames, None, None, meta

    if mode == "dng_split":
        directory = cfg["data"]["single_dir"]
        frames, meta = load_dng_directory(directory, channel="green")
        return frames, None, None, meta

    if mode == "dng_folders":
        cal, cal_meta = load_dng_directory(cfg["data"]["calibration_dir"], channel="green")
        gen, gen_meta = load_dng_directory(cfg["data"]["generation_dir"], channel="green")
        if cal.shape[1:] != gen.shape[1:]:
            raise ValueError(
                f"Calibration and generation spatial shapes differ: "
                f"{cal.shape[1:]} vs {gen.shape[1:]}"
            )
        meta = {
            "source": "dng_folders",
            "max_adu": cal_meta["max_adu"],
            "bit_depth": cal_meta.get("bit_depth"),
            "calibration_meta": cal_meta,
            "generation_meta": gen_meta,
            "n_calibration": cal.shape[0],
            "n_generation": gen.shape[0],
            "height": cal.shape[1],
            "width": cal.shape[2],
        }
        return cal, gen, None, meta

    raise ValueError(f"Unknown data.mode: {mode}")


def run_pipeline(
    config_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    *,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """
    Run full pipeline: load → split → mask → bits → Von Neumann → stats → plots.
    """
    if cfg is None:
        cfg = load_config(config_path)

    mode = cfg.get("data", {}).get("mode", "synthetic")
    frames_a, frames_b, _, source_meta = load_frames(cfg)
    max_adu = int(source_meta.get("max_adu", (1 << int(source_meta.get("bit_depth", 12))) - 1))

    if mode == "dng_folders":
        calibration = frames_a
        generation = frames_b
        assert generation is not None
        split = resolve_split(
            n_available=calibration.shape[0] + generation.shape[0],
            split_cfg=cfg.get("split"),
            folders_mode=True,
            n_calibration_folder=calibration.shape[0],
            n_generation_folder=generation.shape[0],
        )
    else:
        split = resolve_split(frames_a.shape[0], cfg.get("split"))
        calibration, generation = apply_split(frames_a, split)

    valid_mask, mask_info = build_mask_from_config(calibration, cfg, max_adu=max_adu)
    raw_bits, bits_meta = extract_raw_bits(generation, valid_mask)
    conditioned, vn_meta = von_neumann(raw_bits)

    alpha = float(cfg.get("stats", {}).get("alpha", 0.05))
    z_crit = float(cfg.get("stats", {}).get("z_critical", 1.96))
    tost_delta = float(cfg.get("stats", {}).get("tost_delta", 0.001))
    block_size = int(cfg.get("stats", {}).get("block_size", 1_000_000))
    indep_max = int(cfg.get("stats", {}).get("independence_max_samples", 2_000_000))

    stats_bundle = summarize_pipeline_stats(
        conditioned,
        generation,
        valid_mask,
        bits_meta["bit_rate_map"],
        mask_info["mu"],
        alpha=alpha,
        z_critical=z_crit,
        tost_delta=tost_delta,
    )

    per_frame = per_frame_conditioned_analysis(
        bits_meta["frame_chunks"],
        alpha=alpha,
        z_critical=z_crit,
        tost_delta=tost_delta,
    )
    blocks = block_fairness_analysis(
        conditioned,
        block_size,
        alpha=alpha,
        z_critical=z_crit,
        tost_delta=tost_delta,
    )
    independence = independence_battery(
        conditioned,
        bits_meta["bit_rate_map"],
        valid_mask,
        max_samples=indep_max,
    )

    product_cfg = cfg.get("product", {})
    product = None
    if product_cfg.get("enabled", True):
        widths = tuple(int(w) for w in product_cfg.get("widths", [32, 64]))
        product = generator_product(
            conditioned,
            widths=widths,
            sample_preview=int(product_cfg.get("sample_preview", 20)),
        )

    zres = stats_bundle["z_test"]
    tost = stats_bundle["tost"]
    runs = independence["runs_test"]
    ac1 = independence["autocorrelation"]["lag_1"]

    result: dict[str, Any] = {
        "config": cfg,
        "source_meta": source_meta,
        "split": {
            "n_calibration": split.n_calibration,
            "n_generation": split.n_generation,
            "mode": split.mode,
        },
        "valid_mask": valid_mask,
        "mask_info": mask_info,
        "raw_bits": raw_bits,
        "conditioned_bits": conditioned,
        "bits_meta": bits_meta,
        "von_neumann": vn_meta,
        "stats": stats_bundle,
        "per_frame": per_frame,
        "blocks": blocks,
        "independence": independence,
        "product": product,
        "summary": {
            "n_calibration": split.n_calibration,
            "n_generation": split.n_generation,
            "pct_masked": mask_info["pct_masked"],
            "n_raw_bits": bits_meta["n_raw_bits"],
            "n_conditioned_bits": vn_meta["n_kept"],
            "von_neumann_yield": vn_meta["yield"],
            "H": stats_bundle["entropy"]["H"],
            "p": stats_bundle["entropy"]["p"],
            "p_ci_low": zres["ci_low"],
            "p_ci_high": zres["ci_high"],
            "effect_abs": zres["effect_abs"],
            "z": zres["z"],
            "z_p_value": zres["p_value"],
            "accept_fair_H0": zres["accept_fair"],
            "tost_delta": tost["delta"],
            "tost_equivalent": tost["equivalent"],
            "tost_p_lower": tost["p_lower"],
            "tost_p_upper": tost["p_upper"],
            "frac_frames_accept_z": per_frame["frac_accept_z_H0"],
            "frac_frames_tost_ok": per_frame["frac_tost_equivalent"],
            "frac_blocks_accept_z": blocks["frac_accept_z_H0"],
            "frac_blocks_tost_ok": blocks["frac_tost_equivalent"],
            "autocorr_lag1": ac1["r"],
            "runs_z": runs["z"],
            "runs_p_value": runs["p_value"],
            "runs_reject_independence": runs["reject_independence_H0"],
            "n_uint32": (
                product["widths"]["32"]["n_integers"] if product and "32" in product["widths"] else 0
            ),
            "n_uint64": (
                product["widths"]["64"]["n_integers"] if product and "64" in product["widths"] else 0
            ),
        },
    }

    if save_outputs:
        out_dir = Path(cfg.get("output", {}).get("dir", "outputs"))
        out_dir.mkdir(parents=True, exist_ok=True)
        result["output_dir"] = out_dir
        result["figure_paths"] = {}

        if cfg.get("output", {}).get("save_mask", True):
            np.save(out_dir / "valid_mask.npy", valid_mask)
            np.save(out_dir / "mu_calibration.npy", mask_info["mu"])
            np.save(out_dir / "sigma_calibration.npy", mask_info["sigma"])

        if cfg.get("output", {}).get("save_bits", True):
            np.save(out_dir / "raw_bits.npy", raw_bits)
            np.save(out_dir / "conditioned_bits.npy", conditioned)

        pd.DataFrame(per_frame["frames"]).drop(
            columns=[], errors="ignore"
        ).to_csv(out_dir / "per_frame_fairness.csv", index=False)
        pd.DataFrame(blocks["blocks"]).to_csv(out_dir / "block_fairness.csv", index=False)

        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": _json_safe(result["summary"]),
                    "split": _json_safe(result["split"]),
                    "source": _json_safe(
                        {k: v for k, v in source_meta.items() if k not in ("dead_coords", "hot_coords", "paths")}
                    ),
                    "mask": _json_safe(
                        {
                            k: mask_info[k]
                            for k in (
                                "n_total",
                                "n_invalid",
                                "n_valid",
                                "pct_masked",
                                "n_stuck_low",
                                "n_stuck_high",
                                "n_hot",
                                "n_low_var",
                                "mu_median",
                                "mu_mad",
                                "hot_threshold",
                            )
                        }
                    ),
                    "von_neumann": _json_safe(vn_meta),
                    "entropy": _json_safe(stats_bundle["entropy"]),
                    "z_test": _json_safe(stats_bundle["z_test"]),
                    "tost": _json_safe(stats_bundle["tost"]),
                    "per_frame_summary": _json_safe(
                        {k: per_frame[k] for k in per_frame if k != "conditioned_chunks" and k != "frames"}
                    ),
                    "blocks_summary": _json_safe(
                        {k: blocks[k] for k in blocks if k != "blocks"}
                    ),
                    "independence": _json_safe(independence),
                    "product": _json_safe(
                        {
                            "sample_preview": product["sample_preview"],
                            "widths": {
                                w: {kk: vv for kk, vv in info.items() if kk != "integers"}
                                for w, info in product["widths"].items()
                            },
                        }
                        if product
                        else None
                    ),
                },
                f,
                indent=2,
            )

        pd.DataFrame(stats_bundle["welch_intensity"]["tests"]).to_csv(
            out_dir / "welch_intensity.csv", index=False
        )
        pd.DataFrame(stats_bundle["welch_intensity_detrended"]["tests"]).to_csv(
            out_dir / "welch_intensity_detrended.csv", index=False
        )
        pd.DataFrame(stats_bundle["welch_bit_rate"]["tests"]).to_csv(
            out_dir / "welch_bit_rate.csv", index=False
        )

        if product:
            for w, info in product["widths"].items():
                np.save(out_dir / f"random_uint{w}.npy", info["integers"])
                preview = info["integers"][:5000]
                pd.DataFrame({f"uint{w}": preview}).to_csv(
                    out_dir / f"random_uint{w}_preview.csv", index=False
                )

        if cfg.get("output", {}).get("save_figures", True):
            result["figure_paths"] = save_all_figures(result, out_dir, alpha=alpha)

    return result


def print_summary(result: dict[str, Any]) -> None:
    s = result["summary"]
    print("=== TRNG pipeline summary ===")
    print(f"Split: cal={s['n_calibration']}  gen={s['n_generation']}  ({result['split']['mode']})")
    print(f"Máscara: {s['pct_masked']:.3f}% pixels excluídos")
    print(f"Bits brutos: {s['n_raw_bits']}  |  após Von Neumann: {s['n_conditioned_bits']}  "
          f"(yield={s['von_neumann_yield']:.3f})")
    print(f"Entropia H={s['H']:.6f}  p={s['p']:.6f}  "
          f"IC95%=[{s['p_ci_low']:.6f}, {s['p_ci_high']:.6f}]  "
          f"|p-0.5|={s['effect_abs']:.6g}")
    print(f"Z-test: z={s['z']:.4f}  p={s['z_p_value']:.4g}  "
          f"{'aceita H0 (justo)' if s['accept_fair_H0'] else 'rejeita H0 (viesado)'}")
    print(f"TOST (delta={s['tost_delta']}): "
          f"{'equivalente (pratico)' if s['tost_equivalent'] else 'NAO equivalente'}  "
          f"p_L={s['tost_p_lower']:.4g}  p_U={s['tost_p_upper']:.4g}")
    print(f"Por frame: Z aceita em {100*s['frac_frames_accept_z']:.1f}%  |  "
          f"TOST ok em {100*s['frac_frames_tost_ok']:.1f}%")
    print(f"Por bloco: Z aceita em {100*s['frac_blocks_accept_z']:.1f}%  |  "
          f"TOST ok em {100*s['frac_blocks_tost_ok']:.1f}%")
    print(f"Independência: autocorr(lag1)={s['autocorr_lag1']:.4g}  |  "
          f"runs z={s['runs_z']:.3f} p={s['runs_p_value']:.3g}  "
          f"{'(rejeita indep.)' if s['runs_reject_independence'] else '(nao rejeita indep.)'}")
    print(f"Produto: {s['n_uint32']} uint32  |  {s['n_uint64']} uint64")
