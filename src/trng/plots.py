"""Figures: heatmaps, Welch p-values, bit balance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_heatmap(
    data: np.ndarray,
    title: str,
    *,
    out_path: Path | None = None,
    cmap: str = "viridis",
    mask: np.ndarray | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    plot_data = data.astype(np.float64).copy()
    if mask is not None:
        plot_data = np.where(mask, plot_data, np.nan)
    sns.heatmap(plot_data, ax=ax, cmap=cmap, cbar=True)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_mask(valid_mask: np.ndarray, *, out_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(valid_mask.astype(float), ax=ax, cmap="gray", cbar=True, vmin=0, vmax=1)
    ax.set_title("Máscara de validade (1=válido, 0=excluído)")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_welch_table(
    welch_result: dict[str, Any],
    title: str,
    *,
    alpha: float = 0.05,
    out_path: Path | None = None,
) -> plt.Figure:
    rows = welch_result["tests"]
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axis("off")
    cols = ["pair", "mean_diff", "cohens_d", "t", "p_value"]
    display = df[cols].copy()
    display["mean_diff"] = display["mean_diff"].map(lambda x: f"{x:.4g}")
    display["cohens_d"] = display["cohens_d"].map(lambda x: f"{x:.3f}")
    display["t"] = display["t"].map(lambda x: f"{x:.3f}")
    display["sig"] = display["p_value"].map(lambda p: "*" if p < alpha else "")
    display["p_value"] = display["p_value"].map(lambda x: f"{x:.3g}")
    display = display.rename(
        columns={
            "pair": "Par",
            "mean_diff": "Δμ",
            "cohens_d": "d",
            "t": "t",
            "p_value": "p",
            "sig": f"α={alpha}",
        }
    )
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.3)
    ax.set_title(title, pad=20)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_quadrant_pvalues_overlay(
    mean_map: np.ndarray,
    welch_result: dict[str, Any],
    title: str,
    *,
    valid_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    out_path: Path | None = None,
) -> plt.Figure:
    """Heatmap of spatial map with quadrant means and pairwise p/d annotated."""
    fig, ax = plt.subplots(figsize=(8, 7))
    data = mean_map.astype(np.float64).copy()
    if valid_mask is not None:
        data = np.where(valid_mask, data, np.nan)
    sns.heatmap(data, ax=ax, cmap="magma", cbar=True)
    h, w = data.shape
    mh, mw = h // 2, w // 2
    centers = {
        "NW": (mw / 2, mh / 2),
        "NE": (mw + (w - mw) / 2, mh / 2),
        "SW": (mw / 2, mh + (h - mh) / 2),
        "SE": (mw + (w - mw) / 2, mh + (h - mh) / 2),
    }
    qmeans = welch_result.get("quadrant_means", {})
    for name, (cx, cy) in centers.items():
        m = qmeans.get(name, float("nan"))
        ax.text(
            cx,
            cy,
            f"{name}\nμ={m:.3g}",
            color="white",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.axhline(mh, color="cyan", lw=0.8, ls="--")
    ax.axvline(mw, color="cyan", lw=0.8, ls="--")

    lines = []
    for t in welch_result.get("tests", []):
        mark = "*" if t["p_value"] < alpha else ""
        d = t.get("cohens_d", float("nan"))
        lines.append(f"{t['pair']}: p={t['p_value']:.3g}{mark} d={d:.2f}")
    text = "Welch (pares)\n" + "\n".join(lines)
    ax.text(
        1.02,
        0.5,
        text,
        transform=ax.transAxes,
        fontsize=8,
        va="center",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9),
    )
    ax.set_title(title)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_bit_balance(
    p_hat: float,
    n: int,
    *,
    H: float | None = None,
    z: float | None = None,
    accept_fair: bool | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    tost_equivalent: bool | None = None,
    tost_delta: float | None = None,
    out_path: Path | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.bar(["0", "1"], [1.0 - p_hat, p_hat], color=["#4C72B0", "#DD8452"])
    ax.axhline(0.5, color="gray", ls="--", label="p=0.5")
    if ci_low is not None and ci_high is not None:
        ax.errorbar(
            [1],
            [p_hat],
            yerr=[[p_hat - ci_low], [ci_high - p_hat]],
            fmt="none",
            ecolor="black",
            capsize=6,
            label="IC 95%",
        )
    if tost_delta is not None:
        ax.axhspan(0.5 - tost_delta, 0.5 + tost_delta, color="green", alpha=0.12, label=f"TOST ±{tost_delta}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Frequência relativa")
    title = f"Balanço de bits (n={n})"
    if H is not None:
        title += f"\nH={H:.6f}"
    if z is not None:
        title += f"  z={z:.3f}"
    if accept_fair is not None:
        title += "  |  Z:H0 aceita" if accept_fair else "  |  Z:H0 rejeitada"
    if tost_equivalent is not None:
        title += "  |  TOST ok" if tost_equivalent else "  |  TOST falhou"
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_frame_fairness(frame_df: pd.DataFrame, *, out_path: Path | None = None) -> plt.Figure:
    """p̂, z and accept markers across generation frames."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    x = frame_df["frame"].to_numpy()

    axes[0].plot(x, frame_df["p"], marker="o", ms=3, lw=1)
    axes[0].axhline(0.5, color="gray", ls="--")
    axes[0].set_ylabel("p̂ (por frame)")
    axes[0].set_title("Justiça ao longo das imagens (Von Neumann por frame)")

    axes[1].plot(x, frame_df["H"], marker="o", ms=3, lw=1, color="#DD8452")
    axes[1].axhline(1.0, color="gray", ls="--")
    axes[1].set_ylabel("H")

    colors = ["#2ca02c" if a else "#d62728" for a in frame_df["accept_fair_H0"]]
    axes[2].scatter(x, frame_df["z"], c=colors, s=18, zorder=3)
    axes[2].axhline(1.96, color="red", ls="--", lw=0.8, label="±1.96")
    axes[2].axhline(-1.96, color="red", ls="--", lw=0.8)
    axes[2].axhline(0, color="gray", ls=":", lw=0.8)
    axes[2].set_ylabel("z")
    axes[2].set_xlabel("Índice do frame de geração")
    axes[2].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_block_fairness(block_df: pd.DataFrame, *, block_size: int, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = block_df["block"].to_numpy()
    axes[0].plot(x, block_df["p"], marker=".", lw=1)
    axes[0].axhline(0.5, color="gray", ls="--")
    axes[0].set_ylabel("p̂")
    axes[0].set_title(f"Z/TOST por bloco (n={block_size:,} bits/bloco)".replace(",", "."))

    colors = ["#2ca02c" if a else "#d62728" for a in block_df["accept_fair_H0"]]
    axes[1].scatter(x, block_df["z"], c=colors, s=16)
    axes[1].axhline(1.96, color="red", ls="--", lw=0.8)
    axes[1].axhline(-1.96, color="red", ls="--", lw=0.8)
    axes[1].set_ylabel("z")
    axes[1].set_xlabel("Bloco")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_autocorrelation(ac_dict: dict[str, Any], *, out_path: Path | None = None) -> plt.Figure:
    lags, rs = [], []
    for key, val in sorted(ac_dict.items(), key=lambda kv: kv[1]["lag"]):
        lags.append(val["lag"])
        rs.append(val["r"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(l) for l in lags], rs, color="#4C72B0")
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Correlação de Pearson")
    ax.set_title("Autocorrelação do fluxo de bits condicionados")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def plot_integer_histogram(
    integers: np.ndarray,
    width: int,
    *,
    out_path: Path | None = None,
) -> plt.Figure:
    max_val = (1 << width) - 1
    norm = integers.astype(np.float64) / max_val
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(norm, bins=50, color="#55A868", edgecolor="white", linewidth=0.3)
    ax.axhline(len(norm) / 50.0, color="gray", ls="--", label="esperado (uniforme)")
    ax.set_xlabel(f"uint{width} normalizado em [0, 1]")
    ax.set_ylabel("Contagem")
    ax.set_title(f"Produto do gerador — histograma uint{width} (n={len(norm):,})".replace(",", "."))
    ax.legend(fontsize=8)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig


def save_all_figures(
    result: dict[str, Any],
    output_dir: str | Path,
    *,
    alpha: float = 0.05,
) -> dict[str, Path]:
    """Write standard figure set from pipeline result dict."""
    out = _ensure_dir(Path(output_dir))
    paths: dict[str, Path] = {}
    mask_info = result["mask_info"]
    stats = result["stats"]

    p = out / "heatmap_mu_calibration.png"
    plot_heatmap(mask_info["mu"], "Média temporal (calibração)", out_path=p)
    plt.close("all")
    paths["mu"] = p

    p = out / "heatmap_sigma_calibration.png"
    plot_heatmap(mask_info["sigma"], "Desvio temporal (calibração)", out_path=p, cmap="plasma")
    plt.close("all")
    paths["sigma"] = p

    p = out / "mask_valid.png"
    plot_mask(result["valid_mask"], out_path=p)
    plt.close("all")
    paths["mask"] = p

    p = out / "welch_intensity_overlay.png"
    plot_quadrant_pvalues_overlay(
        stats["generation_mean"],
        stats["welch_intensity"],
        "Homogeneidade espacial — intensidade (geração)",
        valid_mask=result["valid_mask"],
        alpha=alpha,
        out_path=p,
    )
    plt.close("all")
    paths["welch_intensity"] = p

    p = out / "welch_intensity_detrended_overlay.png"
    plot_quadrant_pvalues_overlay(
        stats["generation_mean_detrended"],
        stats["welch_intensity_detrended"],
        "Homogeneidade — intensidade após remover μ calibração",
        valid_mask=result["valid_mask"],
        alpha=alpha,
        out_path=p,
    )
    plt.close("all")
    paths["welch_intensity_detrended"] = p

    p = out / "welch_bit_rate_overlay.png"
    plot_quadrant_pvalues_overlay(
        result["bits_meta"]["bit_rate_map"],
        stats["welch_bit_rate"],
        "Homogeneidade espacial — taxa de bit 1",
        valid_mask=result["valid_mask"],
        alpha=alpha,
        out_path=p,
    )
    plt.close("all")
    paths["welch_bit_rate"] = p

    p = out / "welch_intensity_table.png"
    plot_welch_table(stats["welch_intensity"], "Welch — intensidade RAW", alpha=alpha, out_path=p)
    plt.close("all")
    paths["welch_intensity_table"] = p

    p = out / "welch_intensity_detrended_table.png"
    plot_welch_table(
        stats["welch_intensity_detrended"],
        "Welch — intensidade detrended (μ_gen − μ_cal)",
        alpha=alpha,
        out_path=p,
    )
    plt.close("all")
    paths["welch_intensity_detrended_table"] = p

    p = out / "welch_bit_rate_table.png"
    plot_welch_table(stats["welch_bit_rate"], "Welch — taxa de bit 1", alpha=alpha, out_path=p)
    plt.close("all")
    paths["welch_bit_rate_table"] = p

    ent = stats["entropy"]
    zres = stats["z_test"]
    tost = stats["tost"]
    p = out / "bit_balance.png"
    plot_bit_balance(
        ent["p"],
        ent["n"],
        H=ent["H"],
        z=zres["z"],
        accept_fair=zres["accept_fair"],
        ci_low=zres.get("ci_low"),
        ci_high=zres.get("ci_high"),
        tost_equivalent=tost.get("equivalent"),
        tost_delta=tost.get("delta"),
        out_path=p,
    )
    plt.close("all")
    paths["bit_balance"] = p

    # Extended analyses
    if "per_frame" in result and result["per_frame"].get("frames"):
        df = pd.DataFrame(result["per_frame"]["frames"])
        p = out / "frame_fairness.png"
        plot_frame_fairness(df, out_path=p)
        plt.close("all")
        paths["frame_fairness"] = p

    if "blocks" in result and result["blocks"].get("blocks"):
        df = pd.DataFrame(result["blocks"]["blocks"])
        p = out / "block_fairness.png"
        plot_block_fairness(df, block_size=int(result["blocks"]["block_size"]), out_path=p)
        plt.close("all")
        paths["block_fairness"] = p

    if "independence" in result:
        p = out / "autocorrelation.png"
        plot_autocorrelation(result["independence"]["autocorrelation"], out_path=p)
        plt.close("all")
        paths["autocorrelation"] = p

    if "product" in result:
        for w, info in result["product"].get("widths", {}).items():
            ints = info.get("integers")
            if ints is not None and len(ints) > 0:
                p = out / f"product_uint{w}_hist.png"
                plot_integer_histogram(ints, int(w), out_path=p)
                plt.close("all")
                paths[f"product_uint{w}"] = p

    return paths
