"""Visualización de alta resolución (300 DPI) para la comparación SLR/GOR2/GOR1."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib

matplotlib.use("Agg")  # backend sin interfaz: apto para servidores y CI

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402

from cervical_stats.orthogonal_regression import METHODS, RegressionResult  # noqa: E402

PathLike = Union[str, Path]

METHOD_STYLES: Dict[str, Dict[str, object]] = {
    "SLR": {"color": "#1f77b4", "linestyle": "--", "linewidth": 2.0},
    "GOR2": {"color": "#d62728", "linestyle": "-.", "linewidth": 2.0},
    "GOR1": {"color": "#2ca02c", "linestyle": "-", "linewidth": 2.4},
}


def plot_regression_comparison(
    x: ArrayLike,
    y: ArrayLike,
    results: Dict[str, RegressionResult],
    true_slope: Optional[float] = None,
    true_intercept: Optional[float] = None,
    x_label: str = "Área nuclear manual X (µm²)",
    y_label: str = "Área nuclear segmentada Y (µm²)",
    title: Optional[str] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica datos observados, recta verdadera (opcional) y rectas ajustadas.

    Args:
        x, y: Datos observados.
        results: Salida de :func:`fit_all`.
        true_slope, true_intercept: Recta verdadera (solo datos sintéticos).
        save_path: Si se indica, guarda la figura (PNG/PDF) con ``dpi``.
        lang: Idioma de las etiquetas (``"es"`` o ``"en"``).

    Returns:
        La figura de matplotlib (el llamador decide si cerrarla).
    """
    is_en = lang == "en"
    obs_lbl = f"Observations (n={np.asarray(x).size})" if is_en else f"Observaciones (n={np.asarray(x).size})"
    true_prefix = "True" if is_en else "Verdadera"
    default_title_no_eta = "Regression comparison" if is_en else "Comparación de regresiones"

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pad = 0.05 * (x_arr.max() - x_arr.min())
    grid = np.linspace(x_arr.min() - pad, x_arr.max() + pad, 200)

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.scatter(x_arr, y_arr, s=22, alpha=0.6, color="0.35", edgecolor="white", linewidth=0.4,
               label=obs_lbl, zorder=2)
    if true_slope is not None and true_intercept is not None:
        ax.plot(grid, true_intercept + true_slope * grid, color="black", linewidth=1.6, linestyle=":",
                label=f"{true_prefix}: y = {true_intercept:.2f} + {true_slope:.3f}x", zorder=3)
    for name in METHODS:
        if name not in results:
            continue
        r = results[name]
        ax.plot(grid, r.predict(grid), label=f"{name}: y = {r.intercept:.2f} + {r.slope:.3f}x",
                zorder=4, **METHOD_STYLES[name])  # type: ignore[arg-type]
    eta = next((r.eta for r in results.values() if r.eta is not None), None)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title or (f"SLR vs GOR2 vs GOR1 (η = {eta:g})" if eta is not None else default_title_no_eta))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_eta_sensitivity(
    sensitivity: pd.DataFrame,
    true_slope: Optional[float] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica pendiente y RMSE de cada método en función de ``eta``.

    Args:
        sensitivity: Salida de :func:`cervical_stats.metrics.eta_sensitivity`.
        lang: Idioma de las etiquetas (``"es"`` o ``"en"``).
    """
    is_en = lang == "en"
    df = sensitivity.reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in METHODS:
        sub = df[df["method"] == name].sort_values("eta")
        style = {k: v for k, v in METHOD_STYLES[name].items() if k != "linestyle"}
        axes[0].plot(sub["eta"], sub["slope"], marker="o", label=name, **style)  # type: ignore[arg-type]
        axes[1].plot(sub["eta"], sub["RMSE"], marker="o", label=name, **style)  # type: ignore[arg-type]
    if true_slope is not None:
        axes[0].axhline(true_slope, color="black", linestyle=":", label="True slope" if is_en else "Pendiente verdadera")
    ylabs = ("Estimated slope", "RMSE on observed X (µm²)") if is_en else ("Pendiente estimada", "RMSE sobre X observado (µm²)")
    xlab = "η = σ²_y / σ²_x (assumed)" if is_en else "η = σ²_y / σ²_x (supuesto)"
    for ax, ylab in zip(axes, ylabs):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df["eta"].unique()))
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Sensitivity analysis to η" if is_en else "Análisis de sensibilidad a η")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig
