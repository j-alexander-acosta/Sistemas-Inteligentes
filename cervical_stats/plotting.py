"""Visualización de alta resolución (300 DPI) para SLR/GOR2/GOR1 y comparación con SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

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
    "SHAP": {"color": "#7c3aed", "linestyle": "-", "linewidth": 2.3},
    "RF": {"color": "#ea580c", "linestyle": ":", "linewidth": 2.6},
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
    """Grafica datos observados, recta verdadera (opcional) y rectas ajustadas."""
    is_en = lang == "en"
    obs_lbl = f"Observations (n={np.asarray(x).size})" if is_en else f"Observaciones (n={np.asarray(x).size})"
    true_prefix = "True" if is_en else "Verdadera"
    default_title_no_eta = "Regression comparison" if is_en else "Comparación de regresiones"

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pad = 0.05 * (x_arr.max() - x_arr.min())
    grid = np.linspace(x_arr.min() - pad, x_arr.max() + pad, 200)

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.scatter(
        x_arr, y_arr, s=22, alpha=0.6, color="0.35", edgecolor="white", linewidth=0.4, label=obs_lbl, zorder=2
    )
    if true_slope is not None and true_intercept is not None:
        ax.plot(
            grid,
            true_intercept + true_slope * grid,
            color="black",
            linewidth=1.6,
            linestyle=":",
            label=f"{true_prefix}: y = {true_intercept:.2f} + {true_slope:.3f}x",
            zorder=3,
        )
    for name in METHODS:
        if name not in results:
            continue
        r = results[name]
        ax.plot(
            grid,
            r.predict(grid),
            label=f"{name}: y = {r.intercept:.2f} + {r.slope:.3f}x",
            zorder=4,
            **METHOD_STYLES[name],  # type: ignore[arg-type]
        )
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
    """Grafica pendiente y RMSE de cada método en función de ``eta``."""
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


def plot_regression_with_shap(
    x: ArrayLike,
    y: ArrayLike,
    linear_results: Dict[str, RegressionResult],
    shap_result: object,
    rf_result: Optional[object] = None,
    x_label: str = "Age (X)",
    y_label: str = "Num of pregnancies (Y)",
    title: Optional[str] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica SLR, GOR2, GOR1, SHAP (GBRT) y Random Forest (RF) + perfiles de atribución SHAP."""
    is_en = lang == "en"
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pad = 0.04 * (x_arr.max() - x_arr.min())
    grid = np.linspace(x_arr.min() - pad, x_arr.max() + pad, 240)
    x_mean = float(x_arr.mean())

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5))

    # Panel A: Ajuste en espacio original (X, Y)
    ax = axes[0]
    obs_lbl = f"Observations (n={x_arr.size})" if is_en else f"Observaciones (n={x_arr.size})"
    ax.scatter(
        x_arr, y_arr, s=20, alpha=0.42, color="0.40", edgecolor="white", linewidth=0.35, label=obs_lbl, zorder=2
    )
    for name in METHODS:
        if name not in linear_results:
            continue
        r = linear_results[name]
        ax.plot(
            grid,
            r.predict(grid),
            label=f"{name}: y = {r.intercept:.2f} + {r.slope:.3f}x",
            zorder=4,
            **METHOD_STYLES[name],  # type: ignore[arg-type]
        )

    y_shap_grid = shap_result.predict(grid)  # type: ignore[attr-defined]
    eff_s = getattr(shap_result, "effective_slope", float("nan"))
    shap_lbl = (
        f"SHAP (GBRT): eff. slope={eff_s:.3f}" if is_en else f"SHAP (GBRT): pend. ef.={eff_s:.3f}"
    )
    ax.plot(grid, y_shap_grid, label=shap_lbl, zorder=5, **METHOD_STYLES["SHAP"])  # type: ignore[arg-type]

    if rf_result is not None:
        y_rf_grid = rf_result.predict(grid)  # type: ignore[attr-defined]
        eff_rf = getattr(rf_result, "effective_slope", float("nan"))
        rf_lbl = (
            f"Random Forest (RF): eff. slope={eff_rf:.3f}"
            if is_en
            else f"Random Forest (RF): pend. ef.={eff_rf:.3f}"
        )
        ax.plot(grid, y_rf_grid, label=rf_lbl, zorder=6, **METHOD_STYLES["RF"])  # type: ignore[arg-type]

    eta = next((r.eta for r in linear_results.values() if r.eta is not None), None)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    else:
        eta_txt = f" (η = {eta:g})" if eta is not None else ""
        models_txt = "SLR vs GOR2 vs GOR1 vs SHAP vs RF" if rf_result is not None else "SLR vs GOR2 vs GOR1 vs SHAP"
        ax.set_title(f"(A) {models_txt}{eta_txt}" if is_en else f"(A) Ajuste: {models_txt}{eta_txt}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel B: Curvas de atribución SHAP phi_X(x)
    ax_s = axes[1]
    ax_s.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    for name in METHODS:
        if name not in linear_results:
            continue
        r = linear_results[name]
        phi_lin = r.slope * (grid - x_mean)
        mean_abs = float(np.mean(np.abs(r.slope * (x_arr - x_mean))))
        ax_s.plot(
            grid,
            phi_lin,
            label=f"{name} LinearSHAP (mean|φ|={mean_abs:.3f})",
            zorder=4,
            **METHOD_STYLES[name],  # type: ignore[arg-type]
        )

    phi_shap_grid = shap_result.shap_values(grid)  # type: ignore[attr-defined]
    phi_shap_obs = shap_result.shap_values(x_arr)  # type: ignore[attr-defined]
    mean_abs_shap = float(np.mean(np.abs(phi_shap_obs)))
    ax_s.plot(
        grid,
        phi_shap_grid,
        label=f"SHAP (GBRT) TreeSHAP (mean|φ|={mean_abs_shap:.3f})",
        zorder=5,
        **METHOD_STYLES["SHAP"],  # type: ignore[arg-type]
    )

    if rf_result is not None:
        phi_rf_grid = rf_result.shap_values(grid)  # type: ignore[attr-defined]
        phi_rf_obs = rf_result.shap_values(x_arr)  # type: ignore[attr-defined]
        mean_abs_rf = float(np.mean(np.abs(phi_rf_obs)))
        ax_s.plot(
            grid,
            phi_rf_grid,
            label=f"Random Forest TreeSHAP (mean|φ|={mean_abs_rf:.3f})",
            zorder=6,
            **METHOD_STYLES["RF"],  # type: ignore[arg-type]
        )

    ax_s.set_xlabel(x_label)
    ax_s.set_ylabel(
        f"SHAP attribution φ(x) on {y_label}" if is_en else f"Atribución SHAP φ(x) sobre {y_label}"
    )
    ax_s.set_title(
        "(B) Exact SHAP Attribution Profile φ(x)"
        if is_en
        else "(B) Perfil de Atribución SHAP Exacta φ(x)"
    )
    ax_s.grid(alpha=0.3)
    ax_s.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_global_shap_attribution(
    ranking: pd.DataFrame,
    selected_pair: Tuple[str, str] = ("Age", "Num of pregnancies"),
    top_n: int = 12,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfico lado a lado (estilo Figura 8): TreeSHAP (GBDT) vs Importancia Gini (Random Forest)."""
    is_en = lang == "en"
    has_rf = "rf_gini_importance" in ranking.columns
    sel_set = set(selected_pair)

    if has_rf:
        fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))
        ax_l, ax_r = axes[0], axes[1]
    else:
        fig, ax_l = plt.subplots(figsize=(8.4, 5.2))
        ax_r = None

    # Panel A: TreeSHAP (GBDT)
    sub_s = ranking.head(top_n).iloc[::-1]
    colors_s = ["#2563eb" if f in sel_set else "#dc2626" for f in sub_s["feature"]]
    bars_s = ax_l.barh(
        sub_s["feature"], sub_s["mean_abs_shap"], color=colors_s, alpha=0.88, edgecolor="#1e293b", linewidth=0.5
    )
    max_s = float(sub_s["mean_abs_shap"].max()) if len(sub_s) else 1.0
    for bar, pct in zip(bars_s, sub_s["share_pct"]):
        w = bar.get_width()
        ax_l.text(w + max_s * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{w:.3f} ({pct:.1f}%)", va="center", fontsize=7.8)
    ax_l.set_xlabel("Mean |SHAP| Impact (log-odds)" if is_en else "Impacto Medio |SHAP| en Predicción (log-odds)")
    ax_l.set_ylabel("Clinical Risk Factors (UCI)" if is_en else "Factores de Riesgo Clínicos (UCI)")
    ax_l.set_title(
        "(A) Post-Hoc TreeSHAP Explainability (GBDT)"
        if is_en
        else "(A) Explicabilidad Post-Hoc TreeSHAP (GBDT)"
    )
    ax_l.set_xlim(0.0, max_s * 1.34)
    ax_l.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Random Forest Gini
    if ax_r is not None:
        sub_rf = ranking.sort_values("rf_gini_importance", ascending=False).head(top_n).iloc[::-1]
        colors_rf = ["#2563eb" if f in sel_set else "#ea580c" for f in sub_rf["feature"]]
        bars_rf = ax_r.barh(
            sub_rf["feature"], sub_rf["rf_gini_importance"], color=colors_rf, alpha=0.88, edgecolor="#1e293b", linewidth=0.5
        )
        max_rf = float(sub_rf["rf_gini_importance"].max()) if len(sub_rf) else 1.0
        for bar in bars_rf:
            w = bar.get_width()
            ax_r.text(w + max_rf * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{w:.3f}", va="center", fontsize=7.8)
        ax_r.set_xlabel("Relative Feature Importance (Gini)" if is_en else "Importancia Relativa de la Característica (Gini)")
        ax_r.set_title(
            "(B) Random Forest Feature Importance (Mean Gini Decrease)"
            if is_en
            else "(B) Importancia Relativa Random Forest (Impureza de Gini)"
        )
        ax_r.set_xlim(0.0, max_rf * 1.24)
        ax_r.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Global Risk Factor Attribution — Selected Pair in Blue ({selected_pair[0]} vs {selected_pair[1]})"
        if is_en
        else f"Atribución Global de Factores de Riesgo — Par Seleccionado en Azul ({selected_pair[0]} vs {selected_pair[1]})",
        fontsize=11.5,
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_eta_sensitivity_with_shap(
    sensitivity: pd.DataFrame,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica pendiente (o efectiva), RMSE en muestra y CV RMSE vs ``eta`` para los 5 modelos."""
    is_en = lang == "en"
    df = sensitivity.reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    for name in ("SLR", "GOR2", "GOR1", "SHAP", "RF"):
        sub = df[df["method"] == name].sort_values("eta")
        if sub.empty:
            continue
        style = {k: v for k, v in METHOD_STYLES[name].items() if k != "linestyle"}
        ls = "--" if name in {"SLR", "SHAP"} else (":" if name == "RF" else "-")
        axes[0].plot(sub["eta"], sub["slope"], marker="o", linestyle=ls, label=name, **style)  # type: ignore[arg-type]
        axes[1].plot(sub["eta"], sub["RMSE"], marker="o", linestyle=ls, label=name, **style)  # type: ignore[arg-type]
        if "CV_RMSE" in sub.columns:
            axes[2].plot(sub["eta"], sub["CV_RMSE"], marker="s", linestyle=ls, label=name, **style)  # type: ignore[arg-type]

    ylabs = (
        ("Slope / Effective Slope", "In-Sample RMSE", "5-Fold CV RMSE")
        if is_en
        else ("Pendiente / Pendiente efectiva", "RMSE en muestra", "RMSE Validación Cruzada (5-fold)")
    )
    xlab = "η = σ²_y / σ²_x (assumed)" if is_en else "η = σ²_y / σ²_x (supuesto)"
    for ax, ylab in zip(axes, ylabs):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df["eta"].unique()))
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.2)

    fig.suptitle(
        "Sensitivity Analysis to η: SLR vs GOR2 vs GOR1 vs SHAP (GBRT) vs RF"
        if is_en
        else "Análisis de Sensibilidad a η: SLR vs GOR2 vs GOR1 vs SHAP (GBRT) vs Random Forest"
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig
