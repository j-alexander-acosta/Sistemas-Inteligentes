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
    "RF-GOR1": {"color": "#0d9488", "linestyle": "-", "linewidth": 2.6},
    "AI-EIV": {"color": "#db2777", "linestyle": "-", "linewidth": 2.8},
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


def _plot_regression_with_ml(
    x: ArrayLike,
    y: ArrayLike,
    linear_results: Dict[str, RegressionResult],
    ml_result: object,
    ml_key: str,
    ml_display_es: str,
    ml_display_en: str,
    x_label: str,
    y_label: str,
    title: Optional[str],
    save_path: Optional[PathLike],
    dpi: int,
    lang: str,
) -> plt.Figure:
    """Grafica SLR, GOR2, GOR1 y un modelo ML ('SHAP' o 'RF') + perfil de atribución SHAP."""
    is_en = lang == "en"
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pad = 0.04 * (x_arr.max() - x_arr.min())
    grid = np.linspace(x_arr.min() - pad, x_arr.max() + pad, 240)
    x_mean = float(x_arr.mean())
    ml_name = ml_display_en if is_en else ml_display_es

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Panel A: Ajuste en espacio original (X, Y)
    ax = axes[0]
    obs_lbl = f"Observations (n={x_arr.size})" if is_en else f"Observaciones (n={x_arr.size})"
    ax.scatter(
        x_arr, y_arr, s=20, alpha=0.45, color="0.40", edgecolor="white", linewidth=0.35, label=obs_lbl, zorder=2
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

    y_ml_grid = ml_result.predict(grid)  # type: ignore[attr-defined]
    eff_s = getattr(ml_result, "effective_slope", float("nan"))
    ml_lbl = f"{ml_name}: eff. slope={eff_s:.3f}" if is_en else f"{ml_name}: pend. ef.={eff_s:.3f}"
    ax.plot(grid, y_ml_grid, label=ml_lbl, zorder=5, **METHOD_STYLES[ml_key])  # type: ignore[arg-type]

    eta = next((r.eta for r in linear_results.values() if r.eta is not None), None)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    else:
        eta_txt = f" (η = {eta:g})" if eta is not None else ""
        ax.set_title(
            f"(A) SLR vs GOR2 vs GOR1 vs {ml_key}{eta_txt}"
            if is_en
            else f"(A) Ajuste: SLR vs GOR2 vs GOR1 vs {ml_key}{eta_txt}"
        )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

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

    phi_ml_grid = ml_result.shap_values(grid)  # type: ignore[attr-defined]
    phi_ml_obs = ml_result.shap_values(x_arr)  # type: ignore[attr-defined]
    mean_abs_ml = float(np.mean(np.abs(phi_ml_obs)))
    ax_s.plot(
        grid,
        phi_ml_grid,
        label=f"{ml_name} TreeSHAP (mean|φ|={mean_abs_ml:.3f})",
        zorder=5,
        **METHOD_STYLES[ml_key],  # type: ignore[arg-type]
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
    ax_s.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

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
    x_label: str = "Age (X)",
    y_label: str = "Num of pregnancies (Y)",
    title: Optional[str] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica SLR, GOR2, GOR1 y SHAP (GBRT) + perfiles de atribución SHAP."""
    return _plot_regression_with_ml(
        x, y, linear_results, shap_result,
        ml_key="SHAP", ml_display_es="SHAP (GBRT)", ml_display_en="SHAP (GBRT)",
        x_label=x_label, y_label=y_label, title=title, save_path=save_path, dpi=dpi, lang=lang,
    )


def plot_regression_with_rf(
    x: ArrayLike,
    y: ArrayLike,
    linear_results: Dict[str, RegressionResult],
    rf_result: object,
    x_label: str = "Age (X)",
    y_label: str = "Num of pregnancies (Y)",
    title: Optional[str] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica SLR, GOR2, GOR1 y Random Forest (RF) + perfiles de atribución."""
    return _plot_regression_with_ml(
        x, y, linear_results, rf_result,
        ml_key="RF", ml_display_es="Random Forest (RF)", ml_display_en="Random Forest (RF)",
        x_label=x_label, y_label=y_label, title=title, save_path=save_path, dpi=dpi, lang=lang,
    )


def plot_regression_with_rf_gor1(
    x: ArrayLike,
    y: ArrayLike,
    linear_results: Dict[str, RegressionResult],
    rf_result: object,
    rf_gor1_result: object,
    x_label: str = "Age (X)",
    y_label: str = "Num of pregnancies (Y)",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Grafica la aproximación matemática RF-GOR1 frente a GOR1, RF estándar, SLR y GOR2."""
    is_en = lang == "en"
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pad = 0.04 * (x_arr.max() - x_arr.min())
    grid = np.linspace(x_arr.min() - pad, x_arr.max() + pad, 240)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5))

    # Panel A: Curvas ajustadas
    ax = axes[0]
    obs_lbl = f"Observations (n={x_arr.size})" if is_en else f"Observaciones (n={x_arr.size})"
    ax.scatter(
        x_arr, y_arr, s=20, alpha=0.40, color="0.45", edgecolor="white", linewidth=0.35, label=obs_lbl, zorder=2
    )
    for name in ("SLR", "GOR1"):
        if name in linear_results:
            r = linear_results[name]
            ax.plot(
                grid, r.predict(grid), label=f"{name}: y = {r.intercept:.2f} + {r.slope:.3f}x",
                zorder=4, **METHOD_STYLES[name],  # type: ignore[arg-type]
            )
    # Solo dibujar GOR2 si no explota fuera de escala (>3x rango de Y)
    if "GOR2" in linear_results:
        r2 = linear_results["GOR2"]
        y_g2 = r2.predict(grid)
        y_span = max(1.0, float(y_arr.max() - y_arr.min()))
        if float(np.max(np.abs(y_g2 - y_arr.mean()))) < 2.5 * y_span:
            ax.plot(
                grid, y_g2, label=f"GOR2: y = {r2.intercept:.2f} + {r2.slope:.3f}x",
                zorder=3, **METHOD_STYLES["GOR2"],  # type: ignore[arg-type]
            )

    y_rf = rf_result.predict(grid)  # type: ignore[attr-defined]
    y_rf_g1 = rf_gor1_result.predict(grid)  # type: ignore[attr-defined]
    eff_rf = getattr(rf_result, "effective_slope", float("nan"))
    eff_rfg1 = getattr(rf_gor1_result, "effective_slope", float("nan"))
    alpha_val = getattr(rf_gor1_result, "alpha", 0.5)
    eta = getattr(rf_gor1_result, "eta", 1.0)

    ax.plot(
        grid, y_rf,
        label=(f"RF (std): eff. slope={eff_rf:.3f}" if is_en else f"RF (estándar): pend. ef.={eff_rf:.3f}"),
        zorder=5, **METHOD_STYLES["RF"],  # type: ignore[arg-type]
    )
    ax.plot(
        grid, y_rf_g1,
        label=(f"RF-GOR1 (α={alpha_val:.2f}): eff. slope={eff_rfg1:.3f}" if is_en else f"RF-GOR1 (α={alpha_val:.2f}): pend. ef.={eff_rfg1:.3f}"),
        zorder=6, **METHOD_STYLES["RF-GOR1"],  # type: ignore[arg-type]
    )
    if hasattr(rf_gor1_result, "predict_linear"):
        y_rfg1_lin = rf_gor1_result.predict_linear(grid)  # type: ignore[attr-defined]
        eff_c = getattr(rf_gor1_result, "effective_intercept", float("nan"))
        ax.plot(
            grid,
            y_rfg1_lin,
            color="#115e59",
            linestyle=":",
            linewidth=1.9,
            label=f"RF-GOR1 (Y=mx+c): {eff_rfg1:.3f}x {eff_c:+.2f}",
            zorder=7,
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        f"(A) RF Approximation to GOR1 (η = {eta:g}, α = {alpha_val:.2f})"
        if is_en
        else f"(A) Aproximación de RF a GOR1 (η = {eta:g}, α = {alpha_val:.2f})"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel B: Desviación puntual respecto a la recta GOR1: y_hat(x) - y_GOR1(x)
    ax_d = axes[1]
    y_gor1_grid = linear_results["GOR1"].predict(grid)
    y_gor1_obs = linear_results["GOR1"].predict(x_arr)
    ax_d.axhline(0.0, color="#2ca02c", linestyle="-", linewidth=2.0, label="GOR1 (referencia = 0)" if not is_en else "GOR1 (reference = 0)")

    rmse_slr = float(np.sqrt(np.mean((linear_results["SLR"].predict(x_arr) - y_gor1_obs) ** 2)))
    rmse_rf = float(np.sqrt(np.mean((rf_result.predict(x_arr) - y_gor1_obs) ** 2)))  # type: ignore[attr-defined]
    rmse_rfg1 = float(np.sqrt(np.mean((rf_gor1_result.predict(x_arr) - y_gor1_obs) ** 2)))  # type: ignore[attr-defined]

    ax_d.plot(
        grid, linear_results["SLR"].predict(grid) - y_gor1_grid,
        label=f"SLR − GOR1 (RMSE={rmse_slr:.3f})", zorder=3, **METHOD_STYLES["SLR"],  # type: ignore[arg-type]
    )
    ax_d.plot(
        grid, y_rf - y_gor1_grid,
        label=f"RF − GOR1 (RMSE={rmse_rf:.3f})", zorder=4, **METHOD_STYLES["RF"],  # type: ignore[arg-type]
    )
    ax_d.plot(
        grid, y_rf_g1 - y_gor1_grid,
        label=f"RF-GOR1 − GOR1 (RMSE={rmse_rfg1:.3f})", zorder=5, **METHOD_STYLES["RF-GOR1"],  # type: ignore[arg-type]
    )
    ax_d.set_xlabel(x_label)
    ax_d.set_ylabel("ŷ(x) − ŷ_GOR1(x)")
    ax_d.set_title(
        "(B) Pointwise Deviation from GOR1 Line"
        if is_en
        else "(B) Desviación Puntual respecto a la Recta GOR1"
    )
    ax_d.grid(alpha=0.3)
    ax_d.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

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
    """Gráfico de barras horizontales de atribución global TreeSHAP (GBDT, Figura 8A)."""
    is_en = lang == "en"
    sub = ranking.head(top_n).iloc[::-1]
    sel_set = set(selected_pair)
    colors = ["#2563eb" if f in sel_set else "#dc2626" for f in sub["feature"]]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    bars = ax.barh(
        sub["feature"], sub["mean_abs_shap"], color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5
    )
    max_val = float(sub["mean_abs_shap"].max()) if len(sub) else 1.0
    for bar, pct in zip(bars, sub["share_pct"]):
        w = bar.get_width()
        ax.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.3f} ({pct:.1f}%)",
            va="center",
            fontsize=8.0,
        )

    ax.set_xlabel(
        "Mean |SHAP| Impact on Prediction (log-odds)"
        if is_en
        else "Impacto Medio |SHAP| en Predicción (log-odds)"
    )
    ax.set_ylabel("Clinical Risk Factors (UCI Dataset)" if is_en else "Factores de Riesgo Clínicos (Dataset UCI)")
    ax.set_title(
        f"Global TreeSHAP Attribution — Selected Pair in Blue ({selected_pair[0]} vs {selected_pair[1]})"
        if is_en
        else f"Atribución Global TreeSHAP — Par Seleccionado en Azul ({selected_pair[0]} vs {selected_pair[1]})"
    )
    ax.set_xlim(0.0, max_val * 1.32)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_global_rf_importance(
    ranking: pd.DataFrame,
    selected_pair: Tuple[str, str] = ("Age", "Num of pregnancies"),
    top_n: int = 12,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfico de barras horizontales de importancia relativa Gini en Random Forest (Figura 8B)."""
    is_en = lang == "en"
    sub = ranking.sort_values("rf_gini_importance", ascending=False).head(top_n).iloc[::-1]
    sel_set = set(selected_pair)
    colors = ["#2563eb" if f in sel_set else "#ea580c" for f in sub["feature"]]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    bars = ax.barh(
        sub["feature"], sub["rf_gini_importance"], color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5
    )
    max_val = float(sub["rf_gini_importance"].max()) if len(sub) else 1.0
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.3f} ({w * 100:.1f}%)",
            va="center",
            fontsize=8.0,
        )

    ax.set_xlabel(
        "Relative Feature Importance (Mean Gini Impurity Decrease)"
        if is_en
        else "Importancia Relativa de la Característica (Impureza de Gini)"
    )
    ax.set_ylabel("Clinical Risk Factors (UCI Dataset)" if is_en else "Factores de Riesgo Clínicos (Dataset UCI)")
    ax.set_title(
        f"Global Random Forest Importance (Gini) — Selected Pair in Blue ({selected_pair[0]} vs {selected_pair[1]})"
        if is_en
        else f"Importancia Global Random Forest (Gini) — Par Seleccionado en Azul ({selected_pair[0]} vs {selected_pair[1]})"
    )
    ax.set_xlim(0.0, max_val * 1.32)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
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
    """Grafica pendiente (o efectiva), RMSE en muestra y CV RMSE vs ``eta`` para SLR, GOR2, GOR1 y el modelo ML presente."""
    is_en = lang == "en"
    df = sensitivity.reset_index()
    present = [m for m in ("SLR", "GOR2", "GOR1", "AI-EIV", "SHAP", "RF", "RF-GOR1") if m in set(df["method"])]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5))

    for name in present:
        sub = df[df["method"] == name].sort_values("eta")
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
        ax.legend(fontsize=8.5)

    models_title = " vs ".join(present)
    fig.suptitle(
        f"Sensitivity Analysis to η: {models_title}"
        if is_en
        else f"Análisis de Sensibilidad a η: {models_title}"
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_regression_with_ai_eiv(
    x: ArrayLike,
    y: ArrayLike,
    linear_results: Dict[str, RegressionResult],
    ai_result: object,
    true_slope: Optional[float] = None,
    true_intercept: Optional[float] = None,
    outlier_mask: Optional[ArrayLike] = None,
    x_label: str = "X",
    y_label: str = "Y",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Figura 2 paneles (300 DPI): (A) Rectas Y=MX+C (SLR, GOR2, GOR1, AI-EIV) y (B) Convergencia IA."""
    is_en = lang == "en"
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    grid = np.linspace(float(x_arr.min()), float(x_arr.max()), 240)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    ax = axes[0]

    if outlier_mask is not None:
        mask = np.asarray(outlier_mask, dtype=bool)
        ax.scatter(
            x_arr[~mask], y_arr[~mask], s=22, alpha=0.58, color="#64748b", edgecolors="none",
            label=(f"Inliers (n={int((~mask).sum())})" if is_en else f"Datos normales (n={int((~mask).sum())})"),
            zorder=2,
        )
        if mask.any():
            ax.scatter(
                x_arr[mask], y_arr[mask], s=38, alpha=0.90, color="#ef4444", marker="x", linewidths=1.6,
                label=(f"Outliers (n={int(mask.sum())})" if is_en else f"Atípicos / Outliers (n={int(mask.sum())})"),
                zorder=3,
            )
    else:
        ax.scatter(
            x_arr, y_arr, s=22, alpha=0.55, color="#64748b", edgecolors="none",
            label=(f"Observations (n={x_arr.size})" if is_en else f"Observaciones (n={x_arr.size})"),
            zorder=2,
        )

    if true_slope is not None and true_intercept is not None:
        ax.plot(
            grid, true_intercept + true_slope * grid,
            color="#111827", linestyle=":", linewidth=2.2,
            label=(f"True: y = {true_slope:.3f}x {true_intercept:+.2f}" if is_en else f"Verdadera: y = {true_slope:.3f}x {true_intercept:+.2f}"),
            zorder=4,
        )

    y_span = max(1.0, float(np.percentile(y_arr, 95) - np.percentile(y_arr, 5)))
    y_med = float(np.median(y_arr))
    for name in ("SLR", "GOR2", "GOR1"):
        if name in linear_results:
            r = linear_results[name]
            y_pred = r.predict(grid)
            if name == "GOR2" and float(np.max(np.abs(y_pred - y_med))) > 3.0 * y_span:
                continue
            ax.plot(
                grid, y_pred,
                label=f"{name}: y = {r.slope:.3f}x {r.intercept:+.2f}",
                zorder=4, **METHOD_STYLES[name],  # type: ignore[arg-type]
            )

    y_ai = ai_result.predict(grid)  # type: ignore[attr-defined]
    ai_m = float(getattr(ai_result, "slope", float("nan")))
    ai_c = float(getattr(ai_result, "intercept", float("nan")))
    ax.plot(
        grid, y_ai,
        label=f"AI-EIV: y = {ai_m:.3f}x {ai_c:+.2f}",
        zorder=6, **METHOD_STYLES["AI-EIV"],  # type: ignore[arg-type]
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        "(A) Linear Equations Y = MX + C: AI-EIV vs SLR / GOR2 / GOR1"
        if is_en
        else "(A) Ecuaciones Lineales Y = MX + C: AI-EIV vs SLR / GOR2 / GOR1"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92)

    # Panel B: Curva de convergencia de la pérdida Cauchy-EIV del optimizador IA
    ax_c = axes[1]
    hist = list(getattr(ai_result, "loss_history", []))
    opt_name = str(getattr(ai_result, "optimizer", "de_hybrid"))
    if hist:
        steps = np.arange(1, len(hist) + 1)
        ax_c.plot(steps, hist, color="#db2777", linewidth=2.2, label="Cauchy-EIV Loss")
        ax_c.fill_between(steps, hist, min(hist), color="#db2777", alpha=0.10)
        if opt_name == "de_hybrid":
            n_gen = int(getattr(ai_result, "n_generations", 0))
            if 0 < n_gen < len(hist):
                ax_c.axvline(
                    n_gen + 1, color="#334155", linestyle="--", linewidth=1.3,
                    label=("DE → Adam refinement" if is_en else "DE → Refinamiento Adam"),
                )
    ax_c.set_xlabel("Iteration (DE generation / Adam step)" if is_en else "Iteración (Generación DE / Paso Adam)")
    ax_c.set_ylabel("Robust Orthogonal Loss L(M, C)" if is_en else "Pérdida Ortogonal Robusta L(M, C)")
    ax_c.set_title(
        f"(B) AI-EIV Optimizer Convergence ({opt_name})"
        if is_en
        else f"(B) Convergencia del Optimizador IA ({opt_name})"
    )
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_monte_carlo_benchmark(
    summary_df: pd.DataFrame,
    win_df: pd.DataFrame,
    scenario_labels: Optional[Dict[str, str]] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfica comparativa 2 paneles del benchmark Monte Carlo: RMSE_true_line y |M - M_true|."""
    is_en = lang == "en"
    scenarios = list(win_df.index)
    methods = [m for m in ("SLR", "GOR2", "GOR1", "AI-EIV") if m in set(summary_df["method"])]
    x_pos = np.arange(len(scenarios))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    metrics = [
        ("RMSE_true_line_mean", "RMSE_true_line_std", "(A) True-Line Recovery Error (RMSE_true_line)" if is_en else "(A) Error de Recta Verdadera (RMSE_true_line)"),
        ("abs_slope_err_mean", "abs_slope_err_std", "(B) Mean Absolute Slope Error |M − M_true|" if is_en else "(B) Error Absoluto Medio de Pendiente |M − M_true|"),
    ]

    for ax, (col_m, col_s, title) in zip(axes, metrics):
        for i, m_name in enumerate(methods):
            sub = summary_df[summary_df["method"] == m_name].set_index("scenario")
            vals = [float(sub.loc[sc, col_m]) for sc in scenarios]
            errs = [float(sub.loc[sc, col_s]) for sc in scenarios]
            color = str(METHOD_STYLES[m_name]["color"])
            offset = (i - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x_pos + offset, vals, width=width, yerr=errs, capsize=3,
                color=color, alpha=0.88, edgecolor="#1e293b", linewidth=0.5, label=m_name,
            )
        short_labels = [
            (scenario_labels.get(sc, sc) if scenario_labels else sc).replace(" (", "\n(")
            for sc in scenarios
        ]
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_labels, fontsize=8.2)
        ax.set_title(title)
        ax.set_ylabel("Lower is better" if is_en else "Menor es mejor")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "Monte Carlo Multi-Scenario Benchmark: AI-EIV vs SLR / GOR2 / GOR1"
        if is_en
        else "Benchmark Monte Carlo Multi-Escenario: AI-EIV vs SLR / GOR2 / GOR1",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_multivariate_cancer_roc_pr(
    report: object,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Curvas ROC y Precision-Recall de la Ecuación Múltiple vs Random Forest y GBDT."""
    is_en = lang == "en"
    palette = {
        "Ecuación Múltiple (L2)": "#2563eb",
        "Random Forest": "#ea580c",
        "GBDT (SHAP)": "#7c3aed",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    ax_roc, ax_pr = axes

    roc_curves = getattr(report, "roc_curves")
    pr_curves = getattr(report, "pr_curves")
    tbl = getattr(report, "metrics_table")
    pos_rate = float(getattr(report, "positive_rate", 0.064))

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Azar (AUC=0.50)" if not is_en else "Random (AUC=0.50)")
    for m_name, (fpr, tpr) in roc_curves.items():
        auc_v = float(tbl.loc[m_name, "ROC_AUC"])
        ax_roc.plot(fpr, tpr, linewidth=2.2, color=palette.get(m_name, "#0f172a"), label=f"{m_name} (AUC={auc_v:.3f})")
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)" if is_en else "Tasa de Falsos Positivos (1 − Especificidad)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)" if is_en else "Tasa de Verdaderos Positivos (Sensibilidad)")
    ax_roc.set_title("(A) ROC Curve (Test Split)" if is_en else "(A) Curva ROC (Conjunto de Prueba)")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=8.3)

    ax_pr.axhline(pos_rate, linestyle="--", color="#94a3b8", linewidth=1.2, label=(f"Baseline ({pos_rate:.3f})" if is_en else f"Prevalencia ({pos_rate:.3f})"))
    for m_name, (rec, prec) in pr_curves.items():
        pr_v = float(tbl.loc[m_name, "PR_AUC"])
        ax_pr.plot(rec, prec, linewidth=2.2, color=palette.get(m_name, "#0f172a"), label=f"{m_name} (PR-AUC={pr_v:.3f})")
    ax_pr.set_xlabel("Recall (Sensitivity)" if is_en else "Sensibilidad (Recall)")
    ax_pr.set_ylabel("Precision (PPV)" if is_en else "Precisión (VPP)")
    ax_pr.set_title("(B) Precision-Recall Curve (Imbalanced Target)" if is_en else "(B) Curva Precisión-Sensibilidad (Clase Desbalanceada)")
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_multivariate_coefficients(
    coef_df: pd.DataFrame,
    top_n: int = 12,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfico horizontal de los Top-N coeficientes estandarizados β_j de la ecuación múltiple."""
    is_en = lang == "en"
    sub = coef_df.head(int(top_n)).iloc[::-1]
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in sub["coef_std"]]

    fig_h = max(2.6, min(5.4, 0.50 * len(sub) + 1.5))
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    bars = ax.barh(sub["feature"], sub["coef_std"], color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    ax.axvline(0.0, color="#0f172a", linewidth=1.0)
    span = max(0.2, float(sub["coef_std"].abs().max()))
    for bar, or_sd in zip(bars, sub["odds_ratio_1sd"]):
        w = bar.get_width()
        ha = "left" if w >= 0 else "right"
        offset = span * 0.03 if w >= 0 else -span * 0.03
        ax.text(w + offset, bar.get_y() + bar.get_height() / 2.0, f"{w:+.3f} (OR={or_sd:.2f})", va="center", ha=ha, fontsize=8.0)

    ax.set_xlim(-span * 1.42, span * 1.42)
    ax.set_xlabel("Standardized Coefficient β_std (Red = Higher Risk, Blue = Lower Risk)" if is_en else "Coeficiente Estandarizado β_std (Rojo = Mayor Riesgo, Azul = Menor Riesgo)")
    ax.set_title("Top Risk Factors in the Multiple Cancer Prediction Equation" if is_en else "Factores Principales de la Ecuación Múltiple de Predicción de Cáncer")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_cancer_vs_gor_slr(
    comparison: object,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfica 2 paneles (300 DPI): (A) CV ROC-AUC y CV PR-AUC; (B) Brier Score y % fuera de [0,1]."""
    is_en = lang == "en"
    tbl: pd.DataFrame = getattr(comparison, "comparison_table")
    models = list(tbl.index)
    palette = {
        "SLR": "#1f77b4",
        "GOR2": "#d62728",
        "GOR1": "#2ca02c",
        "AI-EIV": "#db2777",
        "Ecuación Múltiple (L2)": "#2563eb",
        "Random Forest": "#ea580c",
        "GBDT (SHAP)": "#7c3aed",
    }
    colors = [palette.get(m, "#475569") for m in models]
    y_pos = np.arange(len(models))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Panel A: CV ROC-AUC (barras) + CV PR-AUC (anotación)
    ax0 = axes[0]
    rocs = tbl["CV_ROC_AUC"].to_numpy(dtype=float)
    prs = tbl["CV_PR_AUC"].to_numpy(dtype=float)
    bars0 = ax0.barh(y_pos, rocs, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    ax0.axvline(0.50, color="#64748b", linestyle="--", linewidth=1.2, label="Azar (0.50)" if not is_en else "Random (0.50)")
    for bar, r_v, pr_v in zip(bars0, rocs, prs):
        ax0.text(
            min(0.98, max(0.02, r_v)) + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"ROC={r_v:.3f} | PR={pr_v:.3f}",
            va="center",
            fontsize=8.0,
        )
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(models, fontsize=8.5)
    ax0.invert_yaxis()
    ax0.set_xlim(0.0, 1.18)
    ax0.set_xlabel("Stratified k-Fold CV ROC-AUC (higher is better)" if is_en else "CV ROC-AUC estratificado (mayor es mejor)")
    ax0.set_title("(A) Out-of-Sample Discrimination vs SLR / GOR2 / GOR1" if is_en else "(A) Discriminación Fuera de Muestra vs SLR / GOR2 / GOR1")
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    ax0.legend(loc="lower right", fontsize=8.0)

    # Panel B: Brier Score + % predicciones inválidas fuera de [0, 1]
    ax1 = axes[1]
    briers = tbl["Brier"].to_numpy(dtype=float)
    outs = tbl["Out_of_01_pct"].to_numpy(dtype=float)
    bars1 = ax1.barh(y_pos, briers, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
    max_b = max(0.25, float(np.nanmax(briers)) * 1.48)
    for bar, b_v, o_v in zip(bars1, briers, outs):
        tag = f"Brier={b_v:.3f} | Out[0,1]={o_v:.1f}%"
        ax1.text(b_v + max_b * 0.02, bar.get_y() + bar.get_height() / 2.0, tag, va="center", fontsize=8.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max_b * 1.25)
    ax1.set_xlabel("Brier Score (lower is better; 0% out of [0,1] required)" if is_en else "Brier Score (menor es mejor; 0 % fuera de [0,1] deseado)")
    ax1.set_title("(B) Probabilistic Calibration & Range Validity" if is_en else "(B) Calibración Probabilística y Validez en [0, 1]")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_cancer_model_trends(
    comparison: object,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
    lang: str = "es",
) -> plt.Figure:
    """Gráfica 2 paneles (300 DPI) con la curva/tendencia de cada uno de los 7 modelos.

    - Panel (A): Tendencia estimada de riesgo P(Y=1 | X) vs variable X (SLR, GOR2, GOR1, AI-EIV,
      Ecuación Múltiple L2, Random Forest y GBDT) junto a la prevalencia real observada por tramos.
    - Panel (B): Curva de ganancia acumulada fuera de muestra (OOF): % de casos reales de cáncer
      detectados al ordenar a las pacientes por riesgo predicho de cada modelo.
    """
    is_en = lang == "en"
    grid_x = np.asarray(getattr(comparison, "trend_x_grid"), dtype=float)
    trend_curves: Dict[str, np.ndarray] = getattr(comparison, "trend_curves")
    emp_x, emp_y = getattr(comparison, "empirical_bins")
    gains_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = getattr(comparison, "gains_curves")
    x_name = str(getattr(comparison, "bivariate_x_col", "X"))
    target_col = str(getattr(comparison, "target_col", "Biopsy"))
    n_vars = int(getattr(comparison, "n_selected_features", 1))
    tbl: pd.DataFrame = getattr(comparison, "comparison_table")

    styles: Dict[str, Dict[str, object]] = {
        "SLR": {"color": "#1f77b4", "linestyle": "--", "linewidth": 2.0},
        "GOR2": {"color": "#d62728", "linestyle": "-.", "linewidth": 1.9},
        "GOR1": {"color": "#2ca02c", "linestyle": "-", "linewidth": 2.0},
        "AI-EIV": {"color": "#db2777", "linestyle": "--", "linewidth": 2.1},
        "Ecuación Múltiple (L2)": {"color": "#2563eb", "linestyle": "-", "linewidth": 2.5},
        "Random Forest": {"color": "#ea580c", "linestyle": "-", "linewidth": 2.6},
        "GBDT (SHAP)": {"color": "#7c3aed", "linestyle": ":", "linewidth": 2.5},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))

    # Panel A: Tendencia predicha frente a la variable X + prevalencia empírica
    ax0 = axes[0]
    if len(emp_x) > 0:
        ax0.scatter(
            emp_x, emp_y, s=54, color="#0f172a", zorder=7,
            label=("Observed rate by bin" if is_en else "Prevalencia real observada (tramos)"),
        )
    ax0.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax0.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)

    y_max_seen = max(0.25, float(np.max(emp_y)) * 1.25 if len(emp_y) else 0.25)
    for m_name, y_curve in trend_curves.items():
        y_arr = np.asarray(y_curve, dtype=float)
        # Evitar que una explosión de GOR2 aplaste visualmente las otras 6 curvas
        if m_name == "GOR2" and float(np.max(np.abs(y_arr))) > 2.5:
            y_plot = np.clip(y_arr, -0.2, 1.2)
            lbl = f"GOR2 (recortada)" if not is_en else "GOR2 (clipped)"
        else:
            y_plot = y_arr
            lbl = m_name
            y_max_seen = max(y_max_seen, min(1.05, float(np.max(y_plot)) * 1.15))
        ax0.plot(grid_x, y_plot, label=lbl, **styles.get(m_name, {"linewidth": 2.0}))  # type: ignore[arg-type]

    ax0.set_ylim(-0.04, min(1.08, max(0.35, y_max_seen)))
    ax0.set_xlabel(f"{x_name} (X)")
    ax0.set_ylabel(
        f"Predicted Risk / Score P({target_col}=1 | X)" if is_en else f"Riesgo / Puntaje predicho P({target_col}=1 | X)"
    )
    ax0.set_title(
        f"(A) Model Trend Curves vs {x_name}"
        if is_en
        else f"(A) Curva / Tendencia de cada Modelo sobre {x_name}"
    )
    ax0.grid(alpha=0.3)
    ax0.legend(loc="best", fontsize=7.8, framealpha=0.92, ncol=1)

    # Panel B: Curva de Ganancia Acumulada OOF (separación real de riesgo)
    ax1 = axes[1]
    ax1.plot([0, 100], [0, 100], linestyle="--", color="#94a3b8", linewidth=1.4, label=("Random baseline" if is_en else "Azar (sin modelo)"))
    for m_name, (px, py) in gains_curves.items():
        auc_v = float(tbl.loc[m_name, "CV_ROC_AUC"]) if m_name in tbl.index else float("nan")
        ax1.plot(
            px, py,
            label=f"{m_name} (AUC={auc_v:.3f})",
            **styles.get(m_name, {"linewidth": 2.0}),  # type: ignore[arg-type]
        )

    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel(
        "% of Patients Ranked by Predicted Risk" if is_en else "% de Pacientes Ordenadas por Mayor Riesgo Predicho"
    )
    ax1.set_ylabel(
        f"% of True {target_col}=1 Cases Captured" if is_en else f"% de Casos Reales ({target_col}=1) Detectados"
    )
    ax1.set_title(
        f"(B) Out-of-Sample Detection Trend (Cumulative Gains · {n_vars} var(s))"
        if is_en
        else f"(B) Tendencia de Detección Fuera de Muestra (Ganancia Acumulada · {n_vars} var(s))"
    )
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig
