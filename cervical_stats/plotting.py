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
    present = [m for m in ("SLR", "GOR2", "GOR1", "SHAP", "RF", "RF-GOR1") if m in set(df["method"])]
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
