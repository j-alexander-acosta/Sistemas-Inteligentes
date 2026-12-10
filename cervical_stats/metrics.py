"""Métricas comparativas y exportación de tablas (CSV / LaTeX).

Métricas por método (calculadas sobre ``X`` observado):

* ``slope``, ``intercept``: parámetros de la recta.
* ``RMSE`` (raíz del error cuadrático medio, ECM) y ``MAE`` de ``Y`` vs ``Ŷ(X)``.
* ``R_xy``: correlación de Pearson entre ``Y`` y ``Ŷ``. Para cualquier recta de
  pendiente positiva coincide con ``corr(X, Y)``, por lo que es idéntica entre
  métodos; se reporta porque describe la asociación del par de variables.
* ``R2``: coeficiente de determinación ``1 - SS_res / SS_tot``; sí discrimina
  entre métodos (SLR lo maximiza por construcción dentro de la muestra).

Cuando se conocen los parámetros verdaderos (datos sintéticos) se agregan:

* ``slope_bias`` y ``intercept_bias``: estimado − verdadero.
* ``RMSE_true_line``: distancia cuadrática media entre la recta ajustada y la
  verdadera evaluadas en los ``x`` verdaderos (recuperación de parámetros).
* ``RMSE_vs_y_true``: error de predecir ``y`` verdadero desde ``X`` observado.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from cervical_stats.orthogonal_regression import METHODS, RegressionResult, fit_all, validate_inputs

PathLike = Union[str, Path]


def regression_metrics(x: ArrayLike, y: ArrayLike, result: RegressionResult) -> Dict[str, float]:
    """Calcula pendiente, intercepto, RMSE, MAE, R_xy y R² de un ajuste."""
    x_arr, y_arr = validate_inputs(x, y)
    y_hat = result.predict(x_arr)
    resid = y_arr - y_hat
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    r_xy = float(np.corrcoef(y_arr, y_hat)[0, 1]) if np.std(y_hat) > 0 else float("nan")
    return {
        "slope": result.slope,
        "intercept": result.intercept,
        "RMSE": float(np.sqrt(np.mean(resid**2))),
        "MAE": float(np.mean(np.abs(resid))),
        "R_xy": r_xy,
        "R2": float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
    }


def truth_metrics(
    result: RegressionResult,
    x_obs: ArrayLike,
    x_true: ArrayLike,
    true_slope: float,
    true_intercept: float,
) -> Dict[str, float]:
    """Métricas de recuperación frente a la recta verdadera (solo datos sintéticos)."""
    x_obs_arr = np.asarray(x_obs, dtype=float)
    x_true_arr = np.asarray(x_true, dtype=float)
    y_true = true_intercept + true_slope * x_true_arr
    return {
        "slope_bias": result.slope - true_slope,
        "intercept_bias": result.intercept - true_intercept,
        "RMSE_true_line": float(np.sqrt(np.mean((result.predict(x_true_arr) - y_true) ** 2))),
        "RMSE_vs_y_true": float(np.sqrt(np.mean((result.predict(x_obs_arr) - y_true) ** 2))),
    }


def compare_methods(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    true_slope: Optional[float] = None,
    true_intercept: Optional[float] = None,
    x_true: Optional[ArrayLike] = None,
    results: Optional[Dict[str, RegressionResult]] = None,
) -> pd.DataFrame:
    """Ajusta (si hace falta) SLR, GOR2 y GOR1 y devuelve la tabla comparativa.

    Args:
        x, y: Vectores observados.
        eta: Razón de varianzas de error ``sigma_y^2 / sigma_x^2``.
        true_slope, true_intercept, x_true: Parámetros y ``x`` verdaderos. Si se
            entregan los tres se añaden las métricas de recuperación.
        results: Ajustes ya calculados (evita recalcular).

    Returns:
        ``DataFrame`` con una fila por método (índice ``method``) y la columna
        ``eta``, listo para :func:`export_table`.
    """
    x_arr, y_arr = validate_inputs(x, y)
    fits = results if results is not None else fit_all(x_arr, y_arr, eta)
    has_truth = true_slope is not None and true_intercept is not None and x_true is not None
    rows: List[Dict[str, float]] = []
    for name in METHODS:
        row: Dict[str, float] = {"method": name, "eta": float(eta)}  # type: ignore[dict-item]
        row.update(regression_metrics(x_arr, y_arr, fits[name]))
        if has_truth:
            row.update(truth_metrics(fits[name], x_arr, x_true, true_slope, true_intercept))  # type: ignore[arg-type]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def eta_sensitivity(
    x: ArrayLike,
    y: ArrayLike,
    etas: Sequence[float] = (0.5, 1.0, 2.0),
    **kwargs: object,
) -> pd.DataFrame:
    """Repite :func:`compare_methods` para varios valores de ``eta``.

    Returns:
        ``DataFrame`` largo con índice ``(eta, method)``.
    """
    frames = [compare_methods(x, y, eta=e, **kwargs).reset_index() for e in etas]  # type: ignore[arg-type]
    return pd.concat(frames, ignore_index=True).set_index(["eta", "method"])


def bootstrap_parameters(
    x: ArrayLike,
    y: ArrayLike,
    eta: float = 1.0,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: Optional[int] = 0,
) -> pd.DataFrame:
    """Intervalos de confianza bootstrap (percentil) para pendiente e intercepto.

    Remuestrea pares ``(X_i, Y_i)`` con reemplazo, lo que preserva la estructura
    de error de ambos ejes.

    Returns:
        ``DataFrame`` indexado por método con columnas ``slope_lo``, ``slope_hi``,
        ``intercept_lo``, ``intercept_hi`` y ``slope_se``.
    """
    x_arr, y_arr = validate_inputs(x, y)
    rng = np.random.default_rng(seed)
    n = x_arr.size
    draws: Dict[str, List[List[float]]] = {m: [] for m in METHODS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            fits = fit_all(x_arr[idx], y_arr[idx], eta)
        except ValueError:  # remuestra degenerada (p. ej. X constante)
            continue
        for m in METHODS:
            draws[m].append([fits[m].slope, fits[m].intercept])
    alpha = (1.0 - ci) / 2.0
    rows = []
    for m in METHODS:
        arr = np.asarray(draws[m])
        lo, hi = np.quantile(arr, [alpha, 1.0 - alpha], axis=0)
        rows.append(
            {
                "method": m,
                "slope_lo": lo[0],
                "slope_hi": hi[0],
                "slope_se": float(arr[:, 0].std(ddof=1)),
                "intercept_lo": lo[1],
                "intercept_hi": hi[1],
            }
        )
    return pd.DataFrame(rows).set_index("method")


def export_table(
    df: pd.DataFrame,
    csv_path: Optional[PathLike] = None,
    tex_path: Optional[PathLike] = None,
    float_format: str = "%.4f",
    caption: str = "Comparación de SLR, GOR2 y GOR1.",
    label: str = "tab:gor_comparison",
) -> Optional[str]:
    """Exporta la tabla comparativa a CSV y/o LaTeX.

    Returns:
        El código LaTeX generado (si se pidió ``tex_path``), o ``None``.
    """
    latex: Optional[str] = None
    if csv_path is not None:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, float_format=float_format)
    if tex_path is not None:
        Path(tex_path).parent.mkdir(parents=True, exist_ok=True)
        latex = df.to_latex(
            float_format=lambda v: float_format % v,
            caption=caption,
            label=label,
            escape=True,
        )
        Path(tex_path).write_text(latex, encoding="utf-8")
    return latex
